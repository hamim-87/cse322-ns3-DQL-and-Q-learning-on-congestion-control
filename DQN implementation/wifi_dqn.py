

import os
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from wifi_base import WifiAgentBase, parse_obs, NUM_ACTIONS, OBS_DIM


class QNet(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, n_actions=NUM_ACTIONS, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DqnAgent(WifiAgentBase):

    def __init__(self,
                 lr=1e-3,
                 gamma=0.95,
                 epsilon_start=1.0,
                 epsilon_end=0.05,
                 epsilon_decay=0.995,
                 buffer_size=10000,
                 batch_size=64,
                 target_sync=100,
                 train=True,
                 seed=0):
        super().__init__()
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.device = torch.device("cpu")
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.train_mode = train

        self.q_net = QNet().to(self.device)
        self.target_net = QNet().to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.opt = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

        self.buffer = deque(maxlen=buffer_size)
        self.grad_steps = 0


        self.prev_obs = None
        self.prev_action = None


    def get_action(self, obs, reward, done, info):
        state = parse_obs(obs)


        if self.prev_obs is not None:
            self._push_transition(self.prev_obs, self.prev_action,
                                  float(reward), state, bool(done))
            self.episode_reward += float(reward)
            if self.train_mode:
                self._train_step()


        if self.train_mode and random.random() < self.epsilon:
            action = random.randrange(NUM_ACTIONS)
        else:
            with torch.no_grad():
                s_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
                q = self.q_net(s_t)
                action = int(q.argmax(dim=1).item())

        self.prev_obs = state
        self.prev_action = action
        self.step_count += 1
        return int(action)

    def _push_transition(self, s, a, r, s2, done):
        self.buffer.append((s.astype(np.float32), int(a), float(r),
                            s2.astype(np.float32), bool(done)))

    def _train_step(self):
        if len(self.buffer) < self.batch_size:
            return
        batch = random.sample(self.buffer, self.batch_size)
        s, a, r, s2, d = zip(*batch)
        s = torch.as_tensor(np.stack(s), dtype=torch.float32)
        a = torch.as_tensor(a, dtype=torch.long).unsqueeze(1)
        r = torch.as_tensor(r, dtype=torch.float32).unsqueeze(1)
        s2 = torch.as_tensor(np.stack(s2), dtype=torch.float32)
        d = torch.as_tensor(d, dtype=torch.float32).unsqueeze(1)

        q = self.q_net(s).gather(1, a)
        with torch.no_grad():
            q_next = self.target_net(s2).max(dim=1, keepdim=True)[0]
            y = r + self.gamma * q_next * (1.0 - d)

        loss = self.loss_fn(q, y)
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
        self.opt.step()

        self.grad_steps += 1
        if self.grad_steps % self.target_sync == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())


    def end_episode(self):

        if self.train_mode:
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.prev_obs = None
        self.prev_action = None

    def reset_episode(self):
        super().reset_episode()
        self.prev_obs = None
        self.prev_action = None


    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "epsilon": self.epsilon,
            "grad_steps": self.grad_steps,
        }, path)

    def load(self, path):
        if not os.path.exists(path):
            return False
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.epsilon = ckpt.get("epsilon", self.epsilon)
        self.grad_steps = ckpt.get("grad_steps", 0)
        return True



import os
import pickle
import numpy as np

from wifi_base import WifiAgentBase, parse_obs, NUM_ACTIONS, OBS_DIM


def _bin(x, nbins=4):
    x = max(0.0, min(0.999, float(x)))
    return int(x * nbins)


class SarsaAgent(WifiAgentBase):

    def __init__(self,
                 alpha=0.2,
                 gamma=0.95,
                 epsilon_start=1.0,
                 epsilon_end=0.05,
                 epsilon_decay=0.995,
                 train=True,
                 seed=0):
        super().__init__()
        np.random.seed(seed)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.train_mode = train
        self.q = {}  
        self.prev_state = None
        self.prev_action = None

    def _state_key(self, obs):
        return tuple(_bin(v) for v in obs)

    def _qvals(self, key):
        if key not in self.q:
            self.q[key] = np.zeros(NUM_ACTIONS, dtype=np.float32)
        return self.q[key]

    def _choose(self, key):
        if self.train_mode and np.random.random() < self.epsilon:
            return np.random.randint(NUM_ACTIONS)
        return int(np.argmax(self._qvals(key)))

    def get_action(self, obs, reward, done, info):
        state = parse_obs(obs)
        key = self._state_key(state)
        action = self._choose(key)

        if self.prev_state is not None and self.train_mode:
            old_q = self._qvals(self.prev_state)[self.prev_action]
            next_q = self._qvals(key)[action]  # on-policy: use chosen a'
            target = reward + self.gamma * next_q * (0.0 if done else 1.0)
            self._qvals(self.prev_state)[self.prev_action] = (
                old_q + self.alpha * (target - old_q)
            )

        self.episode_reward += float(reward)
        self.prev_state = key
        self.prev_action = action
        self.step_count += 1
        return int(action)

    def end_episode(self):
        if self.train_mode:
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.prev_state = None
        self.prev_action = None

    def reset_episode(self):
        super().reset_episode()
        self.prev_state = None
        self.prev_action = None

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"q": self.q, "epsilon": self.epsilon}, f)

    def load(self, path):
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q = data["q"]
        self.epsilon = data.get("epsilon", self.epsilon)
        return True

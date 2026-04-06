#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
TCP-Int: Reinforcement Learning based congestion control agent.

Implements Q-learning to dynamically adjust the congestion window (CWND).
Actions: {+600, -200, 0} applied as delta to current CWND.
Reward: +2 for ACK (IncreaseWindow), -30 for packet loss (GetSsThresh).
Reference: Mahajan et al., "Reinforcement Learning Based Congestion Control
Technique for Wireless Mesh Networks", IJNNDC 2025.
"""

import numpy as np
import pickle
import os
from tcp_base import TcpEventBased


class TcpInt(TcpEventBased):
    """Q-learning based TCP-Int congestion control agent."""

    def __init__(self, alpha=0.1, gamma=0.95, epsilon=0.1):
        super(TcpInt, self).__init__()
        self.alpha = alpha       # learning rate
        self.gamma = gamma       # discount factor
        self.epsilon = epsilon   # exploration rate

        # Actions: CWND deltas as described in the paper
        self.actions = [600, -200, 0]

        # Q-table: maps discretized state -> Q-values for 3 actions
        self.q_table = {}

        # Previous state/action for Q-learning update
        self.prev_state = None
        self.prev_action_idx = None

        # Tracking
        self.cwnd_history = []
        self.episode_reward = 0
        self.step_count = 0

    def _discretize_state(self, obs):
        """Discretize continuous observations into a hashable state tuple."""
        cWnd = obs[5]
        ssThresh = obs[4]
        bytesInFlight = obs[8]
        lastRtt_us = obs[9]
        segmentsAcked = obs[7]

        # Bin into ranges for manageable Q-table
        cWnd_bin = int(cWnd // 2000)
        ssThresh_bin = int(ssThresh // 2000)
        bif_bin = int(bytesInFlight // 1000)
        rtt_bin = int(lastRtt_us // 5000)
        acked_bin = min(int(segmentsAcked), 5)

        return (cWnd_bin, ssThresh_bin, bif_bin, rtt_bin, acked_bin)

    def _get_q_values(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))
        return self.q_table[state]

    def get_action(self, obs, reward, done, info):
        segmentSize = obs[6]
        cWnd = obs[5]
        bytesInFlight = obs[8]

        state = self._discretize_state(obs)

        # Q-learning update for previous step
        if self.prev_state is not None:
            old_q = self._get_q_values(self.prev_state)[self.prev_action_idx]
            max_future_q = np.max(self._get_q_values(state))
            new_q = old_q + self.alpha * (reward + self.gamma * max_future_q - old_q)
            self.q_table[self.prev_state][self.prev_action_idx] = new_q

        # Epsilon-greedy action selection
        if np.random.random() < self.epsilon:
            action_idx = np.random.randint(len(self.actions))
        else:
            action_idx = np.argmax(self._get_q_values(state))

        # Apply action delta to CWND
        delta = self.actions[action_idx]
        new_cWnd = max(int(segmentSize), int(cWnd + delta))

        # ssThresh follows NewReno logic
        new_ssThresh = int(max(2 * segmentSize, bytesInFlight / 2))

        # Save for next Q-learning update
        self.prev_state = state
        self.prev_action_idx = action_idx
        self.episode_reward += reward
        self.cwnd_history.append(new_cWnd)
        self.step_count += 1

        return [new_ssThresh, new_cWnd]

    def reset_episode(self):
        """Reset per-episode tracking (Q-table persists)."""
        self.prev_state = None
        self.prev_action_idx = None
        self.cwnd_history = []
        self.episode_reward = 0
        self.step_count = 0

    def save_q_table(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self.q_table, f)

    def load_q_table(self, filepath):
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                self.q_table = pickle.load(f)

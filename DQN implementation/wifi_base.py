

import numpy as np


ACTION_RATES_PPS = [50, 100, 200, 300, 500, 750, 1000]
NUM_ACTIONS = len(ACTION_RATES_PPS)
OBS_DIM = 7


def parse_obs(obs):

    arr = np.asarray(obs, dtype=np.float32).reshape(-1)
    if arr.shape[0] < OBS_DIM:
        pad = np.zeros(OBS_DIM - arr.shape[0], dtype=np.float32)
        arr = np.concatenate([arr, pad])
    return arr[:OBS_DIM]


class WifiAgentBase:


    def __init__(self):
        self.episode_reward = 0.0
        self.step_count = 0
        self.episode_throughput_sum = 0.0

    def reset_episode(self):
        self.episode_reward = 0.0
        self.step_count = 0
        self.episode_throughput_sum = 0.0

    def get_action(self, obs, reward, done, info):
        raise NotImplementedError

    def save(self, path):
        pass

    def load(self, path):
        pass

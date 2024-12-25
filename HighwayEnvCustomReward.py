import numpy as np
from highway_env import utils
from highway_env.envs import HighwayEnvFast
from highway_env.envs.common.action import Action

class HighwayEnvFastCustomReward(HighwayEnvFast):
    def __init__(self, render_mode=None, **kwargs):
        super().__init__(**kwargs)
        self.render_mode = render_mode

    def _reward(self, action: int) -> float:
        """
        Define a custom reward function for the environment.
        """
        reward = 0.0
        if self.vehicle.crashed:
            reward -= 10.0  # Penalty for crashing
        elif self.vehicle.speed > 25:
            reward += 2.0  # Reward for high speed
        if self.vehicle.lane_index[2] == 0:  # Rightmost lane
            reward += 1.0
        return reward

import math
import numpy as np
from highway_env import utils
from highway_env.envs import HighwayEnvFast, HighwayEnv
from highway_env.envs.common.action import Action

class HighwayEnvFastCustomRewardV1(HighwayEnvFast):
    def __init__(self, render_mode=None, **kwargs):
        super().__init__(**kwargs)
        self.render_mode = render_mode

    def _reward(self, action: Action) -> float:
        reward = 0
        if self.vehicle.crashed:
            reward -= 5
        else:
            optimal_speed = self.vehicle.MAX_SPEED * 0.75
            sigma = self.vehicle.MAX_SPEED * 0.2
            k = 1 / (2 * sigma)

            deviation = self.vehicle.speed - optimal_speed
            reward += math.exp(-k * deviation)

            lane_index = self.vehicle.lane_index[2]
            reward += max(0, 1 - lane_index * 0.1)

            for other_vehicle in self.road.vehicles:
                if other_vehicle != self.vehicle:
                    front_distance = self.vehicle.front_distance_to(other_vehicle)
                    if front_distance < 25:
                        reward -= np.exp(-front_distance / 5)

                    relative_speed = self.vehicle.speed - other_vehicle.speed
                    if front_distance < 25 and relative_speed > 0:
                        reward -= (25 - front_distance) * relative_speed / 100
                    else:
                        reward += 0.2

        # Normalize reward to prevent instability
        reward = max(-10, min(reward, 10))
        return reward

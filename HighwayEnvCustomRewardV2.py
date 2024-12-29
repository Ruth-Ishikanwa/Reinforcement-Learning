import math
import numpy as np
from highway_env import utils
from highway_env.envs import HighwayEnvFast, HighwayEnv
from highway_env.envs.common.action import Action

class HighwayEnvFastCustomRewardV2(HighwayEnvFast):
    def __init__(self, render_mode=None, **kwargs):
        super().__init__(**kwargs)
        self.render_mode = render_mode

    def _reward(self, action: Action) -> float:
        reward = 0

        if self.vehicle.crashed:
            reward -= 15  # High penalty for collision
            print("Collision detected! Penalty applied: -10")
        else:
            # Optimal speed and deviation reward
            optimal_speed = self.vehicle.MAX_SPEED * 0.75
            sigma = self.vehicle.MAX_SPEED * 0.2
            k = 1 / (2 * sigma)

            deviation = self.vehicle.speed - optimal_speed
            reward += math.exp(-k * deviation)

            # Lane index reward (encourage staying in the right-most lane)
            lane_index = self.vehicle.lane_index[2]
            reward += max(0, 1 - lane_index * 0.1)

            # Distance and relative speed penalties for dangerous behavior
            for other_vehicle in self.road.vehicles:
                if other_vehicle != self.vehicle:
                    front_distance = self.vehicle.front_distance_to(other_vehicle)

                    # Penalty for being too close to another vehicle
                    if front_distance < 25:
                        proximity_penalty = np.exp(-front_distance / 5)
                        reward -= proximity_penalty
                        print(f"Unsafe proximity detected: {front_distance}, Penalty: {proximity_penalty}")

                    # Relative speed penalty when too close (discourage dangerous overtaking)
                    relative_speed = self.vehicle.speed - other_vehicle.speed
                    if front_distance < 25 and relative_speed > 0:
                        relative_speed_penalty = (25 - front_distance) * relative_speed / 100
                        reward -= relative_speed_penalty
                        print(f"Relative speed penalty: {relative_speed_penalty}")

            # Speeding up when there's no car in front (clear road reward)
            clear_road = True
            for other_vehicle in self.road.vehicles:
                if other_vehicle != self.vehicle:
                    front_distance = self.vehicle.front_distance_to(other_vehicle)
                    if front_distance < 25:
                        clear_road = False
                        break

            # If the road is clear, encourage the agent to speed up to MAX_SPEED
            if clear_road:
                desired_speed = self.vehicle.MAX_SPEED  # The target speed when no car is in front
                speed_deviation = abs(self.vehicle.speed - desired_speed)

                # Reward for speeding up when there's no vehicle in front
                speed_reward = 2.0 * np.exp(-speed_deviation / 5)
                reward += speed_reward
                print(f"Clear road detected, speeding up: {speed_reward}")

            # If there's no car and the agent is too slow, penalize it for not going faster
            if clear_road and self.vehicle.speed < optimal_speed:
                reward -= 1.0  # Small penalty for not speeding up on clear road
                print(f"Clear road, but agent is too slow. Penalty applied: -1.0")

        # Normalize reward to prevent instability
        reward = max(-10, min(reward, 10))
        return reward

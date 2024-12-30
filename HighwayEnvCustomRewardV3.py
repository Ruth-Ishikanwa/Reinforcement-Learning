import math
import numpy as np
from highway_env import utils
from highway_env.envs import HighwayEnvFast, HighwayEnv
from highway_env.envs.common.action import Action

class HighwayEnvFastCustomRewardV3(HighwayEnvFast):
    def __init__(self, render_mode=None, **kwargs):
        super().__init__(**kwargs)
        self.render_mode = render_mode

    def lane_is_clear(self, lane_to_check: int) -> bool:
        safe_distance = self.vehicle.speed * 4  # Equivalent to "safe_distance_factor"
        front_dist = np.inf
        for v in self.road.vehicles:
            if v is not self.vehicle and v.lane_index[2] == lane_to_check:
                d = self.vehicle.front_distance_to(v)
                if 0 < d < front_dist:
                    front_dist = d
        return front_dist > safe_distance

    def _reward(self, action: Action) -> float:
        reward = 0.0

        # Collision penalty
        if self.vehicle.crashed:
            return -5.0  # Collision reward

        # Check if vehicle is off-road
        if not self.vehicle.on_road:
            reward += -1.0

        # Compute proximity and safe distance
        front_vehicle, rear_vehicle = self.road.neighbour_vehicles(self.vehicle)
        if front_vehicle:
            distance = self.vehicle.front_distance_to(front_vehicle)
            safe_distance = self.vehicle.speed * 4  # Equivalent to "safe_distance_factor"
        else:
            distance = np.inf
            safe_distance = 0

        road_is_clear = distance > safe_distance

        if front_vehicle and distance < safe_distance:
            distance_penalty = np.clip((safe_distance - distance) / safe_distance, 0, 1)
            reward += -2.0 * distance_penalty  # Too close penalty

        # Lane position reward
        from_, to, lane = self.vehicle.lane_index
        rightmost_lane = len(self.road.network.graph[from_][to]) - 1
        lane_distance = rightmost_lane - lane
        lane_reward = 0.3 * (1 - lane_distance * 0.5)  # Base reward for being to the right
        if lane == rightmost_lane:
            lane_reward += 0.4  # Bonus for being in the rightmost lane
        reward += lane_reward

        # Clear road rewards or penalties
        if road_is_clear:
            if lane == rightmost_lane:
                reward += lane_reward * 1.0  # Amplify reward on a clear road in the rightmost lane
            else:
                reward += -0.02  # Penalty for not being in the rightmost lane
        else:
            # Encourage switching lanes if the road ahead is blocked
            lanes_count = len(self.road.network.graph[from_][to])
            for candidate_lane in range(lanes_count):
                if candidate_lane != lane and self.lane_is_clear(candidate_lane):
                    reward += 0.1  # Reward for considering changing to a clear lane

        # Speed reward
        forward_speed = self.vehicle.speed * np.cos(self.vehicle.heading)
        speed_range = [20, 30]  # Desired speed range
        scaled_speed = utils.lmap(forward_speed, speed_range, [0, 1])
        scaled_speed = np.clip(scaled_speed, 0, 1)
        speed_reward = scaled_speed * 1.5  # Speed factor
        reward += speed_reward

        # Normalize reward
        reward = max(-10.0, min(reward, 10.0))
        return reward

from HighwayEnvCustomReward import HighwayEnvFastCustomReward
from stable_baselines3 import DQN, PPO

from HighwayEnvCustomRewardV2 import HighwayEnvFastCustomRewardV2
from HighwayEnvCustomRewardV3 import HighwayEnvFastCustomRewardV3
from HighwayEnvCustomRewardV1 import HighwayEnvFastCustomRewardV1


def evaluate_model(model, env, episodes=5):
    """
    Evaluate a model on a given environment and render visuals.
    """
    total_reward = 0
    for episode in range(episodes):
        obs, info = env.reset()
        done, truncated = False, False
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            env.render()  # Render environment to see the cars
    return total_reward / episodes

if __name__ == "__main__":
    # Initialize environment with visuals for evaluation
    env = HighwayEnvFastCustomRewardV1(render_mode="human")
    env.reset()

    # Load and evaluate DQN model
    print("Evaluating DQN model...")
    model_dqn = DQN.load("dqn_model")
    average_reward_dqn = evaluate_model(model_dqn, env)
    print(f"Average Reward (DQN): {average_reward_dqn}")

    # Load and evaluate PPO model (optional)
    print("Evaluating PPO model...")
    model_ppo = PPO.load("ppo_model")
    average_reward_ppo = evaluate_model(model_ppo, env)
    print(f"Average Reward (PPO): {average_reward_ppo}")

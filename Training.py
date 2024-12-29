from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from HighwayEnvCustomReward import HighwayEnvFastCustomReward
from HighwayEnvCustomRewardV2 import HighwayEnvFastCustomRewardV2
from HighwayEnvCustomRewardV3 import HighwayEnvFastCustomRewardV3


def train_model(algorithm: str, env, total_timesteps: int, log_dir: str, model_name: str):
    """
    Train a model using the specified algorithm.
    """
    if algorithm == "DQN":
        model = DQN('MlpPolicy', env, verbose=1, tensorboard_log=log_dir)
    elif algorithm == "PPO":
        model = PPO('MlpPolicy', env, verbose=1, tensorboard_log=log_dir)
    else:
        raise ValueError("Algorithm not supported")

    checkpoint_callback = CheckpointCallback(save_freq=1000, save_path=log_dir, name_prefix=model_name)
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)
    model.save(model_name)
    print(f"Model {model_name} trained and saved.")
    return model


if __name__ == "__main__":
    # Initialize custom environment
    env = HighwayEnvFastCustomRewardV3(render_mode="human")
    env.reset()

    # Train DQN model
    train_model("DQN", env, total_timesteps=50000, log_dir="dqn_logs/", model_name="dqn_model")

    # Train PPO model
    train_model("PPO", env, total_timesteps=50000, log_dir="ppo_logs/", model_name="ppo_model")

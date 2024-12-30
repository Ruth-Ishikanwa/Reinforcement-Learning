from multiprocessing import Process
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from HighwayEnvCustomRewardV1 import HighwayEnvFastCustomRewardV1
from HighwayEnvCustomRewardV2 import HighwayEnvFastCustomRewardV2
from HighwayEnvCustomRewardV3 import HighwayEnvFastCustomRewardV3


def train_model(algorithm: str, env_class, total_timesteps: int, log_dir: str, model_name: str):
    """
    Train a model using the specified algorithm with the given environment class.
    """
    # Initialize the environment
    env = env_class(render_mode=None)
    env.reset()

    # Select the algorithm
    if algorithm == "DQN":
        model = DQN('MlpPolicy', env, verbose=1, tensorboard_log=log_dir)
    elif algorithm == "PPO":
        model = PPO('MlpPolicy', env, verbose=1, tensorboard_log=log_dir)
    else:
        raise ValueError("Algorithm not supported")

    # Set up the checkpoint callback
    checkpoint_callback = CheckpointCallback(save_freq=1000, save_path=log_dir, name_prefix=model_name)

    # Train the model
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)
    model.save(f"{log_dir}/{model_name}")
    print(f"Model {model_name} trained and saved in {log_dir}.")


if __name__ == "__main__":
    total_timesteps_dqn = 500000
    total_timesteps_ppo = 500000

    # DQN Processes
    dqn_processes = [
        Process(
            target=train_model,
            args=("DQN", HighwayEnvFastCustomRewardV1, total_timesteps_dqn, "dqn_logs/v1_dqn", "v1_dqn_model")
        ),
        Process(
            target=train_model,
            args=("DQN", HighwayEnvFastCustomRewardV2, total_timesteps_dqn, "dqn_logs/v2_dqn", "v2_dqn_model")
        ),
        Process(
            target=train_model,
            args=("DQN", HighwayEnvFastCustomRewardV3, total_timesteps_dqn, "dqn_logs/v3_dqn", "v3_dqn_model")
        ),
    ]

    # Start and join DQN processes
    print("Starting DQN training...")
    for process in dqn_processes:
        process.start()

    for process in dqn_processes:
        process.join()

    print("DQN training completed.")

    # PPO Processes
    ppo_processes = [
        Process(
            target=train_model,
            args=("PPO", HighwayEnvFastCustomRewardV1, total_timesteps_ppo, "ppo_logs/v1_ppo", "v1_ppo_model")
        ),
        Process(
            target=train_model,
            args=("PPO", HighwayEnvFastCustomRewardV2, total_timesteps_ppo, "ppo_logs/v2_ppo", "v2_ppo_model")
        ),
        Process(
            target=train_model,
            args=("PPO", HighwayEnvFastCustomRewardV3, total_timesteps_ppo, "ppo_logs/v3_ppo", "v3_ppo_model")
        ),
    ]

    # Start and join PPO processes
    print("Starting PPO training...")
    for process in ppo_processes:
        process.start()

    for process in ppo_processes:
        process.join()

    print("PPO training completed.")

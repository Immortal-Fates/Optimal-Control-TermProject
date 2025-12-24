import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import os
import time

def run_trained_model(model_path, init_theta=0.1, video_dir="../assets"):
    try:
        # Load the model
        model = PPO.load(model_path)
        print("Model loaded successfully!")

        os.makedirs(video_dir, exist_ok=True)

        # 只保存第1轮视频
        env = gym.make("CartPole-v1", render_mode="rgb_array")
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_dir,
            episode_trigger=lambda ep_id: ep_id == 0  # 只保存第1轮
        )
        display_env = gym.make("CartPole-v1", render_mode="human")

        # 只显示和保存一轮
        obs, info = env.reset()
        display_env.reset()
        env.unwrapped.state = [0.0, 0.0, init_theta, 0.0]
        display_env.unwrapped.state = [0.0, 0.0, init_theta, 0.0]
        obs = env.unwrapped.state
        episode_reward = 0
        step_count = 0

        print("\nEpisode 1")

        while True:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            display_env.unwrapped.state = env.unwrapped.state
            display_env.render()
            episode_reward += reward
            step_count += 1

            if terminated or truncated:
                print(f"Episode finished after {step_count} steps")
                print(f"Episode reward: {episode_reward}")
                break

        env.close()
        display_env.close()

        # Evaluate performance
        eval_env = gym.make("CartPole-v1")
        mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
        print(f"\nEvaluation over 10 episodes:")
        print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
        eval_env.close()

        print(f"\n视频已保存到: {os.path.abspath(video_dir)}")

    except Exception as e:
        print(f"Error: {e}")

# Run the model
run_trained_model("ppo_cartpole", init_theta=0.1, video_dir="../assets")
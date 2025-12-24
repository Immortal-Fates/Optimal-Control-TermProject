import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

class XPosPenaltyWrapper(gym.RewardWrapper):
    def __init__(self, env, penalty_coef=1.0):
        super().__init__(env)
        self.penalty_coef = penalty_coef

    def reward(self, reward):
        # 小车位置在obs[0]
        x = self.unwrapped.state[0]
        # 对x偏移加惩罚
        return reward - self.penalty_coef * abs(x)

class CustomNetwork(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 64):
        super().__init__(observation_space, features_dim)
        self.net = nn.Sequential(
            nn.Linear(observation_space.shape[0], 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, features_dim),
            nn.ReLU()
        )
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)

def make_env_with_penalty():
    env = gym.make("CartPole-v1")
    env = XPosPenaltyWrapper(env, penalty_coef=1.0) 
    return env

env = make_vec_env(make_env_with_penalty, n_envs=4)

policy_kwargs = dict(
    features_extractor_class=CustomNetwork,
    features_extractor_kwargs=dict(features_dim=64),
    net_arch=dict(pi=[64, 64], vf=[64, 64]),
    activation_fn=nn.Tanh,  # 使用ReLU激活函数(relu may cause issues with continuous control tasks)
    ortho_init=True,  # 使用正交初始化以提高训练稳定性
    optimizer_class=torch.optim.Adam,  # 使用Adam优化器
    log_std_init=-0.5,  # 初始化标准差为0.0
)

# 创建PPO模型
model = PPO(
    "MlpPolicy",
    env,
    policy_kwargs=policy_kwargs,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    clip_range_vf=None,
    ent_coef=0.0,
    max_grad_norm=0.5,
    target_kl=0.03,
    tensorboard_log="./logs/",
)

# 训练模型
model.learn(total_timesteps=80000)

# 保存模型
model.save("ppo_cartpole")

# 测试训练好的模型
env = gym.make("CartPole-v1", render_mode="human")
env = XPosPenaltyWrapper(env, penalty_coef=1.0)
obs, _ = env.reset()
for _ in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, _ = env.reset()
env.close()
import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np
import os
import sys
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from double_pendulum_env import DoublePendulumEnv

# 注册自定义环境（如果需要）
# gym.register(
#     id='DoublePendulum-v0',
#     entry_point='double_pendulum_env:DoublePendulumEnv',
#     max_episode_steps=1000,
# )

class CustomNetwork(BaseFeaturesExtractor):
    """自定义神经网络特征提取器，适用于二阶倒立摆"""
    def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 128):
        super().__init__(observation_space, features_dim)
        
        # 针对6维状态空间设计的网络
        self.net = nn.Sequential(
            nn.Linear(observation_space.shape[0], 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(), 
            nn.Linear(128, features_dim),
            nn.Tanh()
        )
    
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)

def make_double_pendulum_env(x_ref=0.0):
    """创建二阶倒立摆环境"""
    env = DoublePendulumEnv(x_ref=x_ref)
    return env

# 创建向量化环境
env = make_vec_env(make_double_pendulum_env, n_envs=4, env_kwargs={"x_ref": 0.0})

# PPO策略参数配置
policy_kwargs = dict(
    features_extractor_class=CustomNetwork,
    features_extractor_kwargs=dict(features_dim=128),
    net_arch=dict(pi=[128, 128], vf=[128, 128]),  # 增加网络容量
    activation_fn=nn.Tanh,  # 使用Tanh激活函数，适合连续控制
    ortho_init=True,  # 正交初始化提高训练稳定性
    optimizer_class=torch.optim.Adam,
    log_std_init=-0.5,  # 初始化策略标准差
)

# 创建PPO模型
model = PPO(
    "MlpPolicy",
    env,
    policy_kwargs=policy_kwargs,
    verbose=1,
    learning_rate=3e-4,
    n_steps=2048,  # 每次更新收集的步数
    batch_size=64,
    n_epochs=10,  # 每次更新的epoch数
    gamma=0.99,   # 折扣因子
    gae_lambda=0.95,  # GAE lambda
    clip_range=0.2,   # PPO裁剪范围
    clip_range_vf=None,
    ent_coef=0.01,    # 熵系数，鼓励探索
    max_grad_norm=0.5,
    target_kl=0.03,   # KL散度目标
    tensorboard_log="./logs/double_pendulum/",
)

print("开始训练二阶倒立摆PPO模型...")
print("训练目标：使θ1和θ2保持为0（倒立），x跟踪目标位置x_ref=0")
print("环境参数：M=3.0, m1=1.0, m2=1.0, l1=0.5, l2=0.5")

# 训练模型
total_timesteps = 150000
print(f"开始训练 {total_timesteps} 步...")

model.learn(
    total_timesteps=total_timesteps, 
    progress_bar=True,
    tb_log_name="ppo_double_pendulum"
)

# 保存模型
model.save("ppo_double_pendulum")
print("\n=== 训练完成 ===")
print("模型已保存为: ppo_double_pendulum.zip")

# 简单测试训练效果
print("\n正在进行简单测试...")
test_env = DoublePendulumEnv(render_mode=None, x_ref=0.0)
obs, _ = test_env.reset()
episode_reward = 0
success_steps = 0

for step in range(500):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = test_env.step(action)
    episode_reward += reward
    
    # 检查是否成功控制
    x, theta1, theta2 = obs[0], obs[1], obs[2]
    if abs(theta1) < 0.1 and abs(theta2) < 0.1 and abs(x) < 0.2:
        success_steps += 1
    
    if terminated or truncated:
        break

test_env.close()
success_rate = success_steps / (step + 1) * 100

print(f"测试结果:")
print(f"  测试步数: {step + 1}")
print(f"  累积奖励: {episode_reward:.2f}")
print(f"  成功控制率: {success_rate:.1f}%")

if success_rate > 80:
    print("🎉 训练成功！模型表现优秀")
elif success_rate > 60:
    print("👍 训练良好，模型表现可接受")
else:
    print("⚠️ 可能需要更多训练或调整参数")

print("\n使用以下命令测试训练好的模型:")
print("python test_double_pendulum.py")

# 测试训练好的模型
print("\n开始测试训练好的模型...")
test_env = DoublePendulumEnv(render_mode="human", x_ref=0.0)
obs, _ = test_env.reset()

total_reward = 0
for step in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    total_reward += reward
    
    if terminated or truncated:
        print(f"Episode finished at step {step}, total reward: {total_reward:.2f}")
        obs, _ = test_env.reset()
        total_reward = 0

test_env.close()

# 评估模型性能
print("\n评估模型性能...")
eval_env = DoublePendulumEnv(x_ref=0.0)
rewards = []

for episode in range(10):
    obs, _ = eval_env.reset()
    episode_reward = 0
    
    for _ in range(1000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = eval_env.step(action)
        episode_reward += reward
        
        if terminated or truncated:
            break
    
    rewards.append(episode_reward)
    print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}")

mean_reward = np.mean(rewards)
std_reward = np.std(rewards)
print(f"\n评估结果:")
print(f"平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")

eval_env.close()
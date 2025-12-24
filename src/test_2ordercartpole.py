# -*- coding: utf-8 -*-
"""
测试训练好的二阶倒立摆强化学习模型
"""
import numpy as np
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from double_pendulum_env import DoublePendulumEnv

def test_trained_model(model_path="ppo_double_pendulum.zip"):
    """测试训练好的强化学习模型"""
    print(f"\n=== 测试训练好的强化学习模型 ===")
    
    try:
        from stable_baselines3 import PPO
        
        # 检查模型文件是否存在
        if not os.path.exists(model_path):
            print(f"错误: 模型文件 {model_path} 不存在!")
            print("请先运行 train_2ordercartpole.py 训练模型")
            return
        
        # 加载训练好的模型
        print(f"加载模型: {model_path}")
        model = PPO.load(model_path)
        
        # 创建测试环境
        env = DoublePendulumEnv(render_mode="human", x_ref=0.0)
        
        print("开始测试强化学习控制器...")
        print("目标: 保持两杆倒立 (θ1=0, θ2=0) 且位置在 x=0")
        
        # 进行多次测试
        total_episodes = 5
        episode_rewards = []
        success_episodes = 0
        
        for episode in range(total_episodes):
            print(f"\n--- 第 {episode + 1} 轮测试 ---")
            obs, _ = env.reset()
            episode_reward = 0
            success_time = 0  # 成功控制的时间
            
            try:
                for step in range(1000):  # 每轮最多1000步
                    # 使用训练好的模型预测动作
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    episode_reward += reward
                    
                    # 检查是否成功控制 (角度小于5度且位置误差小于0.1m)
                    x, theta1, theta2 = obs[0], obs[1], obs[2]
                    if abs(theta1) < 0.087 and abs(theta2) < 0.087 and abs(x) < 0.1:  # 5度 ≈ 0.087弧度
                        success_time += 1
                    
                    # 每100步打印一次状态
                    if step % 100 == 0:
                        print(f"  Step {step}: x={x:.3f}, θ1={np.degrees(theta1):.1f}°, "
                              f"θ2={np.degrees(theta2):.1f}°, 奖励={reward:.2f}")
                    
                    if terminated or truncated:
                        break
                
                episode_rewards.append(episode_reward)
                success_rate = success_time / (step + 1) * 100
                
                print(f"  第{episode + 1}轮结果:")
                print(f"    总步数: {step + 1}")
                print(f"    累积奖励: {episode_reward:.2f}")
                print(f"    成功控制率: {success_rate:.1f}%")
                
                if success_rate > 80:  # 如果80%以上时间都成功控制
                    success_episodes += 1
                    print(f"    ✓ 控制成功!")
                else:
                    print(f"    ✗ 控制失败")
                    
            except KeyboardInterrupt:
                print("测试被用户中断")
                break
        
        # 统计结果
        if episode_rewards:
            avg_reward = np.mean(episode_rewards)
            std_reward = np.std(episode_rewards)
            overall_success_rate = success_episodes / len(episode_rewards) * 100
            
            print(f"\n=== 测试结果统计 ===")
            print(f"总测试轮数: {len(episode_rewards)}")
            print(f"平均奖励: {avg_reward:.2f} ± {std_reward:.2f}")
            print(f"成功轮数: {success_episodes}/{len(episode_rewards)}")
            print(f"总体成功率: {overall_success_rate:.1f}%")
            
            if overall_success_rate >= 80:
                print("🎉 模型表现优秀!")
            elif overall_success_rate >= 60:
                print("👍 模型表现良好")
            elif overall_success_rate >= 40:
                print("⚠️ 模型表现一般，建议继续训练")
            else:
                print("❌ 模型表现较差，需要重新训练")
        
        env.close()
        
    except ImportError:
        print("错误: 未安装 stable_baselines3")
        print("请运行: pip install stable-baselines3[extra]")
    except Exception as e:
        print(f"测试过程中发生错误: {e}")

if __name__ == "__main__":
    print("=== 二阶倒立摆强化学习模型测试 ===")
    
    # 直接运行强化学习模型测试
    test_trained_model()

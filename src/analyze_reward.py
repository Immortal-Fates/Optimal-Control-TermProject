# -*- coding: utf-8 -*-
"""
分析奖励函数的设计
"""
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from double_pendulum_env import DoublePendulumEnv

def analyze_reward_function():
    """分析奖励函数在不同状态下的表现"""
    
    print("=== 奖励函数分析 ===")
    
    # 创建环境
    env = DoublePendulumEnv(render_mode=None, x_ref=0.0)
    env.debug = True  # 开启调试模式
    
    # 测试不同状态下的奖励
    test_states = [
        # [x, theta1, theta2, x_dot, theta1_dot, theta2_dot]
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],          # 完美状态
        [0.0, 0.1, 0.1, 0.0, 0.0, 0.0],          # 小角度偏差
        [0.0, 0.2, 0.2, 0.0, 0.0, 0.0],          # 中等角度偏差
        [0.0, 0.5, 0.5, 0.0, 0.0, 0.0],          # 大角度偏差
        [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],          # 位置偏差
        [0.0, 0.0, 0.0, 2.0, 2.0, 2.0],          # 速度偏差
        [0.1, 0.1, 0.1, 1.0, 1.0, 1.0],          # 混合偏差
        [1.0, 0.3, 0.3, 3.0, 3.0, 3.0],          # 较差状态
    ]
    
    state_names = [
        "完美状态",
        "小角度偏差",
        "中等角度偏差", 
        "大角度偏差",
        "位置偏差",
        "速度偏差",
        "混合偏差",
        "较差状态"
    ]
    
    print("\n状态分析:")
    print("-" * 80)
    
    rewards = []
    for i, (state, name) in enumerate(zip(test_states, state_names)):
        env.state = np.array(state, dtype=np.float32)
        env.current_force = 0.0  # 假设无控制力
        
        reward = env._compute_reward()
        rewards.append(reward)
        
        print(f"{i+1:2d}. {name:12s}: 状态={state}, 奖励={reward:8.2f}")
    
    print("-" * 80)
    
    # 分析角度奖励曲线
    print("\n角度奖励曲线分析:")
    angles = np.linspace(0, 0.5, 50)  # 0到约28.6度
    angle_rewards = []
    
    for angle in angles:
        env.state = np.array([0.0, angle, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        env.current_force = 0.0
        reward = env._compute_reward()
        angle_rewards.append(reward)
    
    # 分析位置奖励曲线
    print("位置奖励曲线分析:")
    positions = np.linspace(0, 1.0, 50)
    position_rewards = []
    
    for pos in positions:
        env.state = np.array([pos, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        env.current_force = 0.0
        reward = env._compute_reward()
        position_rewards.append(reward)
    
    # 绘制奖励曲线
    try:
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.plot(np.degrees(angles), angle_rewards)
        plt.xlabel('角度 (度)')
        plt.ylabel('总奖励')
        plt.title('角度误差 vs 奖励')
        plt.grid(True)
        
        plt.subplot(2, 2, 2)
        plt.plot(positions, position_rewards)
        plt.xlabel('位置误差 (m)')
        plt.ylabel('总奖励')
        plt.title('位置误差 vs 奖励')
        plt.grid(True)
        
        plt.subplot(2, 2, 3)
        plt.bar(range(len(rewards)), rewards)
        plt.xlabel('测试状态')
        plt.ylabel('奖励')
        plt.title('不同状态的奖励对比')
        plt.xticks(range(len(rewards)), [f'S{i+1}' for i in range(len(rewards))], rotation=45)
        plt.grid(True, axis='y')
        
        plt.subplot(2, 2, 4)
        # 控制力惩罚分析
        forces = np.linspace(0, 100, 50)
        control_penalties = [0.1 * (f/100)**2 for f in forces]
        plt.plot(forces, control_penalties)
        plt.xlabel('控制力 (N)')
        plt.ylabel('控制力惩罚')
        plt.title('控制力 vs 惩罚')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('reward_analysis.png', dpi=150, bbox_inches='tight')
        print("\n奖励分析图已保存为 reward_analysis.png")
        plt.show()
        
    except ImportError:
        print("matplotlib未安装，跳过绘图")
    
    # 给出奖励函数评估
    print("\n=== 奖励函数评估 ===")
    max_reward = max(rewards)
    min_reward = min(rewards)
    reward_range = max_reward - min_reward
    
    print(f"奖励范围: {min_reward:.2f} 到 {max_reward:.2f} (范围: {reward_range:.2f})")
    print(f"完美状态奖励: {rewards[0]:.2f}")
    print(f"最差状态奖励: {rewards[-1]:.2f}")
    
    if reward_range > 20:
        print("✅ 奖励范围合适，有足够的区分度")
    else:
        print("⚠️ 奖励范围可能过小，建议增加区分度")
    
    if rewards[0] > rewards[-1] + 10:
        print("✅ 完美状态奖励明显高于差状态")
    else:
        print("⚠️ 完美状态优势不够明显")
    
    print("\n=== 建议 ===")
    print("1. 确保奖励函数具有良好的梯度，引导智能体向目标状态收敛")
    print("2. 平衡各项奖励的权重，避免某一项占主导地位")
    print("3. 使用指数奖励函数可以提供更平滑的梯度")
    print("4. 适当的控制力惩罚可以避免过度控制")

if __name__ == "__main__":
    analyze_reward_function()

# -*- coding: utf-8 -*-
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import math
import pygame
import sys

class DoublePendulumEnv(gym.Env):
    """
    二阶倒立摆环境
    状态空间：[x, theta1, theta2, x_dot, theta1_dot, theta2_dot]
    动作空间：连续的力 F
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(self, render_mode=None, x_ref=0.0):
        # 系统参数 (根据README中的参数)
        self.M = 3.0      # 小车质量
        self.m1 = 1.0     # 小球1质量 
        self.m2 = 1.0     # 小球2质量
        self.l1 = 0.5     # 杆1长度
        self.l2 = 0.5     # 杆2长度
        self.g = 9.81     # 重力加速度
        
        # 控制参数
        self.x_ref = x_ref  # 期望位置
        self.max_force = 100.0  # 最大控制力
        self.dt = 0.01      # 仿真时间步长
        self.current_force = 0.0  # 当前施加的力，用于奖励计算和显示
        
        # 状态限制 - 更严格的限制以提高训练效果
        self.x_limit = 15.0            # 小车位置限制 (缩小范围)
        self.theta_limit = np.pi/2    # 角度限制 (90度，防止摆杆倒下)
        self.velocity_limit = 100.0    # 速度限制 (降低速度限制)
        
        # 定义观测空间和动作空间
        high = np.array([
            self.x_limit,
            self.theta_limit,
            self.theta_limit,
            self.velocity_limit,
            self.velocity_limit,
            self.velocity_limit
        ], dtype=np.float32)
        
        self.observation_space = spaces.Box(
            low=-high, high=high, dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        self.render_mode = render_mode
        self.state = None
        self.steps = 0
        self.max_steps = 1000
        
        # 可视化相关参数
        self.screen_width = 800
        self.screen_height = 600
        self.screen = None
        self.clock = None
        self.scale = 100  # 像素/米的比例
        self.cart_width = 60
        self.cart_height = 40

        # 调试模式 (可选，用于查看奖励分解)
        self.debug = False  # 设为True可以看到奖励分解信息

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # 随机初始化角度 (在小范围内)
        theta1_init = self.np_random.uniform(-0.1*np.pi, 0.1*np.pi)
        theta2_init = self.np_random.uniform(-0.1*np.pi, 0.1*np.pi)
        x_init = self.np_random.uniform(-0.5, 0.5)
        
        self.state = np.array([
            x_init,      # x
            theta1_init, # theta1
            theta2_init, # theta2
            0.0,         # x_dot
            0.0,         # theta1_dot
            0.0          # theta2_dot
        ], dtype=np.float32)
        
        self.steps = 0
        
        if self.render_mode == "human":
            self.render()
        
        return self.state, {}

    def step(self, action):
        # 将动作从[-1,1]映射到实际力的范围
        force = action[0] * self.max_force
        
        self.current_force = force
        
        self.state = self._integrate_dynamics(self.state, force, self.dt)
        
        reward = self._compute_reward()
        terminated = self._is_terminated()
        truncated = self.steps >= self.max_steps
        
        self.steps += 1
        
        if self.render_mode == "human":
            self.render()
        
        return self.state, reward, terminated, truncated, {}

    def _integrate_dynamics(self, state, force, dt):
        """使用四阶龙格库塔法积分动力学方程"""
        
        def dynamics(state, force):
            x, theta1, theta2, x_dot, theta1_dot, theta2_dot = state
            
            k1 = self._compute_k1(theta1, theta2)
            k2 = self._compute_k2(theta1, theta2, theta1_dot, theta2_dot)
            k3 = self._compute_k3(theta1, theta2)
            k0 = np.array([1, 0, 0])
            
            rhs = k0 * force - k2 @ np.array([x_dot, theta1_dot, theta2_dot]) - k3
            try:
                accelerations = np.linalg.solve(k1, rhs)
            except np.linalg.LinAlgError:
                # 如果矩阵奇异，使用伪逆
                accelerations = np.linalg.pinv(k1) @ rhs
            
            # 返回状态导数
            state_dot = np.array([
                x_dot,
                theta1_dot,
                theta2_dot,
                accelerations[0],
                accelerations[1],
                accelerations[2]
            ])
            
            return state_dot
        
        # RK4积分
        k1 = dynamics(state, force)
        k2 = dynamics(state + 0.5*dt*k1, force)
        k3 = dynamics(state + 0.5*dt*k2, force)
        k4 = dynamics(state + dt*k3, force)
        
        new_state = state + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        
        # 角度归一化到[-pi, pi]
        new_state[1] = self._wrap_angle(new_state[1])
        new_state[2] = self._wrap_angle(new_state[2])
        
        return new_state

    def _compute_k1(self, theta1, theta2):
        """计算系统质量矩阵 k1"""
        M, m1, m2, l1, l2 = self.M, self.m1, self.m2, self.l1, self.l2
        
        k1 = np.array([
            [M + m1 + m2, 
             -(m1+m2)*l1*np.cos(theta1) - m2*l2*np.cos(theta1+theta2),
             -m2*l2*np.cos(theta1+theta2)],
            [-(m1+m2)*l1*np.cos(theta1) - m2*l2*np.cos(theta1+theta2),
             (m1+m2)*l1**2 + m2*l2**2 + 2*m2*l1*l2*np.cos(theta2),
             m2*l2**2 + m2*l1*l2*np.cos(theta2)],
            [-m2*l2*np.cos(theta1+theta2),
             m2*l2**2 + m2*l1*l2*np.cos(theta2),
             m2*l2**2]
        ])
        
        return k1

    def _compute_k2(self, theta1, theta2, theta1_dot, theta2_dot):
        """计算系统阻尼矩阵 k2"""
        m1, m2, l1, l2 = self.m1, self.m2, self.l1, self.l2
        
        k2 = np.array([
            [0, 
             (m1+m2)*l1*np.sin(theta1)*theta1_dot + m2*l2*np.sin(theta1+theta2)*(theta1_dot+theta2_dot),
             m2*l2*np.sin(theta1+theta2)*(theta1_dot+theta2_dot)],
            [0,
             -m2*l1*l2*np.sin(theta2)*theta2_dot,
             -m2*l1*l2*np.sin(theta2)*(theta1_dot+theta2_dot)],
            [0,
             m2*l1*l2*np.sin(theta2)*theta1_dot,
             0]
        ])
        
        return k2

    def _compute_k3(self, theta1, theta2):
        """计算重力项 k3"""
        m1, m2, l1, l2, g = self.m1, self.m2, self.l1, self.l2, self.g
        
        k3 = np.array([
            0,
            -(m1+m2)*g*l1*np.sin(theta1) - m2*g*l2*np.sin(theta1+theta2),
            -m2*g*l2*np.sin(theta1+theta2)
        ])
        
        return k3

    def _compute_reward(self):
        """改进的奖励函数 - 平衡各项奖励，促进快速收敛"""
        x, theta1, theta2, x_dot, theta1_dot, theta2_dot = self.state
        
        # 基础生存奖励 - 鼓励智能体不失败
        reward = 1.0
        
        # 角度稳定奖励 (最重要) - 使用指数奖励而非平方惩罚
        angle_error1 = abs(theta1)
        angle_error2 = abs(theta2)
        
        # 对两个角度给予相等的重要性
        angle_reward = 10.0 * (np.exp(-5 * angle_error1) + np.exp(-5 * angle_error2))
        
        # 位置跟踪奖励
        position_error = abs(x - self.x_ref)
        position_reward = 2.0 * np.exp(-2 * position_error)
        
        # 速度稳定奖励 - 鼓励低速度，避免震荡
        velocity_magnitude = np.sqrt(x_dot**2 + theta1_dot**2 + theta2_dot**2)
        velocity_reward = 1.0 * np.exp(-0.5 * velocity_magnitude)
        
        # 控制力惩罚 - 鼓励小的控制输入
        control_penalty = 0.1 * (self.current_force / self.max_force)**2
        
        # 角度和位置都好时的额外奖励
        if angle_error1 < 0.1 and angle_error2 < 0.1:  # 都小于约5.7度
            reward += 5.0
            if position_error < 0.1:  # 位置也好
                reward += 10.0
                if angle_error1 < 0.05 and angle_error2 < 0.05:  # 都小于约2.9度
                    reward += 15.0  # 最佳状态的高奖励
        
        # 早期终止惩罚
        termination_penalty = 0.0
        if self._is_terminated():
            termination_penalty = -50.0
        
        # 合并所有奖励项
        total_reward = (reward + angle_reward + position_reward + 
                       velocity_reward - control_penalty + termination_penalty)
        
        # 调试信息
        if hasattr(self, 'debug') and self.debug:
            print(f"奖励分解: 基础={reward:.2f}, 角度={angle_reward:.2f}, "
                  f"位置={position_reward:.2f}, 速度={velocity_reward:.2f}, "
                  f"控制惩罚={-control_penalty:.2f}, 终止惩罚={termination_penalty:.2f}, "
                  f"总计={total_reward:.2f}")
        
        return total_reward

    def _is_terminated(self):
        """检查是否终止"""
        x, theta1, theta2, x_dot, theta1_dot, theta2_dot = self.state
        
        # 如果小车超出限制或角度过大则终止
        if abs(x) > self.x_limit:
            return True
        if abs(theta1) > self.theta_limit:
            return True  
        if abs(theta2) > self.theta_limit:
            return True
        if abs(x_dot) > self.velocity_limit:
            return True
        if abs(theta1_dot) > self.velocity_limit:
            return True
        if abs(theta2_dot) > self.velocity_limit:
            return True
            
        return False

    def _wrap_angle(self, angle):
        """将角度限制在[-pi, pi]范围内"""
        return ((angle + np.pi) % (2 * np.pi)) - np.pi    

    def render(self):
        if self.render_mode is None:
            return
        
        if self.render_mode == "human":
            return self._render_gui()
        elif self.render_mode == "rgb_array":
            return self._render_gui(mode="rgb_array")

    def _render_gui(self, mode="human"):
        """使用pygame渲染二阶倒立摆"""
        
        # 初始化pygame
        if self.screen is None:
            pygame.init()
            if mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
                pygame.display.set_caption("二阶倒立摆")
            else:
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        # 获取当前状态
        x, theta1, theta2, x_dot, theta1_dot, theta2_dot = self.state
        
        # 清空屏幕
        self.screen.fill((255, 255, 255))  # 白色背景
        
        # 计算屏幕坐标
        screen_center_x = self.screen_width // 2
        screen_center_y = self.screen_height // 2
        
        # 小车在屏幕上的位置
        cart_x = screen_center_x + x * self.scale
        cart_y = screen_center_y + 100  # 距离屏幕中心下方100像素
          # 绘制轨道
        pygame.draw.line(
            self.screen, 
            (0, 0, 0), 
            (50, int(cart_y + self.cart_height//2)), 
            (self.screen_width - 50, int(cart_y + self.cart_height//2)), 
            3
        )
          # 绘制小车
        cart_rect = pygame.Rect(
            int(cart_x - self.cart_width//2),
            int(cart_y - self.cart_height//2),
            self.cart_width,
            self.cart_height
        )
        pygame.draw.rect(self.screen, (100, 100, 100), cart_rect)
        pygame.draw.rect(self.screen, (0, 0, 0), cart_rect, 2)
        
        # 计算第一个杆的端点位置
        pole1_end_x = cart_x + self.l1 * self.scale * np.sin(theta1)
        pole1_end_y = cart_y - self.l1 * self.scale * np.cos(theta1)
          # 绘制第一个杆
        pygame.draw.line(
            self.screen,
            (255, 0, 0),  # 红色
            (int(cart_x), int(cart_y)),
            (int(pole1_end_x), int(pole1_end_y)),
            8
        )
        
        # 绘制第一个杆的关节
        pygame.draw.circle(self.screen, (0, 0, 0), (int(cart_x), int(cart_y)), 8)
        pygame.draw.circle(self.screen, (255, 0, 0), (int(pole1_end_x), int(pole1_end_y)), 12)
        
        # 计算第二个杆的端点位置
        pole2_end_x = pole1_end_x + self.l2 * self.scale * np.sin(theta1 + theta2)
        pole2_end_y = pole1_end_y - self.l2 * self.scale * np.cos(theta1 + theta2)
          # 绘制第二个杆
        pygame.draw.line(
            self.screen,
            (0, 0, 255),  # 蓝色
            (int(pole1_end_x), int(pole1_end_y)),
            (int(pole2_end_x), int(pole2_end_y)),
            8
        )
        
        # 绘制第二个杆的端点质量
        pygame.draw.circle(self.screen, (0, 0, 255), (int(pole2_end_x), int(pole2_end_y)), 15)
          # 绘制目标位置
        target_x = screen_center_x + self.x_ref * self.scale
        pygame.draw.line(
            self.screen,
            (0, 255, 0),  # 绿色
            (int(target_x), int(cart_y - 150)),
            (int(target_x), int(cart_y + 50)),
            3
        )
        
        # 显示状态信息
        font = pygame.font.Font(None, 36)
          # 状态文本
        info_texts = [
            f"Step: {self.steps}",
            f"x: {x:.3f} (目标: {self.x_ref:.3f})",
            f"θ1: {theta1:.3f} rad ({np.degrees(theta1):.1f}°)",
            f"θ2: {theta2:.3f} rad ({np.degrees(theta2):.1f}°)",
            f"ẋ: {x_dot:.3f}",
            f"θ̇1: {theta1_dot:.3f}",
            f"θ̇2: {theta2_dot:.3f}",
            f"控制力: {self.current_force:.1f} N"
        ]
        
        for i, text in enumerate(info_texts):
            color = (0, 0, 0)
            if i == 1:  # 位置信息，如果接近目标则显示绿色
                if abs(x - self.x_ref) < 0.1:
                    color = (0, 150, 0)
            elif i in [2, 3]:  # 角度信息，如果接近0则显示绿色
                angle = theta1 if i == 2 else theta2
                if abs(angle) < 0.1:
                    color = (0, 150, 0)
                elif abs(angle) > 0.5:
                    color = (150, 0, 0)
            elif i == 7:  # 控制力信息，根据大小显示不同颜色
                if abs(self.current_force) < 10:
                    color = (0, 150, 0)  # 小力矩显示绿色
                elif abs(self.current_force) > 50:
                    color = (150, 0, 0)  # 大力矩显示红色
                else:
                    color = (150, 150, 0)  # 中等力矩显示黄色
            
            text_surface = font.render(text, True, color)
            self.screen.blit(text_surface, (10, 10 + i * 30))
        
        # 显示控制提示
        hint_font = pygame.font.Font(None, 24)
        hints = [
            "红色杆: 第一级摆杆 (θ1)",
            "蓝色杆: 第二级摆杆 (θ2)", 
            "绿色线: 目标位置",
            "目标: 使两杆保持竖直 (θ1=0, θ2=0)"
        ]
        
        for i, hint in enumerate(hints):
            hint_surface = hint_font.render(hint, True, (100, 100, 100))
            self.screen.blit(hint_surface, (10, self.screen_height - 100 + i * 25))
        
        if mode == "human":
            # 处理pygame事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
            
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:
            # 返回rgb数组
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )

    def close(self):
        if self.screen is not None:
            pygame.display.quit()
            pygame.quit()
            self.screen = None

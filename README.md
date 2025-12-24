# Main Takeaway

我在《最优化与最优控制》这门课上的大作业，虽然人很少，但是这门课意外的不错

<!--more-->

## Contents

```
.
├── assets - media outputs and README image assets
│   ├── cartpole_init015.mp4 - cartpole initialization demo
│   ├── README.assets - images referenced by README
│   ├── rl-video-episode-0.mp4 - RL episode recording
│   └── sim.mp4 - simulation video
├── docs - reference papers and report materials
│   ├── report - report drafts and figures
│   ├── 基于MPC的二阶倒立摆稳定控制_石转转.pdf - MPC-based control paper
│   ├── 最优化与最优控制课程作业报告.pdf - course report copy
│   └── 直线二级倒立摆非线性控制研究_胡宇.pdf - nonlinear control paper
├── README.md - project overview and notes
├── src - code, models, and training artifacts
│   ├── analysis.mlx - analysis live script
│   ├── analyze_reward.py - reward analysis utility
│   ├── double_pendulum_env.py - double pendulum environment
│   ├── linearilization_erected.m - linearization around upright equilibrium
│   ├── linearilization.m - linearization script
│   ├── modeling.mlx - modeling live script
│   ├── MPCDesignerSession.mat - MPC Designer session file
│   ├── mpc_nl_sfunc.m - nonlinear MPC S-function
│   ├── observer.mlx - observer design live script
│   ├── observer_params.mat - observer parameters
│   ├── pole_fixed.mlx - fixed-pole analysis script
│   ├── ppo_cartpole.zip - PPO cartpole training artifact
│   ├── ppo_double_pendulum.zip - PPO double pendulum training artifact
│   ├── __pycache__ - Python bytecode cache
│   ├── Robot.m - robot dynamics model
│   ├── sim.slx - Simulink model
│   ├── sim.slxc - Simulink cache file
│   ├── test_2ordercartpole.py - second-order cartpole tests
│   ├── test_cartpole.py - cartpole tests
│   ├── train_2ordercartpole.py - second-order cartpole training
│   ├── train_cartpole.py - cartpole training
│   └── wrapToPi.m - angle wrapping helper
└── 最优化与最优控制课程作业报告.pdf - final course report
```

## Assignment Requirement

报告要求研究性质，文笔好

- 尽可能写成类似毕业论文形式，研究性质，不限长度
- 如有网上demo，可总结相关基础知识，形成报告
- 白色背景图片，线实线+虚线——要求美观+文笔

## Problem Statement

![d7990af96fbb36920b5e6d3ec4237c5d](assets/README.assets/d7990af96fbb36920b5e6d3ec4237c5d.jpg)

二阶倒立摆

1. 使用E-L方程建立数学模型 done
2. 选用合适的参数（$$M,m,l_1,l_2$$）在matlab/simulink中建立动力学方程，分析$l_1/l_2$从小到大的不同现象
3. 在matlab/simscape(MechanicSim)环境中进行动力学仿真（类似ADAMS，无需数学建模），体会与问题2的不同 
4. 分析该系统平衡点，针对不同典型平衡点进行线性化，并判定各线性系统的稳定性
5. 写出问题4中各平衡点附近线性化状态方程表达式，传递函数及能控性判定（注$M,m,l_1,l_2$对其影响）
6. 运用极点配置方法使二阶倒立摆竖立，并进行闭环系统仿真（要求在Simulink的Simscape）环境中进行
7. 设计全阶/降阶观测器，系统输出由我们自由确定
8. 构建基于观测器结果的状态反馈控制器（$u=-kx,u=-k\hat x,\hat{x}$时观测结果，对x的估计）
9. 设计位置伺服控制（位置跟踪）
10. 基于MPC的倒立摆控制
11. 强化学习在一阶倒立摆中的运用（仿真+RL）
12. 思考与小结

## Modeling

### 原模型

下面使用$E-L$方程对系统进行建模

小车动能：$T_0 = \frac{1}{2} M\dot{x}^2$

小球动能：$T_1 = \frac{1}{2}m(\dot{x}_2^2+\dot{y}_2^2)$

其中
$$
x_2 = x+l_1 \sin\theta_1 +l_2 \sin\theta_2 \\
y_2 = l_1 \cos\theta_1 +l_2 \cos\theta_2
$$
对其求导可得
$$
\dot{x}_2 =\dot{x}+l_1 \cos\theta_1\cdot \dot\theta_1 +l_2 \cos\theta_2 \cdot \dot\theta_2\\
\dot{y}_2 = -l_1 \sin\theta_1\cdot \dot\theta_1 -l_2 \sin\theta_2\cdot \dot\theta_2
$$
系统势能：
$$
V = mgy_2 = mg(l_1 \cos\theta_1 +l_2 \cos\theta_2)
$$
因此拉格朗日算子$L = T-V = T_0+T_1-V$

系统有三个广义坐标，分别为$x,\theta_1,\theta_2$，根据$E-L$方程可得：
$$
\left\{
\begin{aligned}
\frac{d}{dt}\frac{\partial L}{\partial \dot{x}} - \frac{\partial L}{\partial{x}} & = & F \\
\frac{d}{dt}\frac{\partial L}{\partial \dot{\theta}_1} - \frac{\partial L}{\partial{\theta_1}} & = & 0 \\
\frac{d}{dt}\frac{\partial L}{\partial \dot{\theta}_2} - \frac{\partial L}{\partial{\theta_2}} & = & 0
\end{aligned}
\right.
$$
下面我们对上述三个方程分别进行求解：

1. 广义变量$x$：$\frac{d}{dt}\frac{\partial L}{\partial \dot{x}} - \frac{\partial L}{\partial{x}}  =  F$
   $$
   \frac{\partial L}{\partial \dot{x}} = (M+m)\dot{x} +m(l_1 \cos\theta_1\cdot \dot\theta_1 +l_2 \cos\theta_2 \cdot \dot\theta_2)
   $$

   $$
   \frac{d}{dt}\frac{\partial L}{\partial \dot{x}} =(M+m)\ddot{x} +\\m(l_1 \cos\theta_1\cdot \ddot\theta_1-l_1\sin{\theta_1}\cdot\dot \theta_1^2 +l_2 \cos\theta_2 \cdot \ddot\theta_2 - l_2\sin{\theta_2}\cdot \dot\theta^2_2)
   $$

   $$
   \frac{\partial L}{\partial{x}} = 0
   $$

   $$
   F =(M+m)\ddot{x} +m(l_1 \cos\theta_1\cdot \ddot\theta_1-l_1\sin{\theta_1}\cdot\dot \theta_1^2 +l_2 \cos\theta_2 \cdot \ddot\theta_2 - l_2\sin{\theta_2}\cdot \dot\theta^2_2)
   $$

2. 广义变量$\theta_1$：$\frac{d}{dt}\frac{\partial L}{\partial \dot{\theta}_1} - \frac{\partial L}{\partial{\theta_1}} = 0$
   $$
   \frac{\partial L}{\partial \dot{\theta}_1} = m(\dot{x}_2l_1\cos{\theta_1}+\dot{y}_2(-l_1\sin\theta_1))
   $$

   $$
   \frac{d}{dt}\frac{\partial L}{\partial \dot{\theta}_1} =\\
   ml_1\cos{\theta_1}(\ddot{x}+l_1 \cos\theta_1\cdot \ddot\theta_1-l_1\sin{\theta_1}\cdot \dot{\theta}_1^2 +l_2 \cos\theta_2 \cdot \ddot\theta_2 -l_2\sin{\theta_2}\cdot\dot \theta_2^2)\\
   -ml_1\sin{\theta_1}\cdot{\dot{\theta}_1}(\dot{x}+l_1 \cos\theta_1\cdot \dot\theta_1 +l_2 \cos\theta_2 \cdot \dot\theta_2)
   \\
   +ml_1\sin\theta_1(l_1 \sin\theta_1\cdot \ddot\theta_1 + l_1\cos{\theta_1}\cdot\dot{\theta}_1^2 +l_2 \sin\theta_2\cdot \ddot\theta_2+l_2\cos{\theta_2}\cdot\dot{\theta}_2^2)
   \\
   +ml_1\cos{\theta}_1\cdot{\dot \theta_1}(l_1 \sin\theta_1\cdot \dot\theta_1 +l_2 \sin\theta_2\cdot \dot\theta_2)
   \\
    = ml_1(\ddot{x} \cos{\theta_1}+\ddot{\theta}_1 l_1 + \ddot{\theta}_2 l_2 \cos{(\theta_1-\theta_2)}+l_2\sin{(\theta_1-\theta_2)}\dot{\theta}_2^2
    \\
    -\dot{x}\sin{\theta_1}\dot{\theta_1}+l_2\sin{(\theta_2-\theta_1 )}\dot{\theta}_1\dot{\theta}_2)
   $$

   $$
   \frac{\partial L}{\partial{\theta_1}} = mgl_1 \sin{\theta_1} + m(\dot{x}_2 \frac{\partial{\dot{x}_2}}{\partial{\theta_1}}+\dot{y}_2 \frac{\partial{\dot{y}_2}}{\partial{\theta_1}})
   \\= mgl_1 \sin{\theta_1} +m((-l_1\sin{\theta}_1 \cdot \dot{\theta}_1)\dot{x}_2 + (-l_1\cos{\theta}_1 \cdot \dot{\theta}_1)\dot{y}_2) \\
    = mgl_1 \sin{\theta_1} -ml_1\dot{\theta}_1 (\dot{x}\sin\theta_1 + \dot{\theta}_2 l_2 \sin{(\theta_1 - \theta_2}))
   $$

   $$
   \frac{d}{dt}\frac{\partial L}{\partial \dot{\theta}_1} - \frac{\partial L}{\partial{\theta_1}} = 0 \\
   ml_1(\ddot{x} \cos{\theta_1}+\ddot{\theta}_1 l_1 + \ddot{\theta}_2 l_2 \cos{(\theta_1-\theta_2)}+l_2\sin{(\theta_1-\theta_2)}\dot{\theta}_2^2
    \\
    -\dot{x}\sin{\theta_1}\dot{\theta_1}+l_2\sin{(\theta_2-\theta_1 )}\dot{\theta}_1\dot{\theta}_2) - mgl_1 \sin{\theta_1} \\+ml_1\dot{\theta}_1 (\dot{x}\sin\theta_1 + \dot{\theta}_2 l_2 \sin{(\theta_1 - \theta_2})) = 0 
   \\
   \ddot{x} \cos{\theta_1}+\ddot{\theta}_1 l_1 + \ddot{\theta}_2 l_2 \cos{(\theta_1-\theta_2)}+l_2\sin{(\theta_1-\theta_2)}\dot{\theta}_2^2-g\sin{\theta_1} = 0
   $$

3. 广义变量$\theta_2$：$\frac{d}{dt}\frac{\partial L}{\partial \dot{\theta}_2} - \frac{\partial L}{\partial{\theta_2}} = 0$

   同理可得
   $$
   \ddot{x} \cos{\theta_2}+\ddot{\theta}_2 l_2 + \ddot{\theta}_1 l_1 \cos{(\theta_2-\theta_1)}+l_1\sin{(\theta_2-\theta_1)}\dot{\theta}_1^2-g\sin{\theta_2} = 0
   $$
   

取$q = [x,\theta_1,\theta_2]^T,u=[F,0,0]^T$将上述公式写成如下形式：
$$
k_1(q)\ddot{q} +k_2(q,\dot{q})\dot{q} +k_3(q) = k_0 u
$$
其中：
$$
k_1 =\begin{bmatrix}
M+m & ml_1\cos{\theta_1} & ml_2\cos{\theta_2}\\
\cos{\theta_1} & l_1 &l_2\cos{(\theta_1 - \theta_2)} \\
\cos{\theta_2} & l_1\cos{(\theta_1 - \theta_2)} &l_2 \\

\end{bmatrix}
$$

$$
k_2 =\begin{bmatrix}
0 & -l_1\sin{\theta_1}\cdot\dot \theta_1 & -l_2\sin{\theta_2}\cdot\dot \theta_2\\
0 & 0 & l_2\sin{(\theta_1-\theta_2)}\dot{\theta}_2 \\
0 & -l_1\sin{(\theta_1-\theta_2)}\dot{\theta}_1 & 0

\end{bmatrix}
$$

$$
k_3 =\begin{bmatrix}
0 \\
-g\sin{\theta_1} \\ 
-g\sin{\theta_2} \\
\end{bmatrix} \quad
k_0 =\begin{bmatrix}
1\\
0 \\
0
\end{bmatrix}
$$

problem：但是上述模型在平衡点处求解不出来，因此换用以下模型

### 修改之后

![0ac556e1770effd9cb392b77fcb0350](assets/README.assets/0ac556e1770effd9cb392b77fcb0350.png)

变量定义：取广义变量为$[x,\theta_1,\theta_2]$，其中$x$为小车坐标，向右为正，$\theta_1,\theta_2$为每个杆的角度，定义逆时针为正（弧度制）

车质量为M，两个小球质量为$m_1,m_2$，杆质量忽略，杆长分别为$l_1,l_2$

下面使用拉格朗日方程$L = T-V$对系统进行建模

- 小车动能：$T_0 = \frac{1}{2} M\dot{x}^2$
- 小球1动能：$T_1 = \frac{1}{2}m_1(\dot{x}_1^2+\dot{y}_1^2)$
- 小球2动能：$T_2 = \frac{1}{2}m_2(\dot{x}_2^2+\dot{y}_2^2)$


其中
$$
x_1 = x - l_1 \sin{\theta_1} \\
y_1 = l_1 \cos{\theta_1}
$$

$$
x_2 = x-l_1 \sin\theta_1 -l_2 \sin(\theta_1+\theta_2) \\
y_2 = l_1 \cos\theta_1 +l_2 \cos(\theta_1+\theta_2)
$$

对其求导可得
$$
\dot{x}_1 = \dot{x} - l_1 \cos\theta_1 \cdot \dot{\theta}_1 \\
\dot{y}_1 = -l_1 \sin\theta_1 \cdot \dot{\theta}_1
$$

$$
\dot{x}_2 = \dot{x} - l_1 \cos\theta_1 \cdot \dot{\theta}_1 - l_2 \cos(\theta_1+\theta_2) \cdot (\dot{\theta}_1+\dot{\theta}_2)\\
\dot{y}_2 = -l_1 \sin\theta_1 \cdot \dot{\theta}_1 - l_2 \sin(\theta_1+\theta_2) \cdot (\dot{\theta}_1+\dot{\theta}_2)
$$

代入可得小球动能分别为：
$$
T_1 = \frac{1}{2}m_1[\dot{x}^2-2\dot{x}l_1\cos{\theta_1}\dot{\theta}_1+l_1^2\dot{\theta}_1^2]
$$

$$
T_2 = \frac{1}{2}m_2[\dot{x}^2 + (l_1^2 + l_2^2 + 2l_1l_2\cos\theta_2)\dot{\theta}_1^2 + l_2^2\dot{\theta}_2^2 \\
- 2\dot{x}(l_1\cos\theta_1 + l_2\cos(\theta_1+\theta_2))\dot{\theta}_1 - 2\dot{x}l_2\cos(\theta_1+\theta_2)\dot{\theta}_2 \\
+ 2l_2(l_1\cos\theta_2 + l_2)\dot{\theta}_1\dot{\theta}_2]
$$

系统势能：
$$
V = m_1 g l_1 \cos\theta_1 + m_2 g [l_1 \cos\theta_1 + l_2 \cos(\theta_1+\theta_2)] \\
= (m_1 + m_2)gl_1\cos\theta_1 + m_2gl_2\cos(\theta_1+\theta_2)
$$
因此拉格朗日算子
$$
L = T-V = T_0+T_1+T_2-V\\
$$
展开表达式如下：

$$
\begin{align}
L =\ & \frac{1}{2}M\dot{x}^2 + \frac{1}{2}m_1\left[\dot{x}^2 - 2\dot{x}l_1\cos\theta_1\dot{\theta}_1 + l_1^2\dot{\theta}_1^2\right] \\
& + \frac{1}{2}m_2\left[\dot{x}^2 + (l_1^2 + l_2^2 + 2l_1l_2\cos\theta_2)\dot{\theta}_1^2 + l_2^2\dot{\theta}_2^2 \right. \\
& \left. - 2\dot{x}(l_1\cos\theta_1 + l_2\cos(\theta_1+\theta_2))\dot{\theta}_1 - 2\dot{x}l_2\cos(\theta_1+\theta_2)\dot{\theta}_2 \right. \\
& \left. + 2l_2(l_1\cos\theta_2 + l_2)\dot{\theta}_1\dot{\theta}_2 \right] \\
& - \left[(m_1 + m_2)gl_1\cos\theta_1 + m_2gl_2\cos(\theta_1+\theta_2)\right]
\end{align}
$$

系统有三个广义坐标，分别为$x,\theta_1,\theta_2$，根据$E-L$方程可得：
$$
\left\{
\begin{aligned}
\frac{d}{dt}\frac{\partial L}{\partial \dot{x}} - \frac{\partial L}{\partial{x}} & = & F \\
\frac{d}{dt}\frac{\partial L}{\partial \dot{\theta}_1} - \frac{\partial L}{\partial{\theta_1}} & = & 0 \\
\frac{d}{dt}\frac{\partial L}{\partial \dot{\theta}_2} - \frac{\partial L}{\partial{\theta_2}} & = & 0
\end{aligned}
\right.
$$
下面我们对上述三个方程分别进行求解：

1. 广义坐标$x$
   $$
   \begin{align}
   \frac{\partial L}{\partial\dot{x}} &= (M+m_1+m_2)\dot{x} - (m_1+m_2)l_1\cos\theta_1\dot{\theta}_1 \\
   &\quad - m_2l_2\cos(\theta_1+\theta_2)(\dot{\theta}_1+\dot{\theta}_2)
   \end{align}
   $$

   $$
   \begin{align}
   \frac{d}{dt}\frac{\partial L}{\partial\dot{x}} &= (M+m_1+m_2)\ddot{x} - (m_1+m_2)l_1[\cos\theta_1\ddot{\theta}_1 - \sin\theta_1\dot{\theta}_1^2] \\
   &\quad - m_2l_2[\cos(\theta_1+\theta_2)(\ddot{\theta}_1+\ddot{\theta}_2) \\
   &\quad - \sin(\theta_1+\theta_2)(\dot{\theta}_1+\dot{\theta}_2)^2]
   \end{align}
   $$

   $$
   \frac{\partial L}{\partial x} = 0
   $$

   $$
   \begin{align}
   &(M+m_1+m_2)\ddot{x} - (m_1+m_2)l_1\cos\theta_1\ddot{\theta}_1 - m_2l_2\cos(\theta_1+\theta_2)(\ddot{\theta}_1+\ddot{\theta}_2) \\
   &+ (m_1+m_2)l_1\sin\theta_1\dot{\theta}_1^2 + m_2l_2\sin(\theta_1+\theta_2)(\dot{\theta}_1+\dot{\theta}_2)^2 = F
   \end{align}
   $$

   

2. 广义坐标$\theta_1$
   $$
   \begin{align}
   \frac{\partial L}{\partial\dot{\theta}_1} &= (m_1+m_2)l_1^2\dot{\theta}_1 + m_2l_2^2(\dot{\theta}_1+\dot{\theta}_2) \\
   &\quad + m_2l_1l_2\cos\theta_2[2\dot{\theta}_1+\dot{\theta}_2] \\
   &\quad - (m_1+m_2)l_1\cos\theta_1\dot{x} - m_2l_2\cos(\theta_1+\theta_2)\dot{x}
   \end{align}
   $$

   $$
   \begin{align}
   \frac{d}{dt}\frac{\partial L}{\partial\dot{\theta}_1} &= (m_1+m_2)l_1^2\ddot{\theta}_1 + m_2l_2^2(\ddot{\theta}_1+\ddot{\theta}_2) \\
   &\quad + m_2l_1l_2\cos\theta_2[2\ddot{\theta}_1+\ddot{\theta}_2] - m_2l_1l_2\sin\theta_2\dot{\theta}_2[2\dot{\theta}_1+\dot{\theta}_2] \\
   &\quad - (m_1+m_2)l_1[\cos\theta_1\ddot{x} - \sin\theta_1\dot{\theta}_1\dot{x}] \\
   &\quad - m_2l_2[\cos(\theta_1+\theta_2)\ddot{x} - \sin(\theta_1+\theta_2)(\dot{\theta}_1+\dot{\theta}_2)\dot{x}]
   \end{align}
   $$
   
   $$
   \begin{align}
   \frac{\partial L}{\partial\theta_1} &= -m_2l_1l_2\sin\theta_2\dot{\theta}_1(\dot{\theta}_1+\dot{\theta}_2) \\
   &\quad + (m_1+m_2)l_1\sin\theta_1\dot{x}\dot{\theta}_1 + m_2l_2\sin(\theta_1+\theta_2)\dot{x}(\dot{\theta}_1+\dot{\theta}_2) \\
   &\quad - (m_1+m_2)gl_1\sin\theta_1 - m_2gl_2\sin(\theta_1+\theta_2)
   \end{align}
   $$

   $$
   \begin{align}
   &[(m_1+m_2)l_1^2 + m_2l_2^2 + 2m_2l_1l_2\cos\theta_2]\ddot{\theta}_1 \\
   &+ m_2l_2(l_1\cos\theta_2 + l_2)\ddot{\theta}_2 \\
   &- (m_1+m_2)l_1\cos\theta_1\ddot{x} - m_2l_2\cos(\theta_1+\theta_2)\ddot{x} \\
   &- m_2l_1l_2\sin\theta_2\dot{\theta}_2^2 - 2m_2l_1l_2\sin\theta_2\dot{\theta}_1\dot{\theta}_2 \\
   &- (m_1+m_2)gl_1\sin\theta_1 - m_2gl_2\sin(\theta_1+\theta_2) = 0
   \end{align}
   $$
   
   

3. 广义坐标$\theta_2$
   $$
   \begin{align}
   \frac{\partial L}{\partial\dot{\theta}_2} &= m_2l_2^2(\dot{\theta}_1+\dot{\theta}_2) + m_2l_1l_2\cos\theta_2\dot{\theta}_1 \\
   &\quad - m_2l_2\cos(\theta_1+\theta_2)\dot{x}
   \end{align}
   $$

   $$
   \begin{align}
   \frac{d}{dt}\frac{\partial L}{\partial\dot{\theta}_2} &= m_2l_2^2(\ddot{\theta}_1+\ddot{\theta}_2) + m_2l_1l_2\cos\theta_2\ddot{\theta}_1 \\
   &\quad - m_2l_1l_2\sin\theta_2\dot{\theta}_2\dot{\theta}_1 \\
   &\quad - m_2l_2[\cos(\theta_1+\theta_2)\ddot{x} - \sin(\theta_1+\theta_2)(\dot{\theta}_1+\dot{\theta}_2)\dot{x}]
   \end{align}
   $$

   $$
   \begin{align}
   \frac{\partial L}{\partial\theta_2} &= -m_2l_1l_2\sin\theta_2\dot{\theta}_1(\dot{\theta}_1+\dot{\theta}_2) \\
   &\quad + m_2l_2\sin(\theta_1+\theta_2)\dot{x}(\dot{\theta}_1+\dot{\theta}_2) \\
   &\quad + m_2gl_2\sin(\theta_1+\theta_2)
   \end{align}
   $$
   
   $$
   \begin{align}
   &m_2l_2^2(\ddot{\theta}_1+\ddot{\theta}_2) + m_2l_1l_2\cos\theta_2\ddot{\theta}_1 \\
   &- m_2l_2\cos(\theta_1+\theta_2)\ddot{x} \\
   &+ m_2l_1l_2\sin\theta_2\dot{\theta}_1^2 \\
   &- m_2gl_2\sin(\theta_1+\theta_2) = 0
   \end{align}
   $$


令$q = [x,\theta_1,\theta_2]^T$根据拉格朗日方程建模可得如下方程:
$$
\begin{equation}
    k_1(q)\ddot{q}+k_2(q,\dot{q})\dot{q}+k_3(q)=k_0u
\end{equation}
$$
其中：
$$
k_1(q) = \begin{bmatrix}
M + m_1 + m_2 & -(m_1+m_2)l_1\cos\theta_1 - m_2l_2\cos(\theta_1+\theta_2) & -m_2l_2\cos(\theta_1+\theta_2) \\
-(m_1+m_2)l_1\cos\theta_1 - m_2l_2\cos(\theta_1+\theta_2) & (m_1+m_2)l_1^2 + m_2l_2^2 + 2m_2l_1l_2\cos\theta_2 & m_2l_2^2 + m_2l_1l_2\cos\theta_2 \\
-m_2l_2\cos(\theta_1+\theta_2) & m_2l_2^2 + m_2l_1l_2\cos\theta_2 & m_2l_2^2
\end{bmatrix}
$$

$$
k_2(q,\dot{q}) = \begin{bmatrix}
0 & (m_1+m_2)l_1\sin\theta_1\dot{\theta}_1 + m_2l_2\sin(\theta_1+\theta_2)(\dot{\theta}_1+\dot{\theta}_2) & m_2l_2\sin(\theta_1+\theta_2)(\dot{\theta}_1+\dot{\theta}_2) \\
0 & -m_2l_1l_2\sin\theta_2\dot{\theta}_2 & -m_2l_1l_2\sin\theta_2(\dot{\theta}_1+\dot{\theta}_2) \\
0 & m_2l_1l_2\sin\theta_2\dot{\theta}_1 & 0
\end{bmatrix}
$$

$$
\begin{equation}
k_3(q) = \begin{bmatrix}
0 \\
-(m_1+m_2)gl_1\sin\theta_1 - m_2gl_2\sin(\theta_1+\theta_2) \\
-m_2gl_2\sin(\theta_1+\theta_2)
\end{bmatrix},k_0=
\begin{bmatrix}
 & 1 & \\
 & 0 & \\
 & 0 & 
\end{bmatrix}
\end{equation}
$$

选取状态空间向量$X=
\begin{bmatrix}
x & \theta_1 & \theta_2 & \dot{x} & \dot{\theta}_1 & \dot{\theta}_2
\end{bmatrix}^\mathrm{T}$，控制输入量$u=F$。因此状态空间表达式为：
$$
\dot{\mathbf{x}} = \begin{bmatrix} \dot{\mathbf{q}} \\ \ddot{\mathbf{q}} \end{bmatrix} = \begin{bmatrix} \dot{\mathbf{q}} \\ k_1^{-1}(q)[k_0 u - k_2(q,\dot{q})\dot{q} - k_3(q)] \end{bmatrix}
$$



### 零输入响应

以下响应均在$M=3.0$，$m_1 =1.0,m_2 = 1.0$的条件下进行

- 杆长$l_1 = 0.5,l_2 = 0.5$，设置初始角度$\theta_1 = 0.1\pi，\theta_2 = 0.1\pi$

  simulink中使用s-function搭建的动力学方程：

  ![image-20250604153437368](assets/README.assets/image-20250604153437368.png)

  simscope

  ![image-20250604002658281](assets/README.assets/image-20250604002658281.png)

​	仿真结果近似，认为建模正确

- 杆长$l_1 = 0.2,l_2 = 0.5$，设置初始角度$\theta_1 = 0.1\pi，\theta_2 = 0.1\pi$

  ![image-20250604153808625](assets/README.assets/image-20250604153808625.png)

- 杆长$l_1 = 1.0,l_2 = 0.5$，设置初始角度$\theta_1 = 0.1\pi，\theta_2 = 0.1\pi$

  ![image-20250604153829255](assets/README.assets/image-20250604153829255.png)

- 杆长$l_1 = 2.0,l_2 = 0.5$，设置初始角度$\theta_1 = 0.1\pi，\theta_2 = 0.1\pi$

  ![image-20250604153849525](assets/README.assets/image-20250604153849525.png)



## 平衡点及能控能观性

定义小车质量$M = 3,m_1 = 1,m_2 = 1,l_1 = 0.5, l_2 = 0.5$



系统共4个平衡点，分别是$\theta_1 = 0~ or ~\pi,\theta_2 = 0~ or ~\pi$

1. 倒立

   这里对典型平衡点，即$\theta_1 = 0,\theta_2 = 0$处进行线性化，并判定线性系统的稳定性
   $X=
   \begin{bmatrix}
   x & \theta_1 & \theta_2 & \dot{x} & \dot{\theta}_1 & \dot{\theta}_2
   \end{bmatrix}^\mathrm{T}$将上述方程在平衡点处进行泰勒展开，假设$\theta_1,\theta_2$在平衡点仅有微小变化，将其线性化：令$\sin\theta_{1}=\theta_{1},\sin\theta_{2}=\theta_{2},\sin(\theta_2-\theta_1)=0,\dot{\theta}_{1}=0,\dot{\theta}_{2}=0,\ddot{\theta}_{1}=0,\ddot{\theta}_{2}=0$

   得到：
   $$
   k_1(q) = \begin{bmatrix}
   (M + m_1 + m_2) & -(m_1+m_2)l_1 - m_2l_2 & -m_2l_2 \\
   -(m_1+m_2)l_1 - m_2l_2 & (m_1+m_2)l_1^2 + m_2l_2^2 + 2m_2l_1l_2 & m_2l_2^2 + m_2l_1l_2 \\
   -m_2l_2 & m_2l_2^2 + m_2l_1l_2 & m_2l_2^2
   \end{bmatrix}
   $$

   $$
   k_2(q,\dot{q}) = \begin{bmatrix}
   0 & (m_1+m_2)l_1\theta_1\dot{\theta}_1 + m_2l_2(\theta_1+\theta_2)(\dot{\theta}_1+\dot{\theta}_2) & m_2l_2(\theta_1+\theta_2)(\dot{\theta}_1+\dot{\theta}_2) \\
   0 & -m_2l_1l_2\theta_2\dot{\theta}_2 & -m_2l_1l_2\theta_2(\dot{\theta}_1+\dot{\theta}_2) \\
   0 & m_2l_1l_2\theta_2\dot{\theta}_1 & 0
   \end{bmatrix}
   $$

   $$
   \begin{equation}
   k_3(q) = \begin{bmatrix}
   0 \\
   -(m_1+m_2)gl_1\theta_1 - m_2gl_2(\theta_1+\theta_2) \\
   -m_2gl_2(\theta_1+\theta_2)
   \end{bmatrix},k_0=
   \begin{bmatrix}
    & 1 & \\
    & 0 & \\
    & 0 & 
   \end{bmatrix}
   \end{equation}
   $$

   

   状态空间方程：
   $$
   \begin{equation}
       \begin{cases}
   \dot{x}\left(t\right)=  Ax\left(t\right)+  Bu\left(t\right) \\
   Y\left(t\right)=  Cx\left(t\right)  
   \end{cases}
   \end{equation}
   $$
   式中，$I$为单位矩阵，系数矩阵$A,B,C$分别为：
   $$
   \begin{equation}
       \boldsymbol{A}=  
   \begin{bmatrix}
   0 & \boldsymbol{I} \\
   -k_1(0)\frac{\partial k_3}{\partial\theta} &  -k_1(0)^{-1}k_2(0)
   \end{bmatrix}, \\
   \boldsymbol{B}=  
   \begin{bmatrix}
   0 \\
   k_1(0)^{-1}k_0
   \end{bmatrix}, \\
   \boldsymbol{C}=  
   \begin{bmatrix}
   1 \\
   0
   \end{bmatrix}
   \end{equation}
   $$

   $$
   \frac{\partial k_3}{\partial\theta} = \begin{bmatrix}
   0 & 0 & 0 \\
   0 & -(m_1+m_2)gl_1 -m_2 gl_2 & -m_2 gl_2 \\
   0 & -m_2 gl_2 & -m_2 gl_2
   \end{bmatrix}
   $$

   将上述计算过程写进文件\texttt{linearilization.m}中，运行得到
   $$
   \begin{equation}
       \mathbf{A} = \begin{bmatrix}
   0 & 0 & 0 & 1.0000 & 0 & 0 \\
   0 & 0 & 0 & 0 & 1.0000 & 0 \\
   0 & 0 & 0 & 0 & 0 & 1.0000 \\
   0 & 6.5333 & 0 & 0 & 0 & 0 \\
   0 & 32.6667 & -19.6000 & 0 & 0 & 0 \\
   0 & -32.6667 & 58.8000 & 0 & 0 & 0
   \end{bmatrix},\mathbf{B} = \begin{bmatrix}
   0 \\
   0 \\
   0 \\
   0.3333 \\
   0.6667 \\
   -0.6667
   \end{bmatrix}
   \end{equation}
   $$

   $$
   \begin{equation}
       \mathbf{C} = \begin{bmatrix}
   1 & 1 & 1 & 0 & 0 & 0
   \end{bmatrix}
   \end{equation}
   $$

   - 能控性判断：
     $$
     C_o=[B\ AB \ A^2B ... \ A^{n-1}B ]
     $$
     由matlab自带函数`ctrb(A,B)`可直接判断秩为6，系统完全能控

   - 能观性判断：
     $$
     D=\left[ \begin{matrix}  C  \\  CA \\ ...\\ CA^{n-1} \end{matrix} \right]
     $$
     由matlab自带函数`obsv(A,C)`可直接判断秩为6，系统完全能观

   - 传递函数：
     $$
     G(s) = C(sI-A)^{-1}B+D
     $$

     $$
     G(s) = \frac{0.3333s^{4} -52.26s^{2} +256.1}{1s^{6} -91.47s^{4} +1281s^{2}}
     $$

     系统极点
     $$
     \begin{align}
     \lambda_1 = 0\\
     \lambda_2 = 0\\
     \lambda_3 = 8.6146\\
     \lambda_4 = 4.1539\\
     \lambda_5 = -8.6146\\
     \lambda_6 = -4.1539\\
     \end{align}
     $$
     系统不稳定

2. 竖立
   $$
   \begin{equation}
       \mathbf{A} = \begin{bmatrix}
   0 & 0 & 0 & 1.0000 & 0 & 0 \\
   0 & 0 & 0 & 0 & 1.0000 & 0 \\
   0 & 0 & 0 & 0 & 0 & 1.0000 \\
   0 & 6.5333 & 0 & 0 & 0 & 0 \\
   0 & -32.6667 & 19.6000 & 0 & 0 & 0 \\
   0 & 32.6667 & -58.8000 & 0 & 0 & 0
   \end{bmatrix},\mathbf{B} = \begin{bmatrix}
   0 \\
   0 \\
   0 \\
   0.3333 \\
   -0.6667 \\
   0.6667
   \end{bmatrix}
   \end{equation}
   $$
   系统极点
   $$
   \begin{align}
   \lambda_1 = 0\\
   \lambda_2 = 0\\
   \lambda_3 = 8.6146i\\
   \lambda_4 = 4.1539i\\
   \lambda_5 = -8.6146i\\
   \lambda_6 = -4.1539i\\
   \end{align}
   $$
   系统不稳定

   传递函数
   $$
   G(s) = \frac{0.3333s^{4} -0.00454s^{2} +256.1}{1s^{6} +91.47s^{4} +1281s^{2}}
   $$
   系统完全能控，完全能观





## 极点配置

$$
u = -Rx
$$

1. 选择满足系统稳定的特征值/极点：

   期望极点，设置主导极点和其余附加极点，配置二阶系统共轭复数极点选择阻尼比$\xi = 0.707$，自然频率$\omega_n = 3$

   ```
     -2.1210 + 2.1216i
     -2.1210 - 2.1216i
    -10.6050 + 0.0000i
    -10.6050 -10.6082i
    -10.6050 +10.6082i
    -10.0000 + 0.0000i
   ```

2. 计算出反馈控制矩阵$R$

   反馈增益矩阵 K

   ```
   K =[0.8387   -3.0847   -4.2342    0.6373   -1.0397   -0.7902]*1e3;
   ```

   仿真时间为10s，
   
   - `x0  =  [0; 0.01*pi; 0.01*pi; 0; 0; 0]; `
   
     ![image-20250605113037103](assets/README.assets/image-20250605113037103.png)
   
   - `x0  =  [0; 0.015*pi; 0.015*pi; 0; 0; 0]; `
   
     ![image-20250605113228402](assets/README.assets/image-20250605113228402.png)
   
   - 当这是两个角度大于0.02pi是系统发散，效果如下
   
     ![image-20250605113319139](assets/README.assets/image-20250605113319139.png)
   
   经过测试发现系统对极点配置的参数非常敏感，有点极点能够收敛的范围大一点，因此我们选择更加科学的LQR方法来计算状态反馈矩阵

## LQR控制

[LQR的理解与运用 第一期——理解篇-CSDN博客](https://blog.csdn.net/weixin_51772802/article/details/128767706)

```
Q = diag([50, 100, 100, 0, 0, 0]);
R = 1;
```

得到状态反馈矩阵为：

```
K =[7.0711  -80.6665 -635.5221   13.6791  -65.7295  -99.8188];
```

其配置出来的闭环特征值为

```
  -8.6385 + 0.5539i
  -8.6385 - 0.5539i
  -0.8519 + 0.8144i
  -0.8519 - 0.8144i
  -4.1526 + 0.3954i
  -4.1526 - 0.3954i
```

设置初始值为`x0  =  [0; 0.05*pi; 0.05*pi; 0; 0; 0];`，仿真时间为30s，系统能够收敛

![image-20250605114247083](assets/README.assets/image-20250605114247083.png)

当设置`x0  =  [0; 0.07*pi; 0.07*pi; 0; 0; 0]; `时，系统发散

![image-20250605114332260](assets/README.assets/image-20250605114332260.png)

相比极点配置更加科学，可平衡收敛的范围更大，但是效果仍然不够好

## 全阶/降阶观测器

Luenberger状态观测器

全阶观测器估计系统所有 $n$ 个状态。其结构如下： $\dot{\hat{x}} = A\hat{x} + Bu + L_f(y - \hat{y})$ 其中:

- $\hat{x}$ 是状态的估计向量。
- $A, B$ 是系统的状态空间矩阵。
- $u$ 是系统输入， $y$ 是系统输出。
- $\hat{y} = C\hat{x}$ 是估计的系统输出 ($C$ 是输出矩阵)。
- $L_f$ 是观测器增益矩阵，需要设计以确保估计误差 $e = x - \hat{x}$ 收敛到零。

离散系统的Luenberger Observer
$$
\hat{x}_{k+1} = A\hat{x}_{k} + Bu_k + L(y_k - \hat{y}_k) \\
\hat{y}_k = C\hat{x}_k + D u_k
$$
Luenberger Observer with separate predict/update
$$
predict~ step:  \hat{x}_{k+1}^{-} = A\hat{x}_{k}^{-} + Bu_k \\
update~ step: \hat{x}_{k+1}^+ = \hat{x}_{k+1}^-+A^{-1}L(y_k - \hat{y}_k) \\
\quad \hat{y}_k = C\hat{x}_k^{-}
$$
观测器实质上多了一项$L$，使用估计输出和测量输出的偏差来进行状态估计。

我们定义观测量只有$x,\theta_1,\theta_2$，需要使用观测器得到全部状态的估计值

为了快速收敛，选择观测器极点为：

```
  -15.0, -16.0, -17.0, -18.0, -19.0, -20.0
```

计算得到观测器增益矩阵为L

```
L(1,:) = [ 39.0000   0.0000   0.0000]
L(2,:) = [  0.0000  33.0000   0.0000]
L(3,:) = [  0.0000   0.0000  33.0000]
L(4,:) = [380.0000   6.5333   0.0000]
L(5,:) = [  0.0000 304.6667 -19.6000]
L(6,:) = [  0.0000 -32.6667 328.8000]
```

进行带宽分析

- **控制器带宽**：指状态反馈控制器对系统扰动的响应速度。带宽越高，控制器的响应越快（例如快速跟踪参考信号、抑制高频扰动），但也可能放大传感器噪声。
- **观测器带宽**：指状态观测器跟踪系统真实状态的能力。带宽越高，观测器收敛越快（快速估计未测量状态），但对测量噪声越敏感。

```
观测器带宽: 20.00 rad/s
控制器带宽: 8.64 rad/s
分离比: 2.32 —— 合理
```

构建增广矩阵

```
A_cl = [A - B*K_lqr,  B*K_lqr;
        zeros(6,6),   A - L*C];
```

验证得到闭环系统稳定

将观测器与之前的LQR控制器结合，在simscope中设置初始值为`x0  =  [0; 0.01; 0.01; 0; 0; 0]; `，系统收敛

> 这里采用定步长采样0.001s

![image-20250605223243218](assets/README.assets/image-20250605223243218.png)

观测器输出

![image-20250605223336410](assets/README.assets/image-20250605223336410.png)

对dx观测输出与真实输出对比

![image-20250605223448364](assets/README.assets/image-20250605223448364.png)

可见虽然有一定偏差，但是整体数值近似



## 位置伺服控制

设置目标位置为5，初始状态为`x0  =  [0; 0.05*pi; 0.05*pi; 0; 0; 0]; `

![image-20250605224547355](assets/README.assets/image-20250605224547355.png)

直接LQR给出位置即可

```
function u = lqr_controller(x, x_ref)
% x: 当前状态 [6x1]
% x_ref: 期望位置（标量）

K =[3.1623  -50.2275 -585.2461    8.0646  -54.4182  -90.5362];

% 构造期望状态向量（只对小车位置有参考，其余为0）
x_ref_vec = [x_ref; 0; 0; 0; 0; 0];

u = -K * (x - x_ref_vec);
```

给定正弦信号，有相位延迟

![image-20250608194528930](assets/README.assets/image-20250608194528930.png)



## MPC控制

使用`nlmpc`对象或者`CasADi优化库`

```
    nlobj.Ts = 0.01;
    nlobj.PredictionHorizon = 20;
    nlobj.ControlHorizon = 5;
    nlobj.Model.StateFcn = @(x,u) robot_nlmpc_stateFcn(x,u);
    nlobj.Model.IsContinuousTime = true;
    nlobj.Model.OutputFcn = @(x,u) x(1:3);
    nlobj.MV.Min = -5000;
    nlobj.MV.Max = 5000;
    nlobj.Weights.OutputVariables = [50 150 150];
    nlobj.Weights.ManipulatedVariablesRate = 0.01;
```

![image-20250606012003769](assets/README.assets/image-20250606012003769.png)



```

```

![image-20250606012324435](assets/README.assets/image-20250606012324435.png)

x轴振荡发散

```
    nlobj.PredictionHorizon = 6;
    nlobj.ControlHorizon = 2;
    nlobj.Model.StateFcn = @(x,u) robot_nlmpc_stateFcn(x,u);
    nlobj.Model.IsContinuousTime = true;
    nlobj.Model.OutputFcn = @(x,u) x(1:3);
    nlobj.MV.Min = -2000;
    nlobj.MV.Max = 2000;
    nlobj.Weights.OutputVariables = [10 100 100];
    nlobj.Weights.ManipulatedVariablesRate = 0.01;
```

![image-20250606013318308](assets/README.assets/image-20250606013318308.png)

振荡，好难调

![image-20250606013525376](assets/README.assets/image-20250606013525376.png)

振荡，难受

## 强化学习

PPO随便训练，随便控制

### 一阶倒立摆

下面对使用RL的环境进行一下介绍

- **Gymnasium** 是 OpenAI Gym 的官方继承者，由 Farama Foundation 维护的**强化学习环境**标准化库。
  - **标准化环境接口**: 提供统一的环境API，让不同算法可以无缝切换环境
  - **丰富的预置环境**: 包含经典控制、Atari游戏、机器人控制等多种任务
  - **环境注册系统**: 方便创建和管理自定义环境
- **Stable Baselines3** 是一个高质量的强化学习算法实现库，基于PyTorch构建



使用tensorboard可视化训练过程：

```
tensorboard --logdir=`your trained model path`
```

![image-20250608192429325](assets/README.assets/image-20250608192429325.png)

![image-20250608192417528](assets/README.assets/image-20250608192417528.png)


以下为系统仿真与控制效果的视频演示：

<video src="assets/rl-video-episode-0.mp4" controls width="600"></video>

测试效果：

```
Evaluation over 10 episodes:
Mean reward: 500.00 +/- 0.00
```

### 二阶倒立摆

- TODO: 尝试训练，给特征网络网络多加了一层，但是修改奖励，感觉效果不太好，时间不太够了，没有在报告中体现


## References

- [倒立摆的状态观测器设计与仿真 | 辛未羊的网络日志 (panqiincs.me)](https://panqiincs.me/2023/11/26/pendulum-state-observer/)
- [Stable-Baselines3 Docs - Reliable Reinforcement Learning Implementations — Stable Baselines3 2.6.1a1 documentation](https://stable-baselines3.readthedocs.io/en/master/index.html)
- [Basic Usage - Gymnasium Documentation (farama.org)](https://gymnasium.farama.org/introduction/basic_usage/)
- [PyTorch](https://pytorch.org/)

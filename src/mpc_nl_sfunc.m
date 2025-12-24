function [sys,x0,str,ts,simStateCompliance] = mpc_nl_sfunc(t,x,u,flag)
% S-Function: mpc_nl_sfunc
% 用于Simulink，基于nlmpc对象的MPC控制器
% 输入: u = [x1;x2;x3;x4;x5;x6;x_ref] (6状态+期望位置)
% 输出: sys = 控制量 u [1x1]

persistent nlobj last_mv

switch flag
    case 0
        [sys,x0,str,ts,simStateCompliance] = mdlInitializeSizes();
    case 2
        sys = mdlUpdate(t,x,u);
    case 3
        sys = mdlOutputs(t,u);
    otherwise
        sys = [];
end

function [sys,x0,str,ts,simStateCompliance] = mdlInitializeSizes()
    sizes = simsizes;
    sizes.NumContStates  = 0;
    sizes.NumDiscStates  = 0;
    sizes.NumOutputs     = 1;
    sizes.NumInputs      = 7; % 6状态+1期望位置
    sizes.DirFeedthrough = 1;
    sizes.NumSampleTimes = 1;
    sys = simsizes(sizes);
    x0  = [];
    str = [];
    ts  = [0.1 0]; % 采样时间0.1s
    simStateCompliance = 'UnknownSimState';
    nx = 6; nu = 1; ny = 3;
    nlobj = nlmpc(nx, ny, nu);
    nlobj.Ts = 0.1;
    nlobj.PredictionHorizon = 20;
    nlobj.ControlHorizon = 5;
    nlobj.Model.StateFcn = @(x,u) robot_nlmpc_stateFcn(x,u);
    nlobj.Model.IsContinuousTime = true;
    nlobj.Model.OutputFcn = @(x,u) x(1:3);
    nlobj.MV.Min = -500;
    nlobj.MV.Max = 500;
    nlobj.Weights.OutputVariables = [30 500 500];
    nlobj.Weights.ManipulatedVariablesRate = 0.01;
    validateFcns(nlobj, zeros(nx,1), 0);
    assignin('base','mpc_nlobj',nlobj); % 便于调试
    last_mv = 0;
end

function sys = mdlUpdate(t,x,u)
    sys = [];
end

function sys = mdlOutputs(t,u)
    if isempty(nlobj)
        nlobj = evalin('base','mpc_nlobj');
        if isempty(nlobj)
            error('MPC对象未初始化');
        end
    end
    if isempty(last_mv)
        last_mv = 0;
    end
    % u: [x1;x2;x3;x4;x5;x6;x_ref]
    x_now = u(1:6);
    if length(u) >= 7
        xref = [u(7), 0, 0]; 
    else
        xref = [0, 0, 0];
    end
    % 计算MPC控制量
    [mv, ~, info] = nlmpcmove(nlobj, x_now(:), last_mv, xref);
    fprintf('Time: %f, MPC ExitFlag: %d, Iterations: %d\n', t, info.ExitFlag, info.Iterations); % Use the input argument t directly

    if info.ExitFlag <= 0
        warning('MPC optimization issue at t=%f. ExitFlag: %d. Using last MV.', t, info.ExitFlag); % Use t directly
        mv = last_mv; 
    end
    sys = mv;
    last_mv = mv;
end

function dx = robot_nlmpc_stateFcn(x,u)
    M = 3.0; m1 = 1.0; m2 = 1.0; l1 = 0.5; l2 = 0.5; g = 9.8;
    x1 = x(1); theta1 = wrapToPi(x(2)); theta2 = wrapToPi(x(3));
    dx1 = x(4); dtheta1 = x(5); dtheta2 = x(6); F = u(1);
    % Mass matrix (k1)
    k1 = [(M + m1 + m2), ...
          -(m1 + m2) * l1 * cos(theta1) - m2 * l2 * cos(theta1 + theta2), ...
          -m2 * l2 * cos(theta1 + theta2);
          
          -(m1 + m2) * l1 * cos(theta1) - m2 * l2 * cos(theta1 + theta2), ...
          (m1 + m2) * l1^2 + m2 * l2^2 + 2 * m2 * l1 * l2 * cos(theta2), ...
          m2 * l2^2 + m2 * l1 * l2 * cos(theta2);
          
          -m2 * l2 * cos(theta1 + theta2), ...
          m2 * l2^2 + m2 * l1 * l2 * cos(theta2), ...
          m2 * l2^2];

    % Coriolis and centrifugal matrix (k2)
    k2 = [0, ...
          (m1 + m2) * l1 * sin(theta1) * dtheta1 + m2 * l2 * sin(theta1 + theta2) * (dtheta1 + dtheta2), ...
          m2 * l2 * sin(theta1 + theta2) * (dtheta1 + dtheta2);
          
          0, ...
          - m2 * l1 * l2 * sin(theta2) * dtheta2, ...
          -m2 * l1 * l2 * sin(theta2) * (dtheta1 + dtheta2);
          
          0, ...
          m2 * l1 * l2 * sin(theta2) * dtheta1, ...
          0];

    % Gravity vector (k3)
    k3 = [0;
          -(m1 + m2) * g * l1 * sin(theta1) - m2 * g * l2 * sin(theta1 + theta2);
          -m2 * g * l2 * sin(theta1 + theta2)];
    k0 = [1; 0; 0];
    q_dot = [dx1; dtheta1; dtheta2];
    q_ddot = k1 \ (k0 * F - k2 * q_dot - k3);
    dx = [dx1; dtheta1; dtheta2; q_ddot(1); q_ddot(2); q_ddot(3)];
end

end

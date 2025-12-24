function [sys,x0,str,ts,simStateCompliance] = Robot(t,x,u,flag)


switch flag
  case 0
      [sys,x0,str,ts,simStateCompliance]=mdlInitializeSizes;
  case 1
    sys=mdlDerivatives(t,x,u);
  case 2
    sys=mdlUpdate(t,x,u);
  case 3
    sys=mdlOutputs(t,x,u);
  case 4
    sys=mdlGetTimeOfNextVarHit(t,x,u);
  case 9
    sys=mdlTerminate(t,x,u);
  otherwise
    DAStudio.error('Simulink:blocks:unhandledFlag', num2str(flag));
end

%% 
function [sys,x0,str,ts,simStateCompliance]=mdlInitializeSizes

sizes = simsizes;             
sizes.NumContStates  = 6;     
sizes.NumDiscStates  = 0;     
sizes.NumOutputs     = 6;     
sizes.NumInputs      = 1;     
sizes.DirFeedthrough = 0;     
sizes.NumSampleTimes = 1;     
sys = simsizes(sizes);        
x0  =  [0; 0.05*pi; 0.05*pi; 0; 0; 0]; 
% x0  =  [0; 0; 0; 0; 0; 0];   
str = [];                     
ts  = [0 0];                  
simStateCompliance = 'UnknownSimState';



function sys=mdlDerivatives(t,x,u)
    M = 3.0;       % Mass of the cart (kg)
    m1 = 1.0;      % Mass of the first pendulum (kg)
    m2 = 1.0;      % Mass of the second pendulum (kg)
    l1 = 0.5;      % Length of the first pendulum (m)
    l2 = 0.5;      % Length of the second pendulum (m)
    g = 9.8;       % Gravity (m/s^2)
    
    % State variables
    x1 = x(1);       % x position of cart
    theta1 = wrapToPi(x(2));   % angle of first pendulum (normalized to [-pi, pi])
    theta2 = wrapToPi(x(3));   % angle of second pendulum (normalized to [-pi, pi])
    dx = x(4);       % velocity of cart
    dtheta1 = x(5);  % angular velocity of first pendulum
    dtheta2 = x(6);  % angular velocity of second pendulum
    F = u(1);        % Input force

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

    % Input matrix (k0)
    k0 = [1; 0; 0];

    % Solve for accelerations
    q_ddot = k1 \ (k0 * F - k2 * [dx; dtheta1; dtheta2] - k3);

    % State derivatives
    sys = [dx; dtheta1; dtheta2; q_ddot(1); q_ddot(2); q_ddot(3)];

    % A = [0 0 0 1.0000 0 0;
    %  0 0 0 0 1.0000 0;
    %  0 0 0 0 0 1.0000;
    %  0 6.5333 0 0 0 0;
    %  0 32.6667 -19.6000 0 0 0;
    %  0 -32.6667 58.8000 0 0 0];
    % B = [0; 0; 0; -0.3333; -0.6667; 0.6667];
    % sys = A*x+B*u;


%% 
function sys=mdlUpdate(t,x,u)
sys = [];

%% 
function sys=mdlOutputs(t,x,u)
% Normalize angles to [-pi, pi] for output
sys = [x(1), wrapToPi(x(2)), wrapToPi(x(3)), x(4), x(5), x(6)];

%% 
function sys=mdlGetTimeOfNextVarHit(t,x,u)
sys = [];

%% 
function sys=mdlTerminate(t,x,u)
sys = [];

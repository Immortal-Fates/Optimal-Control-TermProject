clear;
clc;

% 系统参数
M = 3; m1 = 1; m2 = 1; l1 = 0.5; l2 = 0.5; g = 9.8;


% 针对theta_1=pi, theta_2=0的线性化
c1 = -1; s1 = 0;
c2 = 1;  s2 = 0;
c12 = -1; s12 = 0;

k1_eq = [ (M + m1 + m2),  (m1 + m2) * l1 + m2 * l2,  m2 * l2;
          (m1 + m2) * l1 + m2 * l2, (m1 + m2) * l1^2 + m2 * l2^2 + 2 * m2 * l1 * l2, m2 * l2^2 + m2 * l1 * l2;
          m2 * l2, m2 * l2^2 + m2 * l1 * l2, m2 * l2^2 ];


k2_eq = zeros(3,3);  % 在平衡点处为零

% k3
k3_dq_eq = [0, 0, 0;
           0, (m1+m2)*g*l1 + m2*g*l2, m2*g*l2;
           0, m2*g*l2, m2*g*l2];

k0_num = [1; 0; 0];

% 计算线性化后的A和B矩阵
A21 = -inv(k1_eq) * k3_dq_eq;
A22 = -inv(k1_eq) * k2_eq;

A = [zeros(3), eye(3);
     A21, A22];

B = [zeros(3, 1); inv(k1_eq) * k0_num];

disp('修正后的A矩阵:');
disp(A);

disp('修正后的B矩阵:');
disp(B);


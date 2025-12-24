clear;
clc;
M = 3; m1 = 1; m2 = 1; l1 = 0.5; l2 = 0.5; g = 9.8;

% k1
k1_eq = [(M + m1 + m2), -(m1 + m2) * l1 - m2 * l2, -m2 * l2;
         -(m1 + m2) * l1 - m2 * l2, (m1 + m2) * l1^2 + m2 * l2^2 + 2 * m2 * l1 * l2, m2 * l2^2 + m2 * l1 * l2;
         -m2 * l2, m2 * l2^2 + m2 * l1 * l2, m2 * l2^2];
% k2
k2_eq = zeros(3,3);

% k3
k3_dq_eq = [0, 0, 0;
           0, -(m1+m2)*g*l1 - m2*g*l2, -m2*g*l2;
           0, -m2*g*l2, -m2*g*l2];

k0_num = [1; 0; 0];

A21 = -inv(k1_eq) * k3_dq_eq; 
A22 = -inv(k1_eq) * k2_eq;

A = [zeros(3), eye(3);
     A21, A22];

B = [zeros(3, 1); inv(k1_eq) * k0_num];

disp('修正后的A矩阵:');
disp(A);

disp('修正后的B矩阵:');
disp(B);


if rank(ctrb(A, B)) == size(A, 1)
    disp('系统完全可控');
    
    % LQR设计
    Q = diag([50, 100, 100, 0, 0, 0]);
    R = 1;
    K = lqr(A, B, Q, R);
    
    disp('LQR增益矩阵:');
    disp(K);
    
    % 检查闭环稳定性
    eig_closed = eig(A - B * K);
    disp('闭环特征值:');
    disp(eig_closed);
    
    if all(real(eig_closed) < 0)
        disp('闭环系统稳定');
    else
        disp('闭环系统不稳定');
    end
end
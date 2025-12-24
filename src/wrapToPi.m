function wrapped_angle = wrapToPi(angle)
    % 将角度映射到 [-π, π]
    wrapped_angle = mod(angle + pi, 2*pi) - pi;
end
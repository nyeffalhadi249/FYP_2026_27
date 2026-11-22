function [x_hat, P] = dpc_ekf(x_hat, P, F_applied, z_meas, p, dt)
%DPC_EKF  Extended Kalman Filter for the double-pendulum-on-cart.
%   Predict step: propagates the state estimate through one RK4 step using
%   F_applied (the actual force that was sent to the plant last step), and
%   propagates the covariance using the analytic Jacobian (dpc_jacobian).
%   Update step:  fuses the two noisy encoder readings z_meas = [th1; th2].
%
%   Call signature (each simulation step):
%     [x_hat, P] = dpc_ekf(x_hat, P, F_applied, z_meas, p, dt)
%
%   Noise tuning:
%     Q  - process noise (model uncertainty); small because the RK4 model IS
%          the plant – only velocity states carry meaningful uncertainty.
%     R  - measurement noise, matched to p.noise_th_std.

% --- noise covariances ---
q_pos = 1e-8;              % position / angle process noise variance
q_vel = 1e-5;              % velocity process noise variance
Q = diag([q_pos q_pos q_pos q_vel q_vel q_vel]);
R = p.noise_th_std^2 * eye(2);

% measurement matrix: observes th1 (state 2) and th2 (state 3)
H = [0 1 0 0 0 0;
     0 0 1 0 0 0];

% --- predict ---
x_pred = rk4_step(x_hat, F_applied, p, dt);
Phi    = eye(6) + dpc_jacobian(x_hat, F_applied, p) * dt;   % first order in dt
P_pred = Phi * P * Phi' + Q;

% --- update ---
innov = z_meas - H * x_pred;
S_inn = H * P_pred * H' + R;
K     = P_pred * H' / S_inn;
x_hat = x_pred + K * innov;
P     = (eye(6) - K * H) * P_pred;

end

% ---- local helpers (not visible outside this file) ----------------------

function xn = rk4_step(x, F, p, dt)
k1 = dpc_dynamics(x,           F, p);
k2 = dpc_dynamics(x + dt/2*k1, F, p);
k3 = dpc_dynamics(x + dt/2*k2, F, p);
k4 = dpc_dynamics(x + dt*k3,   F, p);
xn = x + dt/6*(k1 + 2*k2 + 2*k3 + k4);
end

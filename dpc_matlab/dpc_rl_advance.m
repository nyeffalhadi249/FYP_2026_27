function [st, Straj, Fcmd, Fact] = dpc_rl_advance(st, a, cfg)
%DPC_RL_ADVANCE Hold agent action a (F/F_max) for one agent step of n_inner
% plant steps, with the same loop as dpc_simulate: noisy encoders, EKF, cart
% barrier on the EKF estimate, RK4 plant and first-order actuator lag.
%   st fields: s (true state), x_hat, P, F_act, F_act_ekf.
%   Straj(:,j) is the true state after plant step j; Fcmd/Fact are per step.
p = cfg.p;  c = cfg.c;  dt = cfg.dt;  n = cfg.n_inner;
alpha = exp(-dt/p.tau_act);
Straj = zeros(6, n);  Fcmd = zeros(1, n);  Fact = zeros(1, n);
s = st.s;  x_hat = st.x_hat;  P = st.P;  F_act = st.F_act;  F_act_ekf = st.F_act_ekf;
F_nom = a*c.F_max;

for j = 1:n
    z = s(2:3) + p.noise_th_std*randn(2, 1);
    [x_hat, P] = dpc_ekf(x_hat, P, F_act_ekf, z, p, dt);
    F = dpc_cbf(F_nom, x_hat, c, p);

    k1 = dpc_dynamics(s,           F_act, p);
    k2 = dpc_dynamics(s + dt/2*k1, F_act, p);
    k3 = dpc_dynamics(s + dt/2*k2, F_act, p);
    k4 = dpc_dynamics(s + dt*k3,   F_act, p);
    s = s + dt/6*(k1 + 2*k2 + 2*k3 + k4);

    Fcmd(j) = F;  Fact(j) = F_act;
    F_act_ekf = F_act;
    F_act = alpha*F_act + (1 - alpha)*F;
    Straj(:, j) = s;
end
st.s = s;  st.x_hat = x_hat;  st.P = P;  st.F_act = F_act;  st.F_act_ekf = F_act_ekf;
end

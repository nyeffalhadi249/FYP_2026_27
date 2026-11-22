function [obs, r, done, st, Straj, Fcmd, Fact] = dpc_rl_step(a, st, cfg)
%DPC_RL_STEP Environment step: hold a = F/F_max for one agent period, then
% score the TRUE state (the agent only observes the EKF estimate).
%   Straj, Fcmd and Fact are the plant-rate trajectory, for logging.
a = min(max(double(a), -1), 1);
[st, Straj, Fcmd, Fact] = dpc_rl_advance(st, a, cfg);

p = cfg.p;  s = st.s;
th1 = wrap_pi(s(2));  th2 = wrap_pi(s(3));
up = (1 + (p.l1*cos(th1) + p.l2*cos(th2))/(p.l1 + p.l2))/2;
held = abs(th1) < cfg.tol_th && abs(th2) < cfg.tol_th && ...
       abs(s(5)) < cfg.tol_w && abs(s(6)) < cfg.tol_w;
r = up + cfg.w_bonus*held - cfg.w_x*(s(1)/cfg.x_scale)^2 ...
    - cfg.w_u*a^2 - cfg.w_du*(a - st.a_prev)^2;

done = abs(s(1)) > cfg.x_term || ~all(isfinite(s));
if done
    r = -cfg.term_penalty;
    if ~all(isfinite(s)), st.s(:) = 0; st.x_hat(:) = 0; end   % keep the observation finite
end
st.a_prev = a;  st.k = st.k + 1;
obs = dpc_rl_obs(st, cfg);
end

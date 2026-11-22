function [obs, st] = dpc_rl_reset(cfg, x0)
%DPC_RL_RESET Start an episode.  With x0 given, start there (evaluation);
% otherwise draw a training start: near hanging, near upright, or anywhere.
if nargin < 2 || isempty(x0)
    u = rand;
    if u < cfg.p_hang
        x0 = [0.05*randn; pi + 0.1*randn; pi + 0.1*randn; 0.05*randn; 0.2*randn(2,1)];
    elseif u < cfg.p_hang + cfg.p_up
        x0 = [0.05*randn; 0.1*randn; 0.1*randn; 0.05*randn; 0.2*randn(2,1)];
    else
        x0 = [0.4*(rand - 0.5); 2*pi*(rand(2,1) - 0.5); 0.2*randn; 2*randn(2,1)];
    end
end
st.s = x0(:);
st.x_hat = x0(:);                                   % known start, as dpc_simulate
st.P = diag([1e-6 1e-6 1e-6 1e-4 1e-4 1e-4]);
st.F_act = 0;  st.F_act_ekf = 0;  st.a_prev = 0;  st.k = 0;
obs = dpc_rl_obs(st, cfg);
end

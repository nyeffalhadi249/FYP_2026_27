function o = dpc_rl_obs(st, cfg)
%DPC_RL_OBS Agent observation from the EKF estimate and the last action.
%   [x; xd; sin th1; cos th1; sin th2; cos th2; w1; w2; a_prev], scaled to about +-1.
xh = st.x_hat;
o = [xh(1)/cfg.x_scale; xh(4)/cfg.xd_scale; ...
     sin(xh(2)); cos(xh(2)); sin(xh(3)); cos(xh(3)); ...
     xh(5)/cfg.w_scale; xh(6)/cfg.w_scale; st.a_prev];
end

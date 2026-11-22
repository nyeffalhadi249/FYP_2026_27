function [J, t, xmax, caught] = dpc_tune_cost(opts, seed, cfg)
%DPC_TUNE_COST One noisy run scored by J = w_t*t/T_cap + w_x*xmax/x_ref (lower is better).
%   t is the time of the LQR entry that was held and ended truly upright (T_cap
%   otherwise) and xmax is the largest true |x| over the run.
opts.until_caught = true;
opts.T_max = cfg.T_cap;
rng(seed);
[S, ~, t_catch] = dpc_simulate(cfg.T_cap, cfg.x0, opts);

% Holding LQR proves nothing by itself: a large abort_V can keep it engaged off upright.
caught = ~isempty(t_catch) && all(abs(wrap_pi(S(2:3,end))) < cfg.upright_tol);
if caught, t = t_catch; else, t = cfg.T_cap; end
xmax = max(abs(S(1,:)));
if ~isfinite(xmax), xmax = 10*cfg.x_ref; caught = false; t = cfg.T_cap; end
J = cfg.w_t*t/cfg.T_cap + cfg.w_x*xmax/cfg.x_ref;
end

function [S, log, t_catch] = dpc_rl_simulate(agent, x0, cfg, T_max)
%DPC_RL_SIMULATE Run the trained policy (greedy, no exploration) from x0.
%   Stops once the true angles have stayed within cfg.upright_tol for
%   cfg.catch_hold seconds, or at T_max.  t_catch is the start of that window
%   ([] if not caught).  S and log are at the plant rate, like dpc_simulate.
if nargin < 2 || isempty(x0), x0 = [0; pi; pi; 0; 0; 0]; end
if nargin < 4 || isempty(T_max), T_max = cfg.T_max; end
agent.UseExplorationPolicy = false;

n_agent = round(T_max/cfg.Ts);  n = n_agent*cfg.n_inner;
S = zeros(6, n+1);  S(:,1) = x0(:);
[log.F, log.F_act, log.a] = deal(NaN(1, n));
[obs, st] = dpc_rl_reset(cfg, x0);
t_up = [];  t_catch = [];  k = 0;

for i = 1:n_agent
    a = getAction(agent, {obs});  a = double(a{1});
    [obs, ~, done, st, Straj, Fcmd, Fact] = dpc_rl_step(a, st, cfg);
    idx = k + (1:cfg.n_inner);
    S(:, idx+1) = Straj;  log.F(idx) = Fcmd;  log.F_act(idx) = Fact;  log.a(idx) = a;
    k = k + cfg.n_inner;

    up = all(abs(wrap_pi(Straj(2:3, :))) < cfg.upright_tol, 1);
    for j = 1:cfg.n_inner                       % track the upright window per plant step
        if up(j)
            if isempty(t_up), t_up = (k - cfg.n_inner + j)*cfg.dt; end
        else
            t_up = [];
        end
    end
    if ~isempty(t_up) && k*cfg.dt - t_up >= cfg.catch_hold, t_catch = t_up; break; end
    if done, break; end
end
S = S(:, 1:k+1);
log.F = log.F(1:k);  log.F_act = log.F_act(1:k);  log.a = log.a(1:k);
log.t = (0:k-1)*cfg.dt;  log.p = cfg.p;  log.c = cfg.c;  log.cfg = cfg;
end

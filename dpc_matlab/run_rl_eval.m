function res = run_rl_eval(n_test, agent_file)
%RUN_RL_EVAL Score the trained RL controller from hanging at rest on the same
% test seeds and with the same J as run_tune, next to the classical defaults.
%   J = w_t*t/T_max + w_x*xmax/x_ref; t = start of a 3 s window with the true
%   angles within upright_tol (T_max if never), xmax = largest true |x|.
%   The classical row is read from dpc_tune_result.mat (tuned = current defaults);
%   there "caught" also needs the LQR to be held, so the two are close, not identical.
if nargin < 1 || isempty(n_test), n_test = 48; end
if nargin < 2 || isempty(agent_file), agent_file = 'dpc_rl_agent.mat'; end
s = load(agent_file, 'agent', 'cfg');  agent = s.agent;  cfg = s.cfg;
seeds = 3e6 + (1:n_test);

[t, x, caught] = deal(zeros(1, n_test));
parfor i = 1:n_test
    rng(seeds(i));
    [S, ~, tc] = dpc_rl_simulate(agent, [0; pi; pi; 0; 0; 0], cfg);
    caught(i) = ~isempty(tc);
    if caught(i), t(i) = tc; else, t(i) = cfg.T_max; end
    x(i) = max(abs(S(1,:)));
    if ~isfinite(x(i)), x(i) = 10*cfg.x_ref; end
end
J = cfg.w_t*t/cfg.T_max + cfg.w_x_eval*x/cfg.x_ref;
res = struct('J', J, 't', t, 'x', x, 'caught', logical(caught), 'seeds', seeds);

fprintf('\n%-18s %7s %7s %10s %9s %9s\n', '', 'mean J', 'caught', 'median t', 'mean |x|', 'worst |x|');
if isfile('dpc_tune_result.mat')
    r = load('dpc_tune_result.mat', 'test');  m = min(n_test, size(r.test.J, 2));
    row('classical (tuned)', r.test.J(3,1:m), r.test.t(3,1:m), r.test.x(3,1:m), logical(r.test.caught(3,1:m)));
end
row('RL (SAC)', J, t, x, res.caught);
save('dpc_rl_eval.mat', '-struct', 'res');
end

function row(name, J, t, x, c)
fprintf('%-18s %7.3f %6.0f%% %9.2fs %8.3fm %8.3fm\n', name, mean(J), 100*mean(c), ...
    median(t(c)), mean(x), max(x));
end

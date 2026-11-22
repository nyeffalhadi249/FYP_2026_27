function result = run_tune(overrides)
%RUN_TUNE Tune LQR Q, kx, kv, catch_V, abort_V and barrier L with CMA-ES.
%   Minimises the mean over noise seeds of J = w_t*t/T_cap + w_x*xmax/x_ref, with R
%   fixed.  Any field of overrides replaces the matching setting below.  Progress
%   is checkpointed, so rerunning after an interruption resumes; delete the
%   checkpoint file to start over.  Use the result in run_swingup with:
%     r = load('dpc_tune_result.mat');  opts = r.best_opts;
if nargin < 1, overrides = struct(); end

cfg.R     = 0.05;
cfg.x0    = [0; pi; pi; 0; 0; 0];
cfg.T_cap = 40;        % run limit; a run not caught by then scores t = T_cap [s]
cfg.w_t   = 1;         % weight on time to catch
cfg.w_x   = 0.5;       % weight on max distance from centre
cfg.x_ref = 0.4;       % distance that scores w_x [m]
cfg.upright_tol = 0.2; % true angles must be within this at the end of the hold [rad]
cfg.n_seeds  = 6;      % noise seeds per candidate, redrawn each generation
cfg.lambda   = 14;     % candidates per generation
cfg.maxgen   = 60;
cfg.sigma0   = 0.2;    % initial step, as a fraction of each log-scaled range
cfg.penalty  = 10;     % cost per squared unit outside the search box
cfg.workers  = 11;     % parallel workers; 0 runs serially
cfg.n_val    = 24;     % seeds used to choose the final candidate
cfg.n_test   = 48;     % seeds used to report it, unseen by everything above
cfg.checkpoint  = 'dpc_tune_checkpoint.mat';
cfg.result_file = 'dpc_tune_result.mat';
%            Q_x   Q_th1  Q_th2  Q_xd  Q_w1  Q_w2   kx   kv  catch_V ratio  L
cfg.lo    = [0.1   1      1      0.01  0.05  0.05   0.1  0.1  5      1.1    0.2];
cfg.hi    = [1000  10000  10000  100   500   500    20   20   500    10     0.8];
cfg.start = [10    100    100    1     5     5      1.5  1.5  50     3      0.4];
fn = fieldnames(overrides);
for k = 1:numel(fn), cfg.(fn{k}) = overrides.(fn{k}); end

if cfg.workers > 0 && isempty(gcp('nocreate'))
    cluster = parcluster('Processes');
    cluster.NumWorkers = cfg.workers;   % this object only; the saved profile is untouched
    parpool(cluster, cfg.workers);
end

u0 = log(cfg.start(:) ./ cfg.lo(:)) ./ log(cfg.hi(:) ./ cfg.lo(:));
fun = @(U, g) dpc_tune_batch(decode_all(U, cfg), 1000*g + (1:cfg.n_seeds), cfg);
o = struct('lambda', cfg.lambda, 'maxgen', cfg.maxgen, 'penalty', cfg.penalty, ...
           'checkpoint', cfg.checkpoint);
[umean, ubest, ~, hist] = dpc_cmaes(fun, u0, cfg.sigma0, o);

% Single-sample scores are noisy, so choose between mean and best on fresh seeds.
val = 2e6 + (1:cfg.n_val);
Jval = dpc_tune_batch(decode_all([umean ubest], cfg), val, cfg);
if Jval(1) <= Jval(2), ufinal = umean; else, ufinal = ubest; end
best_opts = dpc_tune_decode(ufinal, cfg);

% Final comparison on seeds nothing above has seen.
test = 3e6 + (1:cfg.n_test);
start_opts = dpc_tune_decode(u0, cfg);
[~, out] = dpc_tune_batch({struct(), start_opts, best_opts}, test, cfg);
names = {'current defaults', 'CMA-ES start', 'tuned'};
fprintf('\n%-18s %7s %7s %10s %9s %9s\n', '', 'mean J', 'caught', 'median t', 'mean |x|', 'worst |x|');
for k = 1:3
    tc = out.t(k, out.caught(k,:));
    fprintf('%-18s %7.3f %6.0f%% %9.2fs %8.3fm %8.3fm\n', names{k}, mean(out.J(k,:)), ...
        100*mean(out.caught(k,:)), median(tc), mean(out.x(k,:)), max(out.x(k,:)));
end
fprintf('\ntuned parameters:\n');  disp(best_opts);

result = struct('best_opts', best_opts, 'start_opts', start_opts, 'hist', hist, ...
                'test', out, 'test_names', {names}, 'Jval', Jval, 'ufinal', ufinal, 'cfg', cfg);
save(cfg.result_file, '-struct', 'result');
end

function list = decode_all(U, cfg)
list = cell(1, size(U, 2));
for i = 1:size(U, 2), list{i} = dpc_tune_decode(U(:,i), cfg); end
end

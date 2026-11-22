function cfg = dpc_rl_config(overrides)
%DPC_RL_CONFIG Settings for the end-to-end RL controller (swing-up and balance).
%   Any field of overrides replaces the matching setting.  The plant, noise,
%   actuator lag and cart barrier come from dpc_params / dpc_ctrl_defaults, so
%   the agent sees the same simulation as the classical controller.
if nargin < 1, overrides = struct(); end

% ---- timing ----
cfg.dt   = 1e-3;     % plant, EKF and barrier rate [s] (as dpc_simulate)
cfg.Ts   = 0.02;     % agent rate: action held for Ts/dt plant steps [s]
cfg.T_ep = 10;       % training episode length [s]

% ---- observation scaling (observations come from the EKF estimate) ----
cfg.x_scale  = 0.4;  % [m]
cfg.xd_scale = 2;    % [m/s]
cfg.w_scale  = 10;   % [rad/s]

% ---- reward, from the TRUE state ----
%   r = up + w_bonus*[upright and slow] - w_x*(x/x_scale)^2 - w_u*a^2 - w_du*(a - a_prev)^2
%   up = (1 + tip height/(l1 + l2))/2 runs from 0 hanging to 1 upright.
cfg.w_bonus = 1;     % extra reward per step while held upright
cfg.tol_th  = 0.2;   % |angle| for the bonus [rad]
cfg.tol_w   = 2;     % |angular rate| for the bonus [rad/s]
cfg.w_x     = 0.2;   % cart position
cfg.w_u     = 0.01;  % force, a = F/F_max
cfg.w_du    = 0.05;  % change in force between agent steps
cfg.x_term  = 0.6;   % episode ends if the true |x| passes this [m]
cfg.term_penalty = 50;

% ---- training start states (evaluation always starts hanging at rest) ----
cfg.p_hang = 0.5;    % near hanging
cfg.p_up   = 0.2;    % near upright, so balance is learnt early
                     % the rest: random angles and rates anywhere

% ---- agent (SAC) ----
cfg.hidden      = 256;
cfg.gamma       = 0.99;
cfg.buffer      = 1e6;
cfg.batch       = 256;
cfg.lr          = 3e-4;
cfg.tau_target  = 5e-3;
cfg.warm_start  = 2000;   % samples before learning starts
cfg.learn_every = 500;    % gradient steps happen every learn_every samples,
cfg.learn_batches = 500;  % learn_batches at a time: 1 update per sample, batched
                          % (about 7x faster than updating every sample)

% ---- training ----
cfg.max_episodes = 3000;  % per call of run_rl_train
cfg.workers      = 0;     % parallel experience workers; 0 trains serially.  The
                          % learner is the bottleneck, so workers barely help.
cfg.save_every   = 50;    % checkpoint every this many episodes
cfg.save_dir     = 'rl_checkpoints';
cfg.agent_file   = 'dpc_rl_agent.mat';

% ---- evaluation: same scoring as run_tune ----
cfg.T_max       = 40;     % [s]
cfg.catch_hold  = 3;      % true angles within upright_tol this long counts as caught [s]
cfg.upright_tol = 0.2;    % [rad]
cfg.w_t = 1;  cfg.w_x_eval = 0.5;  cfg.x_ref = 0.4;

fn = fieldnames(overrides);
for k = 1:numel(fn), cfg.(fn{k}) = overrides.(fn{k}); end

cfg.n_inner = round(cfg.Ts/cfg.dt);
cfg.p = dpc_params();
cfg.c = dpc_ctrl_defaults(cfg.p, cfg.dt);   % barrier settings and F_max
end

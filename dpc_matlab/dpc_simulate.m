function [S, log, t_catch] = dpc_simulate(Tend, x0, opts)
%DPC_SIMULATE Fixed-step RK4 simulation with the controller at the same rate
% (zero-order hold on F).
%   [S, log, t_catch] = dpc_simulate(Tend, x0, opts)
%   x0 defaults to hanging at rest; opts overrides controller defaults.
%   t_catch is the time of the latest LQR entry ([] if not in LQR at the end).
%   With c.until_caught = true, Tend is ignored: the run stops once LQR has
%   been held for c.catch_hold seconds, or at c.T_max with t_catch = [].
if nargin < 1 || isempty(Tend), Tend = 20; end
if nargin < 2 || isempty(x0),   x0 = [0; pi; pi; 0; 0; 0]; end
if nargin < 3, opts = struct(); end

dt = 1e-3;
p  = dpc_params(opts);
c  = dpc_ctrl_defaults(p, dt, opts);

if c.until_caught, Tend = c.T_max; end
n = round(Tend/dt);
S = zeros(6, n+1);  S(:,1) = x0(:);
log.t = (0:n-1)*dt;
[log.F, log.F_nom, log.F_act, log.m21b, log.Etilde, log.th1d, log.uE, log.mode, log.V] = deal(NaN(1, n));
t_catch = [];

% actuator lag: exact ZOH discretisation of tau*dF/dt = F_cmd - F_act
alpha_act = exp(-dt / p.tau_act);   % pole of discrete lag filter

F_act     = 0;      % actual force on plant (starts at rest)
F_act_ekf = 0;      % copy of F_act used for the next EKF predict step

% EKF: initial estimate = known initial state; moderate initial covariance
x_hat = x0(:);
P_ekf = diag([1e-6 1e-6 1e-6 1e-4 1e-4 1e-4]);

for k = 1:n
    t = log.t(k);

    % --- noisy angle measurements from encoders ---
    z_meas = S(2:3, k) + p.noise_th_std * randn(2, 1);

    % --- EKF: predict (using last applied force) then update with encoders ---
    [x_hat, P_ekf] = dpc_ekf(x_hat, P_ekf, F_act_ekf, z_meas, p, dt);

    % --- controller uses EKF state estimate ---
    [F_cmd, c, info] = dpc_controller(t, x_hat, c, p);

    if c.mode == 2
        if isempty(t_catch), t_catch = t; end
    else
        t_catch = [];
    end
    log.F(k)     = F_cmd;  log.F_nom(k) = info.F_nom;  log.F_act(k) = F_act;
    log.mode(k)  = c.mode;
    log.m21b(k)  = info.m21b;  log.Etilde(k) = info.Etilde;  log.V(k) = info.V;
    log.th1d(k)  = info.th1d;  log.uE(k) = info.uE;

    % --- advance TRUE plant state with actual (lagged) force ---
    s  = S(:,k);
    k1 = dpc_dynamics(s,           F_act, p);
    k2 = dpc_dynamics(s + dt/2*k1, F_act, p);
    k3 = dpc_dynamics(s + dt/2*k2, F_act, p);
    k4 = dpc_dynamics(s + dt*k3,   F_act, p);
    S(:,k+1) = s + dt/6*(k1 + 2*k2 + 2*k3 + k4);

    % save the force just applied so the EKF can use it in its predict step
    F_act_ekf = F_act;

    % advance lag state: F_act[k+1] = alpha*F_act[k] + (1-alpha)*F_cmd[k]
    F_act = alpha_act * F_act + (1 - alpha_act) * F_cmd;

    held = ~isempty(t_catch) && t - t_catch >= c.catch_hold;
    if c.until_caught && held, break; end
end
if c.until_caught
    if ~held, t_catch = []; end
    S = S(:, 1:k+1);
    fn = fieldnames(log);
    for i = 1:numel(fn)
        log.(fn{i}) = log.(fn{i})(1:k);
    end
end
log.n_abort = c.n_abort;
log.p = p;  log.c = c;
end

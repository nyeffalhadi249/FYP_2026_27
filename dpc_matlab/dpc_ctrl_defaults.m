function c = dpc_ctrl_defaults(p, dt, opts)
%DPC_CTRL_DEFAULTS Controller gains and initial internal state.
%   Any field in opts overrides the default of the same name.
if nargin < 3, opts = struct(); end

c.dt = dt;
% energy-based reference
c.kE       = 30;          % energy pumping gain
c.uE_max   = 6;           % cap on energy-shaping cart acceleration [m/s^2]
c.kx       = 17.11202817740562;   % cart centring (CMA-ES, run_tune)
c.kv       = 4.1276736392430236;  % (CMA-ES, run_tune)
c.dE       = 0.02*p.E_R;  % aim slightly above E_r to beat damping
c.seed     = 0.5;         % decaying kick so pumping starts from rest
c.tau_seed = 0.003;
% PFL outer loop
c.kp = 100;
c.kd = 20;
% coast band with hysteresis (m21b = 0.08 at upright for these parameters)
c.eps_in  = 0.012;
c.eps_out = 0.020;
c.coast   = 'hold';       % 'hold' (xdd = 0) or 'free' (F = 0)
% LQR catch: cost-to-go z'Pz (cart position excluded)
c.catch_V = 64.038189923448101;   % (CMA-ES, run_tune)
c.catch_x = 0.6;
c.abort_V = 196.64643336650994;   % catch lost -> back to swing-up (CMA-ES, run_tune)
c.abort_x = 0.4;
c.F_max   = 30;           % actuator limit [N]
% cart barrier h(x) = -(x - L)(x + L), relative degree 2
c.cbf_L  = 0.36708529316722999;   % cart limit [m] (CMA-ES, run_tune)
c.cbf_a1 = 10;            % class-K gains on h and on hd + a1*h [1/s]
c.cbf_a2 = 10;
% simulate until caught (dpc_simulate): stop after holding LQR this long
c.until_caught = true;
c.catch_hold   = 3;       % continuous time in LQR that counts as caught [s]
c.T_max        = 120;     % give up after this long; replaces Tend [s]

fn = fieldnames(opts);
for k = 1:numel(fn)
    c.(fn{k}) = opts.(fn{k});
end

% internal state
c.mode = 0;  c.th1d = NaN;  c.th1d_dot = NaN;  c.n_abort = 0;
end

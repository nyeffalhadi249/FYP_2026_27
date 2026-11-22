function [F, c, info] = dpc_controller(t, s, c, p)
%DPC_CONTROLLER One step of the swing-up / catch controller.
%   c is the controller struct (gains + internal state); see dpc_ctrl_defaults.
%   Modes: 0 = PFL (energy reference), 1 = COAST, 2 = LQR.
%   The output of every mode passes through the cart barrier (dpc_cbf).
[F_nom, c, info] = mode_law(t, s, c, p);
F = dpc_cbf(F_nom, s, c, p);
info.F_nom = F_nom;
end

function [F, c, info] = mode_law(t, s, c, p)
q = s(1:3);  qd = s(4:6);
T = dpc_terms(q, qd, p);
info = struct('m21b', T.m21b, 'Etilde', T.Ep - p.E_R, 'V', T.V, ...
              'th1d', NaN, 'uE', NaN);

if isnan(c.th1d)                      % first call: seed the reference
    c.th1d = q(2);  c.th1d_dot = qd(2);
end

% ---------------- LQR catch / abort ----------------
if c.mode ~= 2 && T.V < c.catch_V && abs(q(1)) < c.catch_x
    c.mode = 2;
elseif c.mode == 2 && (T.V > c.abort_V || abs(q(1)) > c.abort_x)
    c.mode = 0;                       % missed catch: back to swing-up, retry
    c.th1d = q(2);  c.th1d_dot = qd(2);
    c.n_abort = c.n_abort + 1;
end
if c.mode == 2
    z = [q(1); wrap_pi(q(2)); wrap_pi(q(3)); qd];
    F = sat(-p.K_lqr*z, c.F_max);
    return
end

% ---------------- energy-based reference ----------------
Et = T.Ep - (p.E_R + c.dE);
w  = T.w + c.seed*exp(-t/c.tau_seed)*(p.a1 + p.a2);   % kick from rest
uE = sat(c.kE*Et*w, c.uE_max) - c.kx*q(1) - c.kv*qd(1);
th1dd_d = -(T.m21b*uE + T.h2b) / T.m22b;              % no singularity here
info.uE = uE;

% ---------------- coast through the singular band ----------------
if c.mode == 0 && abs(T.m21b) < c.eps_in
    c.mode = 1;
elseif c.mode == 1 && abs(T.m21b) > c.eps_out
    c.mode = 0;
    c.th1d = q(2);  c.th1d_dot = qd(2);               % bumpless resume
end

if c.mode == 1
    c.th1d = q(2);  c.th1d_dot = qd(2);               % reference follows plant
    info.th1d = c.th1d;
    if strcmp(c.coast, 'hold')                        % cart held: xdd = 0
        Mq = T.Mq;
        th_dd = Mq(2:3,2:3) \ (-T.h(2:3));
        F = Mq(1,2:3)*th_dd + T.h(1);
    else                                              % cart free
        F = 0;
    end
    F = sat(F, c.F_max);
    return
end

% ---------------- PFL tracking ----------------
v = th1dd_d - c.kd*(qd(2) - c.th1d_dot) - c.kp*(q(2) - c.th1d);
F = sat(dpc_pfl_force(q, T, v, p), c.F_max);
info.th1d = c.th1d;

% integrate the reference (forward Euler at the controller rate)
c.th1d     = c.th1d + c.dt*c.th1d_dot;
c.th1d_dot = c.th1d_dot + c.dt*th1dd_d;
end

function y = sat(u, umax)
y = min(max(u, -umax), umax);
end

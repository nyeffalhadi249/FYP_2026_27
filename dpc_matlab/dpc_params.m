function p = dpc_params(opts)
%DPC_PARAMS Plant parameters, lumped terms and upright LQR for the double
% pendulum on a cart.  opts.lqr_Q (6-vector diagonal) and opts.lqr_R override
% the LQR weights.
%   q = [x; th1; th2], absolute angles from the UPWARD vertical.
%   M(q) qdd + h(q,qd) = B F,  h = C qd + D qd + G,  B = [1;0;0].
%   d1 damps the cart-link1 pin, d2 the link1-link2 pin.

% ---- physical parameters (uniform rods) ----
p.M  = 1.0;                 % cart mass [kg]
p.m1 = 0.30;  p.l1 = 0.40;  % link 1 mass [kg], length [m]
p.m2 = 0.20;  p.l2 = 0.40;  % link 2
p.d1 = 0.004; p.d2 = 0.004; % viscous joint damping [N m s/rad]
p.g  = 9.81;
p.lc1 = p.l1/2;  p.lc2 = p.l2/2;
p.I1  = p.m1*p.l1^2/12;  p.I2 = p.m2*p.l2^2/12;

% ---- lumped parameters ----
p.a0 = p.M + p.m1 + p.m2;
p.a1 = p.m1*p.lc1 + p.m2*p.l1;
p.a2 = p.m2*p.lc2;
p.b1 = p.m1*p.lc1^2 + p.m2*p.l1^2 + p.I1;
p.b2 = p.m2*p.lc2^2 + p.I2;
p.c  = p.m2*p.l1*p.lc2;

p.E_R = p.g*(p.a1 + p.a2);   % upright-at-rest pendulum energy (cart frame)

% ---- sensor noise (angle encoders, 1-sigma) ----
p.noise_th_std = 0.002;      % ~0.11 deg RMS, typical optical encoder [rad]

% ---- actuator lag (first-order: tau*dF/dt = F_cmd - F_actual) ----
p.tau_act = 0.005;           % 5 ms (~200 Hz servo bandwidth) [s]

% ---- LQR about upright (linearised, with damping) ----
M0 = [p.a0 p.a1 p.a2; p.a1 p.b1 p.c; p.a2 p.c p.b2];
K0 = diag([0, -p.a1*p.g, -p.a2*p.g]);
Dm = [0 0 0; 0 p.d1+p.d2 -p.d2; 0 -p.d2 p.d2];
A  = [zeros(3) eye(3); -M0\K0 -M0\Dm];
B  = [zeros(3,1); M0\[1;0;0]];
% Q and R from CMA-ES (run_tune); full precision reproduces the tuned runs exactly
Q  = diag([73.328106302558311 4.9231127991873596 7.0910226540219377 ...
           0.20896822247978933 10.491806987997181 12.177730296101281]);
R  = 0.05;
if nargin >= 1 && isfield(opts, 'lqr_Q'), Q = diag(opts.lqr_Q); end
if nargin >= 1 && isfield(opts, 'lqr_R'), R = opts.lqr_R; end
P  = care_hamiltonian(A, B, Q, R);
p.K_lqr = R \ (B'*P);
p.P_lqr = P;
p.A_lin = A;  p.B_lin = B;
end

function P = care_hamiltonian(A, B, Q, R)
% Stabilising solution of A'P + PA - P B R^-1 B' P + Q = 0 from the stable
% invariant subspace of the Hamiltonian (no Control System Toolbox needed).
n = size(A,1);
H = [A, -B*(R\B'); -Q, -A'];
[V, D] = eig(H);
U = V(:, real(diag(D)) < 0);
P = real(U(n+1:end,:) / U(1:n,:));
P = (P + P')/2;
end

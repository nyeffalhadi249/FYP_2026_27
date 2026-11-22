function J = dpc_jacobian(s, F, p)
%DPC_JACOBIAN Analytic Jacobian d(sdot)/ds of dpc_dynamics.
%   s = [x; th1; th2; xd; th1d; th2d].  Differentiating M(q) qdd + h = [F;0;0]:
%     d(qdd)/dq_i  = M \ (-dh/dq_i - (dM/dq_i) qdd)
%     d(qdd)/dqd_j = M \ (-dh/dqd_j)
%   x and xd appear in neither M nor h, so their columns are zero.
q = s(1:3);  qd = s(4:6);
t1 = q(2);  t2 = q(3);  w1 = qd(2);  w2 = qd(3);
c1 = cos(t1);  c2 = cos(t2);  c12 = cos(t1 - t2);
s1 = sin(t1);  s2 = sin(t2);  s12 = sin(t1 - t2);

[Mq, h] = dpc_model(q, qd, p);
qdd  = Mq \ ([F; 0; 0] - h);
xdd  = qdd(1);  t1dd = qdd(2);  t2dd = qdd(3);

% (dM/dq_i) qdd
dM_t1 = [ -p.a1*s1*t1dd;
          -p.a1*s1*xdd - p.c*s12*t2dd;
          -p.c*s12*t1dd ];
dM_t2 = [ -p.a2*s2*t2dd;
           p.c*s12*t2dd;
          -p.a2*s2*xdd + p.c*s12*t1dd ];

% dh/dq_i
dh_t1 = [ -p.a1*c1*w1^2;
           p.c*c12*w2^2 - p.a1*p.g*c1;
          -p.c*c12*w1^2 ];
dh_t2 = [ -p.a2*c2*w2^2;
          -p.c*c12*w2^2;
           p.c*c12*w1^2 - p.a2*p.g*c2 ];

% dh/dqd_j
dh_w1 = [ -2*p.a1*s1*w1;
           p.d1 + p.d2;
          -2*p.c*s12*w1 - p.d2 ];
dh_w2 = [ -2*p.a2*s2*w2;
           2*p.c*s12*w2 - p.d2;
           p.d2 ];

dqdd_dq  = Mq \ [zeros(3,1), -dh_t1 - dM_t1, -dh_t2 - dM_t2];
dqdd_dqd = Mq \ [zeros(3,1), -dh_w1, -dh_w2];

J = [zeros(3), eye(3);
     dqdd_dq,  dqdd_dqd];
end

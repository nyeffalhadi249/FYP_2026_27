function T = dpc_terms(q, qd, p)
%DPC_TERMS Quantities used by the swing-up controller.
%   T.Ep    pendulum energy in the cart frame
%   T.w     a1 cos(th1) th1d + a2 cos(th2) th2d   (power-input direction)
%   T.m21b, T.m22b, T.h2b   reduced terms after eliminating th2 from row 2:
%           m21b*xdd + m22b*th1dd + h2b = 0
%   T.V     LQR cost-to-go with wrapped angles, cart position excluded
t1 = q(2);  t2 = q(3);  w1 = qd(2);  w2 = qd(3);
c1 = cos(t1);  c2 = cos(t2);  c12 = cos(t1 - t2);
[Mq, h] = dpc_model(q, qd, p);

T.Mq = Mq;  T.h = h;
T.Ep = 0.5*p.b1*w1^2 + 0.5*p.b2*w2^2 + p.c*c12*w1*w2 ...
     + p.g*(p.a1*c1 + p.a2*c2);
T.w  = p.a1*c1*w1 + p.a2*c2*w2;
T.m21b = p.a1*c1 - (p.c*p.a2/p.b2)*c12*c2;
T.m22b = p.b1 - (p.c^2/p.b2)*c12^2;          % > 0 everywhere
T.h2b  = h(2) - (p.c/p.b2)*c12*h(3);

z = [0; wrap_pi(t1); wrap_pi(t2); qd(:)];
T.V = z' * p.P_lqr * z;
end

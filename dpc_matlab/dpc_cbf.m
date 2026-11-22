function F = dpc_cbf(F_nom, s, c, p)
%DPC_CBF Clip the force so the cart stays where h(x) = -(x - L)(x + L) >= 0.
%   h has relative degree 2 in F, so the high-order CBF condition is
%     hdd + (a1 + a2) hd + a1 a2 h >= 0,   hd = -2 x xd,  hdd = -2 xd^2 - 2 x xdd,
%   with xdd = xdd0 + w1 F taken from row 1 of M(q) \ ([F;0;0] - h_dyn).
%   The condition is linear in F and gives one bound, set by the sign of x.
%   At x = 0 F has no effect on it, so no bound applies there.
x = s(1);  xd = s(4);
[Mq, h_dyn] = dpc_model(s(1:3), s(4:6), p);
w = Mq \ [1; 0; 0];
xdd0 = -w' * h_dyn;

L    = c.cbf_L;
hb   = -(x - L)*(x + L);
hbd  = -2*x*xd;
psi  = -2*xd^2 - 2*x*xdd0 + (c.cbf_a1 + c.cbf_a2)*hbd + c.cbf_a1*c.cbf_a2*hb;
LgLf = -2*x*w(1);

F = F_nom;
if LgLf > 0
    F = max(F, -psi/LgLf);
elseif LgLf < 0
    F = min(F, -psi/LgLf);
end
F = min(max(F, -c.F_max), c.F_max);   % the actuator limit wins over the barrier
end

function F = dpc_pfl_force(q, T, v, p)
%DPC_PFL_FORCE Non-collocated PFL: cart force that gives th1dd = v.
%   Divides by m21b, so only call it away from the singular band.
c1 = cos(q(2));  c2 = cos(q(3));  c12 = cos(q(2) - q(3));
xdd  = -(T.m22b*v + T.h2b) / T.m21b;
t2dd = -(p.a2*c2*xdd + p.c*c12*v + T.h(3)) / p.b2;
F    = p.a0*xdd + p.a1*c1*v + p.a2*c2*t2dd + T.h(1);
end

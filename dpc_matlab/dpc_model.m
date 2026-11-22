function [Mq, h] = dpc_model(q, qd, p)
%DPC_MODEL Mass matrix and h = C qd + D qd + G for the double pendulum on a cart.
t1 = q(2);  t2 = q(3);  w1 = qd(2);  w2 = qd(3);
c1 = cos(t1);  c2 = cos(t2);  c12 = cos(t1 - t2);
s1 = sin(t1);  s2 = sin(t2);  s12 = sin(t1 - t2);

Mq = [p.a0      p.a1*c1   p.a2*c2;
      p.a1*c1   p.b1      p.c*c12;
      p.a2*c2   p.c*c12   p.b2];

h = [ -p.a1*s1*w1^2 - p.a2*s2*w2^2;
       p.c*s12*w2^2 + (p.d1 + p.d2)*w1 - p.d2*w2 - p.a1*p.g*s1;
      -p.c*s12*w1^2 + p.d2*(w2 - w1) - p.a2*p.g*s2 ];
end

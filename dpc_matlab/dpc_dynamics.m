function sdot = dpc_dynamics(s, F, p)
%DPC_DYNAMICS State derivative, s = [x; th1; th2; xd; th1d; th2d].
q = s(1:3);  qd = s(4:6);
[Mq, h] = dpc_model(q, qd, p);
sdot = [qd; Mq \ ([F; 0; 0] - h)];
end

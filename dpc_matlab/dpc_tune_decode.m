function opts = dpc_tune_decode(u, cfg)
%DPC_TUNE_DECODE Map a point in [0,1]^11 to dpc_simulate options.
%   Each coordinate is log-scaled between cfg.lo and cfg.hi.  Order:
%   Q diagonal (6), kx, kv, catch_V, abort_V/catch_V, cbf_L.
v = cfg.lo(:) .* (cfg.hi(:) ./ cfg.lo(:)).^u(:);
opts.lqr_Q   = v(1:6)';
opts.lqr_R   = cfg.R;
opts.kx      = v(7);
opts.kv      = v(8);
opts.catch_V = v(9);
opts.abort_V = v(9) * v(10);   % ratio > 1 keeps abort_V above catch_V
opts.cbf_L   = v(11);
end

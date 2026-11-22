function [Jmean, out] = dpc_tune_batch(optsList, seeds, cfg)
%DPC_TUNE_BATCH Score every candidate on every seed, in parallel if a pool is open.
%   All candidates share the same seeds, so they are compared under equal noise.
%   Jmean has one entry per candidate; out holds candidate-by-seed J, t, xmax, caught.
nc = numel(optsList);  ns = numel(seeds);
[ic, is] = ndgrid(1:nc, 1:ns);
ic = ic(:);  is = is(:);
[J, t, x, c] = deal(zeros(nc*ns, 1));

state = rng;   % without a pool the runs execute here and would reseed the optimizer
parfor k = 1:nc*ns
    [J(k), t(k), x(k), c(k)] = dpc_tune_cost(optsList{ic(k)}, seeds(is(k)), cfg);
end
rng(state);

out.J = reshape(J, nc, ns);
out.t = reshape(t, nc, ns);
out.x = reshape(x, nc, ns);
out.caught = reshape(c, nc, ns) > 0;
Jmean = mean(out.J, 2);
end

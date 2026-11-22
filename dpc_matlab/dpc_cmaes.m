function [xmean, xbest, fbest, hist] = dpc_cmaes(fun, x0, sigma, o)
%DPC_CMAES Minimise fun over the box [0,1]^n with standard (mu/mu_w, lambda) CMA-ES.
%   fun(X, gen) takes candidates as columns of X and returns one cost per column.
%   Candidates outside the box are clipped for evaluation and pay a quadratic
%   penalty.  o: lambda, maxgen, penalty, and optionally checkpoint (.mat path,
%   saved every generation and resumed from if it exists).
%   xmean is the final distribution mean; xbest the best single sample seen.
n  = numel(x0);
xmean = x0(:);
lambda = o.lambda;
mu = floor(lambda/2);
w  = log(mu + 0.5) - log(1:mu)';
w  = w / sum(w);
mueff = 1 / sum(w.^2);

cc = (4 + mueff/n) / (n + 4 + 2*mueff/n);
cs = (mueff + 2) / (n + mueff + 5);
c1 = 2 / ((n + 1.3)^2 + mueff);
cmu = min(1 - c1, 2*(mueff - 2 + 1/mueff) / ((n + 2)^2 + mueff));
damps = 1 + 2*max(0, sqrt((mueff - 1)/(n + 1)) - 1) + cs;
chiN = sqrt(n) * (1 - 1/(4*n) + 1/(21*n^2));

pc = zeros(n,1);  ps = zeros(n,1);  C = eye(n);
xbest = xmean;  fbest = inf;  gen0 = 0;
hist = struct('fmin', [], 'fmed', [], 'sigma', [], 'xmean', []);

ckpt = isfield(o, 'checkpoint') && ~isempty(o.checkpoint);
if ckpt && exist(o.checkpoint, 'file')
    load(o.checkpoint, 'xmean', 'sigma', 'pc', 'ps', 'C', 'xbest', 'fbest', 'gen0', 'hist', 'rng_state');
    rng(rng_state);
    fprintf('resumed from %s at generation %d\n', o.checkpoint, gen0);
end

for gen = gen0+1:o.maxgen
    [B, D2] = eig((C + C')/2);
    D = sqrt(max(diag(D2), 1e-20));
    invsqrtC = B * diag(1 ./ D) * B';

    X  = xmean + sigma * (B * (D .* randn(n, lambda)));
    Xc = min(max(X, 0), 1);
    f  = fun(Xc, gen);
    f  = f(:) + o.penalty * sum((X - Xc).^2, 1)';

    [fs, ix] = sort(f);
    if fs(1) < fbest, fbest = fs(1);  xbest = Xc(:, ix(1)); end

    xold  = xmean;
    sel   = X(:, ix(1:mu));
    xmean = sel * w;
    step  = (xmean - xold) / sigma;

    ps = (1 - cs)*ps + sqrt(cs*(2 - cs)*mueff) * (invsqrtC * step);
    hsig = norm(ps) / sqrt(1 - (1 - cs)^(2*gen)) / chiN < 1.4 + 2/(n + 1);
    pc = (1 - cc)*pc + hsig * sqrt(cc*(2 - cc)*mueff) * step;

    Y = (sel - xold) / sigma;
    C = (1 - c1 - cmu)*C + c1*(pc*pc' + (1 - hsig)*cc*(2 - cc)*C) + cmu*(Y*diag(w)*Y');
    sigma = sigma * exp((cs/damps) * (norm(ps)/chiN - 1));

    hist.fmin(end+1)    = fs(1);
    hist.fmed(end+1)    = median(fs);
    hist.sigma(end+1)   = sigma;
    hist.xmean(:,end+1) = xmean;
    if ~isfield(o, 'quiet') || ~o.quiet
        fprintf('gen %3d  fmin %.4f  fmed %.4f  fbest %.4f  sigma %.4f\n', gen, fs(1), median(fs), fbest, sigma);
    end

    if ckpt
        gen0 = gen;  rng_state = rng;
        save(o.checkpoint, 'xmean', 'sigma', 'pc', 'ps', 'C', 'xbest', 'fbest', 'gen0', 'hist', 'rng_state');
    end
end
xmean = min(max(xmean, 0), 1);
end

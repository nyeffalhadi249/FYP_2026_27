%RUN_RL_SWINGUP Swing-up and balance with the trained RL (SAC) controller.
%   Needs dpc_rl_agent.mat from run_rl_train (or set agent_file to a
%   checkpoint in rl_checkpoints).  Same noise, EKF, actuator lag and cart
%   barrier as run_swingup.
clear; close all;

agent_file = 'dpc_rl_agent.mat';
x0   = [0; pi; pi; 0; 0; 0];       % hanging at rest
seed = 1;                          % noise seed

s = load(agent_file);  fn = fieldnames(s);
agent = s.(fn{find(contains(fn, 'agent', 'IgnoreCase', true), 1)});
if isfield(s, 'cfg'), cfg = s.cfg; else, cfg = dpc_rl_config(); end

rng(seed);  tic;
[S, log, t_catch] = dpc_rl_simulate(agent, x0, cfg);
Tend = numel(log.t)*cfg.dt;
fprintf('simulated %.1f s in %.1f s wall time\n', Tend, toc);
if isempty(t_catch)
    fprintf('not held upright within %.1f s\n', Tend);
else
    fprintf('upright from t = %.3f s (held %.0f s)\n', t_catch, cfg.catch_hold);
end
fprintf('max |x| = %.2f m, max |F| = %.1f N\n', max(abs(S(1,:))), max(abs(log.F)));

p = log.p;  t = log.t;  X = S(:, 1:end-1);
blue = [42 120 214]/255;  orange = [235 104 52]/255;  red = [214 120 42]/255;

figure('Name', 'RL swing-up time history', 'Position', [100 100 800 700]);
subplot(3,1,1); hold on;
plot(t, wrap_pi(X(2,:)), 'Color', blue, 'LineWidth', 1.5);
plot(t, wrap_pi(X(3,:)), 'Color', orange, 'LineWidth', 1.5);
ylabel('angle [rad]'); ylim([-pi pi]);
set(gca, 'YTick', [-pi 0 pi], 'YTickLabel', {'-\pi', '0', '\pi'});
legend({'\theta_1', '\theta_2'}, 'Orientation', 'horizontal', 'Location', 'southwest');
title('End-to-end SAC controller (EKF observations, cart barrier on the output)');
subplot(3,1,2); hold on;
plot(t, X(1,:), 'Color', blue, 'LineWidth', 1.5);
plot([0 Tend], cfg.c.cbf_L*[1 1], ':', 'Color', [0.5 0.5 0.5]);
plot([0 Tend], -cfg.c.cbf_L*[1 1], ':', 'Color', [0.5 0.5 0.5]);
ylabel('cart x [m]');
subplot(3,1,3); hold on;
plot(t, log.F_act, 'Color', blue, 'LineWidth', 1.0);
plot(t, log.a*cfg.c.F_max, 'Color', red, 'LineWidth', 1.0);
legend({'applied (lagged, after barrier)', 'agent command'}, 'Location', 'southwest');
ylabel('force F [N]'); xlabel('time [s]');

% ---------------- animation ----------------
fig = figure('Name', 'RL swing-up animation', 'Position', [950 300 640 380]);
axa = axes(fig); hold(axa, 'on'); axis(axa, 'equal');
xlim(axa, [-1.4 1.4]); ylim(axa, [-0.95 0.95]); set(axa, 'YTick', []);
xlabel(axa, 'x [m]');
plot(axa, [-1.4 1.4], [0 0], 'Color', [0.85 0.85 0.85], 'LineWidth', 2);
cart = patch(axa, [-0.1 0.1 0.1 -0.1], [-0.05 -0.05 0.05 0.05], [0.32 0.32 0.3], 'EdgeColor', 'none');
link = plot(axa, NaN, NaN, '-o', 'Color', blue, 'LineWidth', 3, 'MarkerSize', 4, 'MarkerFaceColor', blue);
txt  = text(axa, -1.35, 0.85, '');
fps = 30;  step = round(1/(fps*cfg.dt));
for k = 1:step:numel(t)
    if ~isvalid(fig), break; end
    x = X(1,k);  t1 = X(2,k);  t2 = X(3,k);
    p1 = [x + p.l1*sin(t1), p.l1*cos(t1)];
    p2 = p1 + [p.l2*sin(t2), p.l2*cos(t2)];
    set(cart, 'XData', x + [-0.1 0.1 0.1 -0.1], 'YData', [-0.05 -0.05 0.05 0.05]);
    set(link, 'XData', [x p1(1) p2(1)], 'YData', [0 p1(2) p2(2)]);
    set(txt, 'String', sprintf('t = %5.2f s   RL (SAC)', t(k)));
    drawnow;  pause(1/fps);
end

%RUN_SWINGUP Energy-based swing-up of a double pendulum on a cart.
%   Non-collocated PFL on theta1 tracks an energy-based reference; PFL is
%   suspended while |m21_bar| is small (the links swing through the singular
%   set with the cart held still); LQR catches near upright and hands back to
%   swing-up if the catch is lost.
%
%   Run from this folder. Works in MATLAB and Octave, no toolboxes needed.
clear; close all;

Tend = 30;                         % [s]
x0   = [0; pi; pi; 0; 0; 0];       % hanging at rest
opts = struct();                   % e.g. struct('coast','free','kE',15)
save_gif = false;                  % set true to write swingup.gif

tic;
[S, log, t_catch] = dpc_simulate(Tend, x0, opts);
Tend = numel(log.t)*log.c.dt;      % actual run length
fprintf('simulated %.1f s in %.1f s wall time\n', Tend, toc);
if isempty(t_catch)
    fprintf('not caught within %.1f s (LQR aborts: %d)\n', Tend, log.n_abort);
else
    fprintf('caught at t = %.3f s (LQR aborts: %d)\n', t_catch, log.n_abort);
end
fprintf('max |x| = %.2f m, max |F| = %.1f N\n', max(abs(S(1,:))), max(abs(log.F)));

p = log.p;  t = log.t;  X = S(:, 1:end-1);

% ---------------- time histories ----------------
blue = [42 120 214]/255;  orange = [235 104 52]/255;  aqua = [27 175 122]/255;
red = [214 120 42]/255;
coastC = [217 216 211]/255;  lqrC = [212 236 226]/255;

figure('Name', 'Swing-up time history', 'Position', [100 100 800 950]);
ax = cell(1, 5);                   % cell, so handles stay graphics objects in MATLAB

ax{1} = subplot(5,1,1); hold on;
h1 = plot(t, nan_jumps(wrap_pi(X(2,:))), 'Color', blue, 'LineWidth', 1.5);
h2 = plot(t, nan_jumps(wrap_pi(log.th1d)), ':', 'Color', blue, 'LineWidth', 1.2);
h3 = plot(t, nan_jumps(wrap_pi(X(3,:))), 'Color', orange, 'LineWidth', 1.5);
ylabel('angle [rad]'); ylim([-pi pi]);
set(gca, 'YTick', [-pi 0 pi], 'YTickLabel', {'-\pi', '0', '\pi'});
legend([h1 h2 h3], {'\theta_1', '\theta_1^d', '\theta_2'}, ...
       'Orientation', 'horizontal', 'Location', 'southwest');
title({'Energy-based swing-up: non-collocated PFL on \theta_1, cart-held coast, LQR catch', ...
       'shading: grey = coast (PFL suspended), green = LQR'});

ax{2} = subplot(5,1,2); hold on;
plot(t, log.Etilde, 'Color', blue, 'LineWidth', 1.5);
plot([0 Tend], [0 0], 'Color', [0.32 0.32 0.3], 'LineWidth', 0.8);
ylabel('E_p - E_r [J]');

ax{3} = subplot(5,1,3); hold on;
plot(t, log.m21b, 'Color', aqua, 'LineWidth', 1.5);
e = log.c.eps_in;
patch([t(1) t(end) t(end) t(1)], [-e -e e e], orange, ...
      'FaceAlpha', 0.2, 'EdgeColor', 'none');
plot([0 Tend], [0 0], 'Color', [0.32 0.32 0.3], 'LineWidth', 0.8);
ylabel('m_{21} bar [kg m]');

ax{4} = subplot(5,1,4); hold on;
plot(t, X(1,:), 'Color', blue, 'LineWidth', 1.5);
ylabel('cart x [m]');

ax{5} = subplot(5,1,5); hold on;
plot(t, log.F_act, 'Color', blue, 'LineWidth', 1.0);
plot(t, log.F, 'Color', red, 'LineWidth', 1.0);
ylabel('force F [N]'); xlabel('time [s]');


% ---------------- animation ----------------
if ~isempty(t_catch)
fig = figure('Name', 'Swing-up animation', 'Position', [950 300 640 380]);
axa = axes(fig); hold(axa, 'on'); axis(axa, 'equal');
xlim(axa, [-1.4 1.4]); ylim(axa, [-0.95 0.95]); set(axa, 'YTick', []);
xlabel(axa, 'x [m]');
plot(axa, [-1.4 1.4], [0 0], 'Color', [0.85 0.85 0.85], 'LineWidth', 2);
cart = patch(axa, [-0.1 0.1 0.1 -0.1], [-0.05 -0.05 0.05 0.05], [0.32 0.32 0.3], ...
             'EdgeColor', 'none');
link = plot(axa, NaN, NaN, '-o', 'Color', blue, 'LineWidth', 3, ...
            'MarkerSize', 4, 'MarkerFaceColor', blue);
txt  = text(axa, -1.35, 0.85, '');
modeName = {'PFL (energy reference)', 'coast', 'LQR'};
fps = 30;  step = round(1/(fps*1e-3));
gifFile = 'swingup.gif';  first = true;

for k = 1:step:numel(t)
    if ~isvalid(fig), break; end
    x = X(1,k);  t1 = X(2,k);  t2 = X(3,k);
    p1 = [x + p.l1*sin(t1), p.l1*cos(t1)];
    p2 = p1 + [p.l2*sin(t2), p.l2*cos(t2)];
    set(cart, 'XData', x + [-0.1 0.1 0.1 -0.1], 'YData', [-0.05 -0.05 0.05 0.05]);
    set(link, 'XData', [x p1(1) p2(1)], 'YData', [0 p1(2) p2(2)]);
    set(txt, 'String', sprintf('t = %5.2f s   mode: %s', t(k), modeName{log.mode(k)+1}));
    drawnow;
    if save_gif
        [im, cm] = rgb2ind(frame2im(getframe(fig)), 256);
        if first
            imwrite(im, cm, gifFile, 'gif', 'LoopCount', Inf, 'DelayTime', 1/fps);
            first = false;
        else
            imwrite(im, cm, gifFile, 'gif', 'WriteMode', 'append', 'DelayTime', 1/fps);
        end
    else
        pause(1/fps);
    end
end
end
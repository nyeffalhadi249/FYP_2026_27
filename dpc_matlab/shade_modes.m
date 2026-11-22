function shade_modes(ax, t, mode, coastC, lqrC)
%SHADE_MODES Shade coast (mode 1) and LQR (mode 2) intervals behind the data.
%   ax must be an axes object (not a numeric handle).
yl = ylim(ax);
cols = {coastC, lqrC};
for val = 1:2
    on = diff([0, mode == val, 0]);
    s = find(on == 1);  e = min(find(on == -1), numel(t));
    for k = 1:numel(s)
        patch(ax, [t(s(k)) t(e(k)) t(e(k)) t(s(k))], yl([1 1 2 2]), cols{val}, ...
              'EdgeColor', 'none', 'Tag', 'modeShade');
    end
end
% send only the mode shading to the back (data and other patches stay on top)
kids = get(ax, 'Children');
tags = get(kids, 'Tag');
if ~iscell(tags), tags = {tags}; end
isShade = strcmp(tags, 'modeShade');
set(ax, 'Children', [kids(~isShade); kids(isShade)]);
ylim(ax, yl);
end
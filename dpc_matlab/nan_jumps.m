function a = nan_jumps(a)
%NAN_JUMPS Put NaN where a wrapped angle jumps by more than pi, so plotted
% lines don't draw straight across the axes.
jump = [false, abs(diff(a)) > pi];
a(jump) = NaN;
end

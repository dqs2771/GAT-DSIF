function [clicked_points, angle_rad] = DrawXAxis(XYZ)

    x=XYZ(:,1);
    y=XYZ(:,2);
    z=XYZ(:,3);
    Z_norm = (z - min(z)) / (max(z) - min(z));
    c=Z_norm;

    % Initialize confirmation
    confirmed = false;

    while ~confirmed
        % Display scatter plot
        figure;
        scatter(x, y,10, c, 'filled');
        title('Click Two Points');
        colorbar
        xlabel('X');
        ylabel('Y');
        axis equal;

        % Let user click 2 points
        [x_click, y_click] = ginput(2);

        % Store the points
        clicked_points = [x_click, y_click];

        % Plot clicked points
        hold on;
        plot(x_click, y_click, 'ro', 'MarkerSize', 10, 'LineWidth', 2);
        line(x_click, y_click, 'Color', 'r', 'LineStyle', '--');
        hold off;

        % Ask user for confirmation
        answer = questdlg('Are these the correct points?', ...
                          'Confirm Selection', ...
                          'Yes', 'No', 'Yes');

        % Close figure if not confirmed
        if strcmp(answer, 'Yes')
            confirmed = true;
            close(gcf);
        else
            close(gcf);  % close figure and try again
        end
    end

    % Compute vector between points
    dx = x_click(2) - x_click(1);
    dy = y_click(2) - y_click(1);

    % Compute angle from x-axis (in radians, [0, 2*pi])
    angle_rad = atan2(dy, dx);
    angle_rad = mod(angle_rad + pi, 2*pi) - pi;
    if angle_rad<0
       angle_rad = angle_rad + 2*pi;
    end

            angle_rad=-angle_rad;
            angle_rad= mod(angle_rad + pi, 2*pi) - pi;  

    % Display result
    fprintf('Rotation Angle (radians to x-axis): %.4f\n', angle_rad);

end

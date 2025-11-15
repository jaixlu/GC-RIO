% Load the saved data
load('mult_holes.mat');

% Determine the number of conditions
num_conditions = size(u_field, 1);

% Assuming the mesh is the same for all conditions (as geometry is fixed)
% MeshNodes is 2 x N, but we have xx and yy as N x 1
% Reconstruct nodes if needed
nodes = [xx(:), yy(:)];  % N x 2

% MeshElements is 3 x Ne, so transpose to Ne x 3 for plotting
elements = MeshElements';  % Ne x 3

% Loop over each condition
for i = 1:num_conditions
    % Get the solution for this condition
    u = u_field(i, :)';  % N x 1
    
    % Create a new figure for each condition
    figure;
    
    % Subplot 1: Plot the mesh to show the boundary region shape
    subplot(1, 2, 1);
    triplot(elements, xx, yy, 'k');
    title(['Mesh for Condition ', num2str(i)]);
    xlabel('x');
    ylabel('y');
    axis equal;
    grid on;
    
    % Subplot 2: Plot the solution field as a colormap (heatmap)
    subplot(1, 2, 2);
    p = patch('Faces', elements, 'Vertices', nodes, ...
              'FaceVertexCData', u, ...
              'FaceColor', 'interp', ...
              'EdgeColor', 'none');
    caxis([0 2]); 
    colorbar;
    title(['Solution Field for Condition ', num2str(i)]);
    xlabel('x');
    ylabel('y');
    axis equal;
    grid on;
end

disp('Visualization complete!');
% 加载模拟结果数据
% 从'mult_holes.mat'文件中加载必要的变量，包括网格坐标(xx, yy)、场值(u_field)、MeshNodes、MeshElements等
load('mult_holes.mat');

% 定义三角形子区域的顶点
% 用户需要根据几何形状调整这些值，确保三角形在域内，避免与缺口或孔洞重叠
% 示例：底边从(0.3,0.2)到(0.7,0.2)，顶点(0.5,0.8)
tri_vertices = [0.3, 0.2;  % 顶点1
                0.7, 0.2;  % 顶点2
                0.5, 0.8]; % 顶点3
tri_x = [tri_vertices(:,1); tri_vertices(1,1)];  % 闭合x坐标，用于inpolygon
tri_y = [tri_vertices(:,2); tri_vertices(1,2)];  % 闭合y坐标

% 找到三角形区域内或边界上的网格节点索引
% 使用inpolygon判断xx和yy是否在三角形内（包括边界）
[ind, on_boundary] = inpolygon(xx, yy, tri_x, tri_y);  % ind: 内部或边界点逻辑数组

% 提取子区域内的坐标和场值
% sub_xx和sub_yy是子区域点的x和y坐标向量
% sub_u_field是num（模拟案例数）行 × 子点数的矩阵，每行对应一个案例的场值
sub_xx = xx(ind);
sub_yy = yy(ind);
sub_u_field = u_field(:, ind);  % num x 子区域点数

% 显示子区域中网格点数量，用于验证
disp(['三角形子区域中的网格点数量: ', num2str(length(sub_xx))]);

% 反推三角形边界的边界条件（Dirichlet值u，即有效bcvalues的数据基础）
% 我们通过插值从已求解的u场中获取边界上的u值，作为子区域的“施加”边界条件
% 为每条边均匀采样点数（可调整分辨率，与原N=101一致）
num_bc_points = 101;  % 每条边上的采样点数

% 定义三条边的采样坐标（参数化t=linspace(0,1,num_bc_points)）
t = linspace(0, 1, num_bc_points)';

% 边1: 从顶点1到顶点2
x_edge1 = tri_vertices(1,1) + t * (tri_vertices(2,1) - tri_vertices(1,1));
y_edge1 = tri_vertices(1,2) + t * (tri_vertices(2,2) - tri_vertices(1,2));

% 边2: 从顶点2到顶点3
x_edge2 = tri_vertices(2,1) + t * (tri_vertices(3,1) - tri_vertices(2,1));
y_edge2 = tri_vertices(2,2) + t * (tri_vertices(3,2) - tri_vertices(2,2));

% 边3: 从顶点3到顶点1
x_edge3 = tri_vertices(3,1) + t * (tri_vertices(1,1) - tri_vertices(3,1));
y_edge3 = tri_vertices(3,2) + t * (tri_vertices(1,2) - tri_vertices(3,2));

% 初始化边界u值矩阵（这些就是反推的bcvalues数据）
% 每个矩阵是num行 × num_bc_points列，对应每个模拟案例的边界值
bc_edge1 = zeros(size(u_field, 1), num_bc_points);
bc_edge2 = zeros(size(u_field, 1), num_bc_points);
bc_edge3 = zeros(size(u_field, 1), num_bc_points);

% 对于每个模拟案例（i=1到num），创建插值函数并反推边界点u值
for i = 1:size(u_field, 1)
    % 创建散点插值对象（从整个u_field反推）
    % 使用整个网格的xx, yy和当前案例的u_field(i, :)作为输入
    % 方法：'linear'线性插值，'nearest'用于外推（但我们确保点在内）
    F = scatteredInterpolant(xx, yy, u_field(i, :)', 'linear', 'nearest');
    
    % 插值计算每个边的u值（这些u值就是有效边界条件，可用于bcvalues-like函数）
    bc_edge1(i, :) = F(x_edge1, y_edge1)';
    bc_edge2(i, :) = F(x_edge2, y_edge2)';
    bc_edge3(i, :) = F(x_edge3, y_edge3)';
end

% 保存提取的数据到新文件
% 包括：子区域内部坐标(sub_xx, sub_yy)、场值(sub_u_field)
% 以及每个边的坐标(x_*, y_*)和边界条件值(bc_*)，这些bc_*可用于定义子bcvalues函数
% 额外保存三角形顶点(tri_vertices)
save('sub_region_triangle.mat', ...
    'sub_xx', 'sub_yy', 'sub_u_field', ...
    'x_edge1', 'y_edge1', 'bc_edge1', ...
    'x_edge2', 'y_edge2', 'bc_edge2', ...
    'x_edge3', 'y_edge3', 'bc_edge3', ...
    'tri_vertices');

% 显示完成消息
disp('提取完成。数据已保存到 sub_region_triangle.mat');

% 准备网格数据（整体域，用于可视化）
% 假设MeshNodes是2 x N，转为N x 2
nodes = MeshNodes';  % N x 2，如果MeshNodes是2 x N
% 如果nodes不存在，用[xx(:), yy(:)]
if ~exist('nodes', 'var')
    nodes = [xx(:), yy(:)];
end

% MeshElements假设是3 x Ne，转为Ne x 3
elements = MeshElements';  % Ne x 3，如果原是3 x Ne

% 为子区域提取子网格（用于patch可视化）
% 找到子区域节点索引
true_ind = find(ind);  % 整体节点索引中属于子区域的

% 找到所有三个顶点都在子区域中的元素
is_in_sub = ismember(elements, true_ind);
sub_elem_mask = all(is_in_sub, 2);

% 提取子元素
sub_elements = elements(sub_elem_mask, :);

% 重映射子元素索引到1:length(sub_xx)
[~, sub_elements(:,1)] = ismember(sub_elements(:,1), true_ind);
[~, sub_elements(:,2)] = ismember(sub_elements(:,2), true_ind);
[~, sub_elements(:,3)] = ismember(sub_elements(:,3), true_ind);

% 子节点
sub_nodes = nodes(true_ind, :);

% 可选：可视化验证子区域（例如第一个案例的场值）
% 使用patch绘制三角网格上的热力图，保持原有形状
figure(1);
sub_u = sub_u_field(1, :)';  % 子区域第一个案例的u值
patch('Faces', sub_elements, 'Vertices', sub_nodes, ...
      'FaceVertexCData', sub_u, ...
      'FaceColor', 'interp', ...
      'EdgeColor', 'none');
caxis([0 2]);  % 设置颜色范围，与参考代码一致（根据u范围调整）
colorbar;  % 添加颜色条
title('三角形子区域热力图（第一个模拟案例）');
xlabel('x');
ylabel('y');
axis equal;  % 保持比例
grid on;

% 新增：可视化整体区域并标注子区域位置（例如第一个案例）
% 使用patch绘制三角网格上的热力图，保持原有形状
figure(2);
full_u = u_field(1, :)';  % 整体第一个案例的u值
patch('Faces', elements, 'Vertices', nodes, ...
      'FaceVertexCData', full_u, ...
      'FaceColor', 'interp', ...
      'EdgeColor', 'none');
caxis([0 2]);  % 设置颜色范围，与参考代码一致
colorbar;  % 添加颜色条
title('整体区域热力图（第一个模拟案例），标注三角形子区域');
xlabel('x');
ylabel('y');
axis equal;  % 保持比例
grid on;
hold on;
% 绘制三角形边界线标注子区域位置（红色虚线）
plot(tri_x, tri_y, 'r--', 'LineWidth', 2);
% 添加文本标注（可选，在三角形中心添加标签，中心用均值近似）
centroid_x = mean(tri_vertices(:,1));
centroid_y = mean(tri_vertices(:,2));
text(centroid_x, centroid_y, '子区域', ...
     'Color', 'r', 'FontSize', 12, 'HorizontalAlignment', 'center');
hold off;

% 可选：保存图像为文件（例如PNG格式）
print(figure(1), 'subregion_triangle_heatmap.png', '-dpng', '-r300');  % 保存子区域热力图
print(figure(2), 'overall_with_subregion_triangle_heatmap.png', '-dpng', '-r300');  % 保存整体热力图
disp('子区域热力图已保存为 subregion_triangle_heatmap.png');
disp('整体区域热力图已保存为 overall_with_subregion_triangle_heatmap.png');

% 新增：定义子区域边界条件的bcvalues-like函数示例
% 这些函数可以保存在单独的.m文件中，或内嵌使用
% 使用时：在新PDE模型中，applyBoundaryCondition(model, 'dirichlet', 'Edge', ..., 'u', @sub_bcvalues_edge1, ...);
% 注意：需要加载'sub_region_triangle.mat'，并传入case_i（模拟案例索引，1~num）
% 由于边斜，插值用参数化t (0~1)，但PDE location无t，故近似用location.x或.y；或自定义边函数
% 这里示例用interp1基于边长度参数s（但简化用x或y，如果边不垂直/水平，可能需投影）

% 示例函数：边1 bcvalues（假设依赖x，如果斜边调整）
function bcmatrix = sub_bcvalues_edge1(location, ~, case_i)
    load('sub_region_triangle.mat');  % 加载bc_edge1等
    xf = x_edge1;  % x采样点（如果边水平用x，否则需调整为参数距离）
    bc = bc_edge1(case_i, :);
    bcmatrix = interp1(xf, bc, location.x);  % 1D插值，忽略y（类似原）
end

% 示例函数：边2 bcvalues（类似）
function bcmatrix = sub_bcvalues_edge2(location, ~, case_i)
    load('sub_region_triangle.mat');
    xf = x_edge2;  % 调整为合适坐标（如果垂直用y）
    bc = bc_edge2(case_i, :);
    bcmatrix = interp1(xf, bc, location.x);  % 改成location.y如果垂直
end

% 示例函数：边3 bcvalues（类似）
function bcmatrix = sub_bcvalues_edge3(location, ~, case_i)
    load('sub_region_triangle.mat');
    xf = x_edge3;
    bc = bc_edge3(case_i, :);
    bcmatrix = interp1(xf, bc, location.x);
end

disp('三角形子区域bcvalues函数已定义示例，可用于新PDE模型。');
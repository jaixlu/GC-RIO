% 加载模拟结果数据
% 从'mult_holes.mat'文件中加载必要的变量，包括网格坐标(xx, yy)、场值(u_field)、MeshNodes、MeshElements等
load('mult_holes.mat');

% --- 顶级期刊图表美化设置 ---
FONT_SIZE = 17;
LINE_WIDTH = 1.5;
% 颜色方案：
% 1. 主图（场值u）：深蓝顺序配色（类似您图例c/d上面的颜色）
COLORMAP_FIELD = 'jet'; % 'parula' 是 MATLAB 默认且性能良好的顺序配色
% 2. 误差图（Error）：红蓝发散配色（类似您图例d的颜色）
COLORMAP_ERROR = 'redblue'; % 或使用自定义的红蓝发散图
% -----------------------------

% 定义矩形子区域的边界
% 用户需要根据几何形状调整这些值，确保矩形在域内，避免与缺口或孔洞重叠
% 示例：xmin=0.3到xmax=0.7，ymin=0.2到ymax=0.8
xmin = 0.2;  % 矩形左边界
xmax = 0.5;  % 矩形右边界
ymin = 0.2;  % 矩形下边界
ymax = 0.6;  % 矩形上边界

% 找到矩形区域内或边界上的网格节点索引
% 使用逻辑判断筛选xx和yy坐标在矩形范围内的点
ind = (xx >= xmin) & (xx <= xmax) & (yy >= ymin) & (yy <= ymax);

% 提取子区域内的坐标和场值
% sub_xx和sub_yy是子区域点的x和y坐标向量
% sub_u_field是num（模拟案例数）行 × 子点数的矩阵，每行对应一个案例的场值
sub_xx = xx(ind);
sub_yy = yy(ind);
sub_u_field = u_field(:, ind);  % num x 子区域点数

% 显示子区域中网格点数量，用于验证
disp(['矩形子区域中的网格点数量: ', num2str(length(sub_xx))]);

% 反推矩形边界的边界条件（Dirichlet值u，即有效bcvalues的数据基础）
% 我们通过插值从已求解的u场中获取边界上的u值，作为子区域的“施加”边界条件
% 为每条边均匀采样点数（可调整分辨率，与原N=101类似）
num_bc_points = 101;  % 每条边上的采样点数，与原bcvalues的N一致

% 定义底部边（bottom）的坐标，x均匀分布，y固定（水平边，依赖x）
x_bottom = linspace(xmin, xmax, num_bc_points)';
y_bottom = ymin * ones(num_bc_points, 1);

% 定义顶部边（top）的坐标，x均匀分布，y固定（水平边，依赖x）
x_top = linspace(xmin, xmax, num_bc_points)';
y_top = ymax * ones(num_bc_points, 1);

% 定义左侧边（left）的坐标，x固定，y均匀分布（垂直边，依赖y）
x_left = xmin * ones(num_bc_points, 1);
y_left = linspace(ymin, ymax, num_bc_points)';

% 定义右侧边（right）的坐标，x固定，y均匀分布（垂直边，依赖y）
x_right = xmax * ones(num_bc_points, 1);
y_right = linspace(ymin, ymax, num_bc_points)';

% 初始化边界u值矩阵（这些就是反推的bcvalues数据）
% 每个矩阵是num行 × num_bc_points列，对应每个模拟案例的边界值
bc_bottom = zeros(size(u_field, 1), num_bc_points);
bc_top = zeros(size(u_field, 1), num_bc_points);
bc_left = zeros(size(u_field, 1), num_bc_points);
bc_right = zeros(size(u_field, 1), num_bc_points);

% 对于每个模拟案例（i=1到num），创建插值函数并反推边界点u值
for i = 1:size(u_field, 1)
    % 创建散点插值对象（从整个u_field反推）
    % 使用整个网格的xx, yy和当前案例的u_field(i, :)作为输入
    % 方法：'linear'线性插值，'nearest'用于外推（但我们确保点在内）
    F = scatteredInterpolant(xx, yy, u_field(i, :)', 'linear', 'nearest');
    
    % 插值计算每个边的u值（这些u值就是有效边界条件，可用于bcvalues-like函数）
    bc_bottom(i, :) = F(x_bottom, y_bottom)';
    bc_top(i, :) = F(x_top, y_top)';
    bc_left(i, :) = F(x_left, y_left)';
    bc_right(i, :) = F(x_right, y_right)';
end

% 保存提取的数据到新文件
% 包括：子区域内部坐标(sub_xx, sub_yy)、场值(sub_u_field)
% 以及每个边的坐标(x_*, y_*)和边界条件值(bc_*)，这些bc_*可用于定义子bcvalues函数
save('sub_region_rangle.mat', ...
    'sub_xx', 'sub_yy', 'sub_u_field', ...
    'x_bottom', 'y_bottom', 'bc_bottom', ...
    'x_top', 'y_top', 'bc_top', ...
    'x_left', 'y_left', 'bc_left', ...
    'x_right', 'y_right', 'bc_right');

% 显示完成消息
disp('提取完成。数据已保存到 sub_region.mat');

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
figure(1);
sub_u = sub_u_field(1, :)';  % 子区域第一个案例的u值
patch('Faces', sub_elements, 'Vertices', sub_nodes, ...
      'FaceVertexCData', sub_u, ...
      'FaceColor', 'interp', ...
      'EdgeColor', 'none');
caxis([0 1.3]);  % 设置颜色范围，与参考代码一致

% --- 英文和美化修改：去除所有无关元素 ---
colormap(COLORMAP_FIELD); % 使用深蓝顺序配色（如parula）

% 移除颜色条（如果不需要）
% colorbar;  <-- 如果需要显示颜色条来解释数值，请取消注释。如果不需要，保持注释。

% 移除所有图形元素
title('');             % 清除标题
xlabel('');            % 清除X轴标签
ylabel('');            % 清除Y轴标签
set(gca, 'XTick', []); % 清除X轴刻度
set(gca, 'YTick', []); % 清除Y轴刻度

set(gca, 'FontSize', FONT_SIZE); 
axis equal;  % 保持比例
grid off;    % 清除网格
box off;     % 清除边框

axis off;    % **最关键的一步：关闭坐标轴、刻度、背景、标签**
% -------------------------


% ... 保持 figure(2) 不变，或者根据您上一个要求也进行相应的去除操作 ...
% （如果您上一个要求是针对图2的，请确保图2也进行了修改）

% 提示：如果 figure(1) 和 figure(2) 都需要去除坐标轴，请确保两个 figure 的代码块中都包含 'axis off;' 等命令。

% 新增：可视化整体区域并标注子区域位置（例如第一个案例）
figure(2);
full_u = u_field(1, :)';  % 整体第一个案例的u值
patch('Faces', elements, 'Vertices', nodes, ...
      'FaceVertexCData', full_u, ...
      'FaceColor', 'interp', ...
      'EdgeColor', 'none');
caxis([0 1.3]);  % 设置颜色范围
colormap(COLORMAP_FIELD); % 确保颜色一致
% colorbar;  % 添加颜色条

% --- 英文和美化修改 ---
% 英文标题和标签
title('Darcy case 1', 'FontSize', FONT_SIZE);
xlabel('x', 'FontSize', FONT_SIZE);
ylabel('y', 'FontSize', FONT_SIZE);
set(gca, 'FontSize', FONT_SIZE);
axis equal; 
grid off;
box on;

hold on;
% 使用rectangle命令绘制矩形框标注子区域位置
rectangle('Position', [xmin, ymin, xmax - xmin, ymax - ymin], ...
          'EdgeColor', 'r', 'LineWidth', 2, 'LineStyle', '--');

% 添加文本标注（可选，在矩形中心添加英文标签）
% text((xmin + xmax)/2, (ymin + ymax)/2, 'Sub-region', ...
%      'Color', 'r', 'FontSize', FONT_SIZE, 'HorizontalAlignment', 'center', ...
%      'FontWeight', 'bold'); % 强调子区域标签
hold off;
% -------------------------

% ...（原代码末尾的print部分）
% 可选：保存图像为文件（例如PNG格式）
print(figure(1), 'Subregion_Field_Map.png', '-dpng', '-r300'); 
print(figure(2), 'Overall_Domain_with_Subregion.png', '-dpng', '-r300'); 

disp('Sub-region field map saved as Subregion_Field_Map.png');
disp('Overall domain map with sub-region saved as Overall_Domain_with_Subregion.png');
% ...

% 新增：定义子区域边界条件的bcvalues-like函数示例
% 这些函数可以保存在单独的.m文件中，或内嵌使用
% 使用时：在新PDE模型中，applyBoundaryCondition(model, 'dirichlet', 'Edge', ..., 'u', @sub_bcvalues_bottom, ...);
% 注意：需要加载'sub_region.mat'，并传入case_i（模拟案例索引，1~num）
% 对于水平边（bottom/top）：依赖location.x，像原bcvalues
% 对于垂直边（left/right）：依赖location.y，稍改interp1

% 示例函数：底部边bcvalues
function bcmatrix = sub_bcvalues_bottom(location, ~, case_i)
    load('sub_region.mat');  % 加载bc_bottom等
    xf = x_bottom;  % x采样点
    bc = bc_bottom(case_i, :);  % 当前案例的边界值
    bcmatrix = interp1(xf, bc, location.x);  % 1D插值，忽略y
end

% 示例函数：顶部边bcvalues（类似底部）
function bcmatrix = sub_bcvalues_top(location, ~, case_i)
    load('sub_region.mat');
    xf = x_top;
    bc = bc_top(case_i, :);
    bcmatrix = interp1(xf, bc, location.x);
end

% 示例函数：左侧边bcvalues（依赖y）
function bcmatrix = sub_bcvalues_left(location, ~, case_i)
    load('sub_region.mat');
    yf = y_left;  % y采样点
    bc = bc_left(case_i, :);
    bcmatrix = interp1(yf, bc, location.y);  % 用location.y插值
end

% 示例函数：右侧边bcvalues（依赖y）
function bcmatrix = sub_bcvalues_right(location, ~, case_i)
    load('sub_region.mat');
    yf = y_right;
    bc = bc_right(case_i, :);
    bcmatrix = interp1(yf, bc, location.y);
end

disp('子区域bcvalues函数已定义示例，可用于新PDE模型。');
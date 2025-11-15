import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np

# --- 1. 顶级期刊图表美化设置 ---
# 使用Times New Roman或Arial，并设置公式字体
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rc('font', family='Arial', size=12) # 统一字体大小
FONT_SIZE = 12
LINE_WIDTH = 1.5
# 颜色方案：使用 'viridis' 或 'Blues' 顺序配色，模仿您提供的图例c/d
COLORMAP_FIELD = 'viridis'
# -----------------------------

# --- 2. 加载数据 ---
# 请替换为您的 .mat 文件路径
PATH = r'D:\第五篇论文代码环境\论文实验\case 1 2D Darcy\Data\data_generate\sub_region_rangle.mat'
try:
    data_mesh = sio.loadmat(PATH)
except FileNotFoundError:
    print(f"Error: File not found at {PATH}. Please check the path.")
    exit()

# 提取关键数据
# MATLAB中的 MeshNodes 是 (2, N) 或 (N, 2)，MeshElements是 (3, Ne) 或 (Ne, 3)
# 我们假设 MeshNodes 是 (2, N) 且 MeshElements 是 (3, Ne)
try:
    mesh_nodes = data_mesh['MeshNodes'].T # 形状转换为 (N, 2)
    mesh_elements = data_mesh['MeshElements'].T - 1 # 形状转换为 (Ne, 3)，并减1（MATLAB转Python的0索引）
    u_field_full = data_mesh['u_field'][0, :] # 提取第一个案例的场值 (1D array)
except KeyError as e:
    print(f"Error: Missing key in .mat file: {e}. Check your variable names.")
    exit()

# 节点坐标
xx_full = mesh_nodes[:, 0]
yy_full = mesh_nodes[:, 1]

# 定义子区域边界（与您的 MATLAB 代码一致）
xmin = 0.2
xmax = 0.5
ymin = 0.2
ymax = 0.6

# --- 3. 提取子区域节点和元素 ---

# 找到矩形区域内的节点索引 (True/False 掩码)
ind_mask = (xx_full >= xmin) & (xx_full <= xmax) & \
           (yy_full >= ymin) & (yy_full <= ymax)

# 实际在子区域内的节点索引 (基于0索引)
true_ind = np.where(ind_mask)[0]
print(f'矩形子区域中的网格点数量: {len(true_ind)}')

# 提取子节点坐标
sub_nodes = mesh_nodes[ind_mask, :]
sub_xx = sub_nodes[:, 0]
sub_yy = sub_nodes[:, 1]
sub_u = u_field_full[ind_mask]

# 提取子元素：找到所有三个顶点都在子区域中的元素
# isin 函数检查 mesh_elements 的每一行元素是否都存在于 true_ind 中
is_in_sub = np.isin(mesh_elements, true_ind)
sub_elem_mask = np.all(is_in_sub, axis=1) # 只有所有顶点都在子区域内，才保留该元素
sub_elements_original_idx = mesh_elements[sub_elem_mask, :]

# --- 4. 重映射子元素索引 ---
# 这一步将子元素的节点索引（原网格中的全局索引）映射为子节点列表中的局部索引（0到len(sub_nodes)-1）
# 否则 Triangulation 会出错
mapping_dict = {orig_idx: local_idx for local_idx, orig_idx in enumerate(true_ind)}

# 使用向量化方法或循环进行重映射
# 将原始索引替换为新的局部索引
sub_elements = np.zeros_like(sub_elements_original_idx)
for i in range(sub_elements_original_idx.shape[1]):
    # 使用 NumPy 的 searchsorted 或 dict 映射进行替换
    sub_elements[:, i] = [mapping_dict[idx] for idx in sub_elements_original_idx[:, i]]

# --- 5. 可视化：组合图（整体域+子区域）---

fig = plt.figure(figsize=(12, 6))
gs = fig.add_gridspec(1, 2, wspace=0.3) # 1行2列布局，增加间距

# --- Plot (a): Full Domain with Sub-region Annotation ---
ax1 = fig.add_subplot(gs[0, 0])

# 绘制整个网格的热力图
triang_full = mtri.Triangulation(xx_full, yy_full, mesh_elements)
cntr1 = ax1.tricontourf(triang_full, u_field_full, levels=np.linspace(0, 2, 11), cmap=COLORMAP_FIELD)
ax1.triplot(triang_full, color='k', linewidth=0.1, alpha=0.1) # 可选：添加细微网格线

# 绘制矩形框标注子区域位置
ax1.plot([xmin, xmax, xmax, xmin, xmin],
         [ymin, ymin, ymax, ymax, ymin],
         'r--', linewidth=LINE_WIDTH)

# 添加英文标签
ax1.text((xmin + xmax)/2, (ymin + ymax)/2, 'Sub-region',
         color='r', fontsize=FONT_SIZE, ha='center', va='center', fontweight='bold')

# 设置颜色条
cb1 = fig.colorbar(cntr1, ax=ax1, orientation='horizontal', fraction=0.046, pad=0.1)
cb1.set_label('$u(x)$ Field Value', fontsize=FONT_SIZE)

# 英文标题和轴标签
ax1.set_title('(a) Full Domain Solution', fontsize=FONT_SIZE + 2, loc='left')
ax1.set_xlabel('$x$', fontsize=FONT_SIZE)
ax1.set_ylabel('$y$', fontsize=FONT_SIZE)
ax1.set_aspect('equal', adjustable='box')
ax1.set_xlim([0, 1])
ax1.set_ylim([0, 1])
ax1.tick_params(labelsize=FONT_SIZE)
ax1.box(True)


# --- Plot (b): Sub-region Field Map ---
ax2 = fig.add_subplot(gs[0, 1])

# 绘制子网格的热力图
triang_sub = mtri.Triangulation(sub_xx, sub_yy, sub_elements)
cntr2 = ax2.tricontourf(triang_sub, sub_u, levels=np.linspace(0, 2, 11), cmap=COLORMAP_FIELD)
# ax2.triplot(triang_sub, color='k', linewidth=0.1, alpha=0.1) # 可选：子网格线

# 设置颜色条（与 ax1 共享颜色映射和范围）
cb2 = fig.colorbar(cntr2, ax=ax2, orientation='horizontal', fraction=0.046, pad=0.1)
cb2.set_label('$u(x)$ Field Value', fontsize=FONT_SIZE)

# 英文标题和轴标签
ax2.set_title('(b) Extracted Sub-region Solution', fontsize=FONT_SIZE + 2, loc='left')
ax2.set_xlabel('$x$', fontsize=FONT_SIZE)
ax2.set_ylabel('$y$', fontsize=FONT_SIZE) # Y轴标签可省略或保留
ax2.set_aspect('equal', adjustable='box')
ax2.set_xlim([xmin, xmax])
ax2.set_ylim([ymin, ymax])
ax2.tick_params(labelsize=FONT_SIZE)
ax2.box(True)

plt.tight_layout()
plt.savefig('Full_Domain_and_Subregion_Comparison.png', dpi=300)
plt.show()
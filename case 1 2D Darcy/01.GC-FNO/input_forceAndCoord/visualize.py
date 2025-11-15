# visualize.py
# 这个脚本封装了多种可视化函数，用于预测脚本中的结果观察。
# 这些函数基于神经算子论文（如Fourier Neural Operator论文中的可视化风格）和Python作图最佳实践。
# 使用matplotlib和seaborn制作精美、出版级别的图表。
# 函数包括：应力热图（2D/3D）、误差分析、趋势图、排序相关性可视化、分布图、相关性矩阵等。
# 所有函数都支持自定义颜色方案、dpi等，以确保高品质输出。

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import os
from scipy.stats import spearmanr
from scipy.interpolate import griddata  # 新导入
import torch

# 设置全局样式：使用seaborn的精美主题，确保出版级别质量
sns.set(style="whitegrid", palette="viridis", font_scale=1.2)
plt.rcParams['font.family'] = 'serif'  # 使用serif字体以匹配科研论文风格
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['figure.figsize'] = (10, 8)  # 默认大小，可覆盖


def ensure_dir(path):
    """确保输出目录存在"""
    os.makedirs(path, exist_ok=True)


# 1. 应力热图可视化（2D散点热图，类似于FNO论文中的场可视化）
def visualize_stress_heatmap(nodes, stress, title='Stress Heatmap', save_path=None, cmap='viridis', s=20, dpi=300):
    """
    绘制节点上的应力热图（2D投影）。
    :param nodes: 节点坐标 (N, 3) 或 (N, 2)
    :param stress: 应力值 (N,)
    :param title: 图标题
    :param save_path: 保存路径
    :param cmap: 颜色映射
    :param s: 散点大小
    :param dpi: 输出分辨率
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(nodes[:, 0], nodes[:, 1], c=stress, cmap=cmap, s=s, edgecolor='none')
    ax.set_title(title)
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_aspect('equal')
    plt.colorbar(sc, ax=ax, label='Stress Value')
    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 热图保存至: {save_path}")
    plt.close()


# 2. 3D点云应力可视化（扩展到3D，类似于DeepONet论文中的几何可视化）
def visualize_3d_stress_cloud(nodes, stress, title='3D Stress Point Cloud', save_path=None, cmap='viridis', s=20,
                              dpi=300):
    """
    绘制3D点云上的应力分布。
    :param nodes: 节点坐标 (N, 3)
    :param stress: 应力值 (N,)
    """
    if nodes.shape[1] != 3:
        print("⚠ 节点坐标不是3D，跳过3D可视化")
        return

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(nodes[:, 0], nodes[:, 1], nodes[:, 2], c=stress, cmap=cmap, s=s)
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.colorbar(sc, ax=ax, label='Stress Value', shrink=0.5)
    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 3D点云保存至: {save_path}")
    plt.close()


# 3. 预测 vs 真实散点图（带R²和回归线，类似于神经算子论文中的误差比较）
def visualize_pred_vs_gt(pred, gt, title='Predicted vs Ground Truth', save_path=None, dpi=300):
    """
    绘制预测应力 vs 真实应力的散点图。
    :param pred: 预测值 (N,)
    :param gt: 真实值 (N,)
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(gt, pred, alpha=0.5, s=15, color='blue')
    min_val, max_val = min(np.min(gt), np.min(pred)), max(np.max(gt), np.max(pred))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal')
    ax.set_xlabel('Ground Truth Stress')
    ax.set_ylabel('Predicted Stress')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 计算并显示R²
    ss_res = np.sum((pred - gt) ** 2)
    ss_tot = np.sum((gt - np.mean(gt)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))
    ax.text(0.05, 0.95, f'R² = {r2:.4f}', transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.8))

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 散点图保存至: {save_path}")
    plt.close()


# 4. 误差分布直方图（使用seaborn美化，添加核密度估计）
def visualize_error_distribution(error, title='Error Distribution', save_path=None, bins=50, dpi=300):
    """
    绘制误差分布直方图 + KDE。
    :param error: 误差数组 (N,)
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.histplot(error, bins=bins, kde=True, color='orange', ax=ax)
    ax.set_xlabel('Prediction Error')
    ax.set_ylabel('Frequency')
    ax.set_title(title)

    # 添加统计信息
    mean_err, std_err = np.mean(error), np.std(error)
    stats_text = f'Mean: {mean_err:.4f}\nStd: {std_err:.4f}'
    ax.annotate(stats_text, xy=(0.75, 0.85), xycoords='axes fraction', bbox=dict(facecolor='white', alpha=0.8))

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 误差分布图保存至: {save_path}")
    plt.close()


# 5. 多工况趋势图（平均应力趋势，类似于时间序列可视化）
def visualize_mean_stress_trend(mean_preds, mean_gts=None, title='Mean Stress Across Load Cases', save_path=None,
                                dpi=300):
    """
    绘制多工况平均应力趋势。
    :param mean_preds: 预测平均应力列表
    :param mean_gts: 真实平均应力列表（可选）
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(len(mean_preds)), mean_preds, 'b-', label='Predicted Mean Stress', lw=2)
    if mean_gts is not None:
        ax.plot(range(len(mean_gts)), mean_gts, 'r--', label='Ground Truth Mean Stress', lw=2)
    ax.set_xlabel('Load Case ID')
    ax.set_ylabel('Mean Stress')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 趋势图保存至: {save_path}")
    plt.close()


# 6. 排序相关性可视化（Spearman相关性热图或散点图）
def visualize_rank_correlation(pred_ranks, prior_ranks, corr, title='Rank Correlation', save_path=None, dpi=300):
    """
    绘制排序相关性散点图（预测排序 vs 先验排序）。
    :param pred_ranks: 预测排序 (N,)
    :param prior_ranks: 先验排序 (N,)
    :param corr: 已计算的Spearman相关系数
    """
    # Convert torch tensors to numpy arrays if necessary
    if isinstance(pred_ranks, torch.Tensor):
        pred_ranks = pred_ranks.flatten().cpu().numpy()
    if isinstance(prior_ranks, torch.Tensor):
        prior_ranks = prior_ranks.flatten().cpu().numpy()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(prior_ranks, pred_ranks, alpha=0.6, s=30, color='green')
    min_val = min(np.min(prior_ranks), np.min(pred_ranks))
    max_val = max(np.max(prior_ranks), np.max(pred_ranks))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Ideal')
    ax.set_xlabel('Prior Ranks')
    ax.set_ylabel('Predicted Ranks')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.text(0.05, 0.95, f'Spearman Corr = {corr:.4f}', transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.8))

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 相关性图保存至: {save_path}")
    plt.close()


# 7. 误差箱线图（多工况误差分布比较）
def visualize_error_boxplot(errors_per_lc, title='Error Boxplot Across Load Cases', save_path=None, dpi=300):
    """
    绘制多工况误差箱线图。
    :param errors_per_lc: 每个工况的误差列表 [array1, array2, ...]
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=errors_per_lc, ax=ax, palette='Set2')
    ax.set_xlabel('Load Case ID')
    ax.set_ylabel('Absolute Error')
    ax.set_title(title)
    ax.set_xticklabels(range(1, len(errors_per_lc) + 1))

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 箱线图保存至: {save_path}")
    plt.close()


# 8. 综合比较热图（预测、真实、误差的并排热图）
def visualize_comparative_heatmaps(nodes, pred, gt, lc_id=0, output_dir=None, dpi=300):
    """
    绘制预测、真实和误差的并排热图。
    :param nodes: 节点坐标
    :param pred: 预测应力
    :param gt: 真实应力
    :param lc_id: 工况ID
    :param output_dir: 输出目录
    """
    error = np.abs(pred - gt)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 预测
    sc1 = axes[0].scatter(nodes[:, 0], nodes[:, 1], c=pred, cmap='viridis', s=20)
    axes[0].set_title(f'Predicted Stress (LC{lc_id})')
    plt.colorbar(sc1, ax=axes[0])

    # 真实
    sc2 = axes[1].scatter(nodes[:, 0], nodes[:, 1], c=gt, cmap='viridis', s=20)
    axes[1].set_title(f'Ground Truth Stress (LC{lc_id})')
    plt.colorbar(sc2, ax=axes[1])

    # 误差
    sc3 = axes[2].scatter(nodes[:, 0], nodes[:, 1], c=error, cmap='hot', s=20)
    axes[2].set_title(f'Absolute Error (LC{lc_id})')
    plt.colorbar(sc3, ax=axes[2])

    for ax in axes:
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_aspect('equal')

    plt.tight_layout()
    if output_dir:
        save_path = os.path.join(output_dir, f'comparative_heatmaps_lc{lc_id}.png')
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 综合热图保存至: {save_path}")
    plt.close()


# 9. 相关性矩阵热图（如果有多个特征，如内力与应力的相关性）
def visualize_correlation_matrix(data_df, title='Correlation Matrix', save_path=None, dpi=300):
    """
    绘制相关性矩阵热图（使用seaborn）。
    :param data_df: pandas DataFrame，包含需要计算相关性的列
    """
    corr_matrix = data_df.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
    ax.set_title(title)

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 相关性矩阵保存至: {save_path}")
    plt.close()


# 10.  violin plot for stress distribution (多工况应力分布小提琴图)
def visualize_stress_violin(stresses_per_lc, is_pred=True, title='Stress Distribution Violin Plot', save_path=None,
                            dpi=300):
    """
    绘制多工况应力分布小提琴图。
    :param stresses_per_lc: 每个工况的应力列表 [array1, array2, ...]
    :param is_pred: 是否是预测值
    """
    label = 'Predicted' if is_pred else 'Ground Truth'
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.violinplot(data=stresses_per_lc, ax=ax, palette='muted', inner='quartile')
    ax.set_xlabel('Load Case ID')
    ax.set_ylabel(f'{label} Stress')
    ax.set_title(title)
    ax.set_xticklabels(range(1, len(stresses_per_lc) + 1))

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 小提琴图保存至: {save_path}")
    plt.close()


def visualize_normalized_contour_heatmap(nodes, stress, title='Normalized Stress Contour', save_path=None,
                                         cmap='viridis',
                                         levels=20, normalize=True, sort_values=False, dpi=300):
    """
    绘制归一化应力的连续contour热图（有限元风格）。
    :param nodes: 节点坐标 (N, 2) 或 (N, 3) - 使用前两列
    :param stress: 应力值 (N,)
    :param title: 图标题
    :param save_path: 保存路径
    :param cmap: 颜色映射
    :param levels: contour水平数（越多越平滑）
    :param normalize: 是否归一化到0-1
    :param sort_values: 是否按从大到小排序应力值（用户提到，但可能改变分布；默认False）
    """
    x = nodes[:, 0]
    y = nodes[:, 1]

    if normalize:
        min_val, max_val = np.min(stress), np.max(stress)
        stress_norm = (stress - min_val) / (max_val - min_val + 1e-8)
    else:
        stress_norm = stress

    if sort_values:
        # 按从大到小排序应力，但保持坐标不变（注意：这会改变值-位置对应，可能不是意图）
        stress_norm = np.sort(stress_norm)[::-1]  # 从大到小

    # 定义规则网格：基于x,y范围，创建细网格（e.g., 100x100）
    grid_res = 200  # 分辨率越高越平滑，但计算量大
    xi = np.linspace(np.min(x), np.max(x), grid_res)
    yi = np.linspace(np.min(y), np.max(y), grid_res)
    grid_x, grid_y = np.meshgrid(xi, yi)

    # 插值：使用'cubic' for 平滑，或'linear' for 简单
    try:
        grid_z = griddata((x, y), stress_norm, (grid_x, grid_y), method='cubic', rescale=True)
    except Exception as e:
        print(f"插值错误（可能点太少或共线）：{e}，切换到linear")
        grid_z = griddata((x, y), stress_norm, (grid_x, grid_y), method='linear', rescale=True)

    # 绘制
    fig, ax = plt.subplots(figsize=(8, 6))
    cf = ax.contourf(grid_x, grid_y, grid_z, levels=levels, cmap=cmap)
    ax.set_title(title)
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_aspect('equal')
    plt.colorbar(cf, ax=ax, label='Normalized Stress (0-1)')
    plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 连续热图保存至: {save_path}")
    plt.close()


def visualize_comparative_normalized_contours(nodes, pred, gt, lc_id=0, output_dir=None, dpi=300, sort_values=False):
    """
    并排绘制预测和真实的归一化contour热图，以及误差contour。
    :param nodes: 节点坐标
    :param pred: 预测应力
    :param gt: 真实应力
    :param lc_id: 工况ID
    :param output_dir: 输出目录
    :param sort_values: 是否排序值
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 预测
    visualize_normalized_contour_heatmap(nodes, pred, title=f'Predicted Normalized Stress (LC{lc_id})',
                                         cmap='viridis', normalize=True, sort_values=sort_values,
                                         dpi=dpi)  # 先单个绘制或调整为subplot

    # 为subplot调整：实际中重复逻辑到axes[0]等，但为简洁，这里假设单独调用或修改。

    # 注意：为了subplot，需要在函数内支持ax参数。以下是简化版本：
    # [在这里手动实现subplot逻辑]

    # 预测
    x, y = nodes[:, 0], nodes[:, 1]
    pred_norm = (pred - np.min(pred)) / (np.max(pred) - np.min(pred) + 1e-8)
    if sort_values:
        pred_norm = np.sort(pred_norm)[::-1]
    grid_x, grid_y = np.meshgrid(np.linspace(min(x), max(x), 200), np.linspace(min(y), max(y), 200))
    grid_pred = griddata((x, y), pred_norm, (grid_x, grid_y), method='cubic')
    cf1 = axes[0].contourf(grid_x, grid_y, grid_pred, levels=20, cmap='viridis')
    axes[0].set_title(f'Predicted Normalized (LC{lc_id})')
    plt.colorbar(cf1, ax=axes[0])

    # 真实
    gt_norm = (gt - np.min(gt)) / (np.max(gt) - np.min(gt) + 1e-8)
    if sort_values:
        gt_norm = np.sort(gt_norm)[::-1]
    grid_gt = griddata((x, y), gt_norm, (grid_x, grid_y), method='cubic')
    cf2 = axes[1].contourf(grid_x, grid_y, grid_gt, levels=20, cmap='viridis')
    axes[1].set_title(f'Ground Truth Normalized (LC{lc_id})')
    plt.colorbar(cf2, ax=axes[1])

    # 误差（绝对差的归一化）
    error_norm = np.abs(pred_norm - gt_norm)
    error_norm = error_norm / np.max(error_norm)  # 归一化误差
    grid_error = griddata((x, y), error_norm, (grid_x, grid_y), method='cubic')
    cf3 = axes[2].contourf(grid_x, grid_y, grid_error, levels=20, cmap='hot')
    axes[2].set_title(f'Normalized Error (LC{lc_id})')
    plt.colorbar(cf3, ax=axes[2])

    for ax in axes:
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_aspect('equal')

    plt.tight_layout()
    if output_dir:
        save_path = os.path.join(output_dir, f'normalized_contour_comparison_lc{lc_id}.png')
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 归一化contour比较图保存至: {save_path}")
    plt.close()


# 使用示例（在predict.py中调用这些函数）
if __name__ == "__main__":
    # 测试数据（在实际使用中从predict.py传入）
    nodes = np.random.rand(100, 3)
    stress = np.random.rand(100)
    visualize_stress_heatmap(nodes[:, :2], stress, save_path='test_heatmap.png')
    visualize_3d_stress_cloud(nodes, stress, save_path='test_3d_cloud.png')
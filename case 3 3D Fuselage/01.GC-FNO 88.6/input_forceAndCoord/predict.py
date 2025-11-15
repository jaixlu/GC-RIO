import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import glob
import os
from tqdm import tqdm
from scipy.linalg import svd
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 用于3D点云可视化
import seaborn as sns  # 用于热图和分布可视化

# 从 class_and_def_FandC.py 导入必要的类
from class_and_def_FandC import GNNEncoder, GlobalPooling, ForceFusion, GeometryEncoder, \
    ContextAggregator, AdaptiveGridEncoder2D, ConditionalFNO1d, GridToPointDecoder, \
    StressProjection  # 使用 CompleteStressPredictionModel

from train import CompleteStressPredictionModel, TrainingConfig

from loss_function import compute_stress_feature, multi_task_loss, compute_multi_task_loss_for_batch, Rank_loss

import visualize


# ==================== 预测配置 ====================
class PredictionConfig:
    def __init__(self):
        self.feature_dim = 256
        self.num_grid_points = 256
        self.num_refs = 7  # 从训练中获取的参考截面数量
        self.device = torch.device('cpu')
        self.model_path = 'best_model.pth'  # 或 'final_model.pth'best_model
        self.norm_params_path = 'normalization_params.npz'
        self.test_stress_node_path = r"D:\第五篇论文代码环境\论文实验\case 2 3D Wing-100分辨率\Data\01.GC-FNO\stress_and_coord"  # 测试应力节点CSV路径（如果有真实值用于比较）
        self.test_force_path = r"D:\第五篇论文代码环境\论文实验\case 2 3D Wing-70分辨率\Data\01.GC-FNO\force"  # 测试内力CSV路径
        self.rank_prior = r"C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\先验知识框架结果" # 先验知识文件路径（如果有）
        self.save_path = r"D:\第五篇论文代码环境\论文实验\case 2 3D Wing-100分辨率\01.GC-FNO"
        self.output_dir = r"D:\第五篇论文代码环境\pythonProject\output\visualizations"  # 可视化输出目录，调整为你的路径
        os.makedirs(self.output_dir, exist_ok=True)


# ==================== 数据预处理函数 ====================
def standardize_coordinates(nodes):
    centroid = np.mean(nodes, axis=0)
    nodes_centered = nodes - centroid
    U, S, Vt = svd(nodes_centered)
    rotation = Vt.T
    nodes_local = nodes_centered @ rotation
    return nodes_local


def normalize_coordinates(nodes):
    min_coords = np.min(nodes, axis=0)
    max_coords = np.max(nodes, axis=0)
    nodes_normalized = (nodes - min_coords) / (max_coords - min_coords + 1e-8)
    return nodes_normalized

def load_and_preprocess_data(config, norm_params, has_ground_truth=True):
    """
    加载并预处理一个截面的160工况数据
    :param config: PredictionConfig
    :param norm_params: 标准化参数字典
    :param has_ground_truth: 是否有真实应力值（用于比较）
    :return: sections_data dict { 'nodes': [], 'stresses': [] (if has_gt), 'internal_forces': [], 'load_ids': [] }
    """
    # 读取CSV文件（假设文件格式与训练相同）
    stress_node_files = glob.glob(os.path.join(config.test_stress_node_path, "JY_1_processed.csv"))  # 调整为测试文件
    force_files = glob.glob(os.path.join(config.test_force_path, "JY_1.csv"))

    stress_node_files.sort()
    force_files.sort()

    # if len(stress_node_files) != 1 or len(force_files) != 1:
    #     raise ValueError("预期只有一个截面的数据文件")

    sec_id = 0  # 单截面，固定ID
    nodes_df = pd.read_csv(stress_node_files[0], header=None) if has_ground_truth else None
    forces_df = pd.read_csv(force_files[0])

    sections_data = {
        'nodes': [],
        'stresses': [] if has_ground_truth else None,
        'internal_forces': [],
        'load_ids': [],
        'sec_id': sec_id
    }

    num_load_cases = 160
    for lc in range(num_load_cases):
        load_case_id = 200 + lc + 1

        # 内力
        force_lc = forces_df.loc[forces_df.iloc[:, 0] == load_case_id, :].iloc[:, 1:].values
        force_lc = (force_lc - norm_params['force_mean']) / norm_params['force_std']
        sections_data['internal_forces'].append(force_lc)

        if has_ground_truth:
            # 坐标和应力
            coor_lc = nodes_df.loc[nodes_df.iloc[:, 0] == load_case_id, 2:5].values
            stress_lc = nodes_df.loc[nodes_df.iloc[:, 0] == load_case_id, 1].values
            stress_lc = (stress_lc - norm_params['stress_mean']) / norm_params['stress_std']

            coor_lc = standardize_coordinates(coor_lc)
            coor_lc = normalize_coordinates(coor_lc)

            sections_data['nodes'].append(coor_lc)
            sections_data['stresses'].append(stress_lc)
        else:
            # 如果无真实值，需从其他来源获取坐标（假设坐标固定，从第一个文件获取或单独文件）
            # 示例：假设坐标在force文件或单独coord文件，这里需调整
            raise NotImplementedError("无ground truth时的坐标加载需自定义实现")

        sections_data['load_ids'].append(load_case_id)

    print(f"加载截面 {sec_id}: {len(sections_data['nodes'][0])} 个节点, {num_load_cases} 个工况")
    return sections_data


# ==================== 模型加载函数 ====================
# ============ 修复3：load_trained_model_for_prediction中的上下文初始化 ============
def load_trained_model_for_prediction(model_path, device, config):
    print("加载训练好的模型...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    model = CompleteStressPredictionModel(
        feature_dim=config.feature_dim,
        num_sections=config.num_refs,
        num_grid_points=config.num_grid_points
    ).to(device)

    # 关键修复：检查ref_h_geoms_list的维度一致性
    if 'ref_h_geoms_list' in checkpoint:
        ref_h_geoms_list = checkpoint['ref_h_geoms_list']

        # 验证维度
        print(f"参考几何编码维度信息：")
        for i, geom in enumerate(ref_h_geoms_list):
            print(f"  Ref {i}: {geom.shape}")
            geom = geom.to(device)

        # 确保所有维度一致（都是(1, feature_dim)或(feature_dim,)）
        # 如果不一致，需要规范化
        normalized_geoms = []
        for geom in ref_h_geoms_list:
            geom = geom.to(device)
            if geom.dim() == 1:
                geom = geom.unsqueeze(0)  # 确保是(1, feature_dim)
            elif geom.dim() == 2 and geom.shape[0] != 1:
                geom = geom.mean(dim=0, keepdim=True)  # 如果有多行，取平均
            normalized_geoms.append(geom)

        # 现在重新创建ContextAggregator
        model.context_aggregator = ContextAggregator(
            feature_dim=config.feature_dim,
            ref_h_geoms_list=normalized_geoms
        ).to(device)

        print(f"✓ 上下文聚合器已正确初始化: {len(normalized_geoms)} 个参考截面")
    else:
        print("⚠ 未找到参考截面编码")

    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ 模型权重加载完成")

    return model, checkpoint


# ==================== 预测函数 ====================
def predict_stress(model, sections_data, config, norm_params):
    """
    对一个截面的160工况进行预测
    :return: predictions list (每个工况的预测应力), ground_truths list (如果有)
    """
    model.eval()
    predictions = []
    ground_truths = sections_data['stresses'] if sections_data['stresses'] is not None else None

    with torch.no_grad():
        for lc in tqdm(range(160), desc="Predicting"):
            nodes = sections_data['nodes'][lc]  # numpy array
            forces = torch.tensor(sections_data['internal_forces'][lc], dtype=torch.float32).to(config.device)
            true_stress = torch.tensor(sections_data['stresses'][lc], dtype=torch.float32).to(config.device)

            # 修复：保持在同一设备上，不要转换为numpy后再转回
            nodes_tensor = torch.tensor(nodes, dtype=torch.float32).to(config.device)

            # 确保forces的正确形状
            if forces.dim() == 1:
                forces = forces.unsqueeze(0)  # (1, 8)

            # 前向传播
            predicted_stress = model(nodes_tensor, forces)  # 模型forward: nodes (numpy), forces (tensor)

            # ===== 重要：避免在训练中反复反归一化 =====
            # 保持标准化形式用于MSE计算
            mse_normalized = torch.mean((predicted_stress - true_stress.unsqueeze(-1)) ** 2)

            # 仅在需要时反归一化用于显示
            predicted_stress_unnorm = predicted_stress.detach() * norm_params['stress_std'] + norm_params['stress_mean']
            true_stress_unnorm = true_stress.unsqueeze(-1) * norm_params['stress_std'] + norm_params['stress_mean']

            print(f'应力场标准化MSE：{mse_normalized:.6f}')
            print(f'应力场实际差异：{torch.mean((predicted_stress_unnorm - true_stress_unnorm) ** 2):.6f}')

            # 存储标准化预测值
            predictions.append(predicted_stress.detach().cpu().numpy())

        if ground_truths is not None:
            # 保存为标准化形式
            ground_truths = [torch.tensor(gt, dtype=torch.float32).numpy() for gt in ground_truths]

        return predictions, ground_truths

# ==================== 性能指标计算函数 =========
def compute_prediction_metrics(predictions, ground_truths, sections_data):
    """
    计算预测性能指标
    """
    if ground_truths is None:
        print("无真实值，无法计算指标")
        return None

    metrics = {
        'mse_per_lc': [],
        'mae_per_lc': [],
        'rmse_per_lc': [],
        'r2_per_lc': [],
        'max_error_per_lc': []
    }

    print("\n" + "=" * 50)
    print("预测性能指标")
    print("=" * 50)

    for lc in range(len(predictions)):
        pred = predictions[lc].squeeze()
        gt = ground_truths[lc].squeeze()

        # 确保形状一致
        if pred.shape != gt.shape:
            min_len = min(len(pred), len(gt))
            pred = pred[:min_len]
            gt = gt[:min_len]

        # 计算各项指标
        mse = np.mean((pred - gt) ** 2)
        mae = np.mean(np.abs(pred - gt))
        rmse = np.sqrt(mse)

        # R²计算
        ss_res = np.sum((pred - gt) ** 2)
        ss_tot = np.sum((gt - np.mean(gt)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))

        max_error = np.max(np.abs(pred - gt))

        metrics['mse_per_lc'].append(mse)
        metrics['mae_per_lc'].append(mae)
        metrics['rmse_per_lc'].append(rmse)
        metrics['r2_per_lc'].append(r2)
        metrics['max_error_per_lc'].append(max_error)

        if lc < 5:  # 只打印前5个工况的详细指标
            print(f"工况 {lc + 1}: MSE={mse:.4f}, MAE={mae:.4f}, R²={r2:.4f}, MaxError={max_error:.4f}")

    # 计算平均指标
    avg_metrics = {
        'avg_mse': np.mean(metrics['mse_per_lc']),
        'avg_mae': np.mean(metrics['mae_per_lc']),
        'avg_rmse': np.mean(metrics['rmse_per_lc']),
        'avg_r2': np.mean(metrics['r2_per_lc']),
        'avg_max_error': np.mean(metrics['max_error_per_lc'])
    }

    print("\n平均指标:")
    print(f"MSE: {avg_metrics['avg_mse']:.4f}")
    print(f"MAE: {avg_metrics['avg_mae']:.4f}")
    print(f"RMSE: {avg_metrics['avg_rmse']:.4f}")
    print(f"R²: {avg_metrics['avg_r2']:.4f}")
    print(f"最大误差: {avg_metrics['avg_max_error']:.4f}")

    return metrics, avg_metrics

# ==================== 可视化函数（基于神经算子论文） ====================
def visualize_predictions(predictions, ground_truths, sections_data, config, lc_id=0, stress_std=0, stress_mean=0):
    """
    改进的可视化函数
    """
    try:
        nodes = sections_data['nodes'][lc_id]
        pred = predictions[lc_id].squeeze()
        gt = ground_truths[lc_id].squeeze() if ground_truths else None

        print(f"可视化数据 - 节点数: {len(nodes)}, 预测应力范围: [{np.min(pred):.3f}, {np.max(pred):.3f}]")
        if gt is not None:
            print(f"真实应力范围: [{np.min(gt):.3f}, {np.max(gt):.3f}]")

        # 1. 点云热图 - 使用2D投影避免3D问题
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 预测应力热图 (2D投影)
        sc1 = axes[0, 0].scatter(nodes[:, 0], nodes[:, 1], c=pred, cmap='viridis', s=20)
        axes[0, 0].set_title(f'Predicted Stress (LC{lc_id})')
        axes[0, 0].set_xlabel('X')
        axes[0, 0].set_ylabel('Y')
        plt.colorbar(sc1, ax=axes[0, 0])

        if gt is not None:
            # 真实应力热图
            sc2 = axes[0, 1].scatter(nodes[:, 0], nodes[:, 1], c=gt, cmap='viridis', s=20)
            axes[0, 1].set_title(f'Ground Truth Stress (LC{lc_id})')
            axes[0, 1].set_xlabel('X')
            axes[0, 1].set_ylabel('Y')
            plt.colorbar(sc2, ax=axes[0, 1])

            # 误差热图
            error = np.abs(pred - gt)
            sc3 = axes[1, 0].scatter(nodes[:, 0], nodes[:, 1], c=error, cmap='hot', s=20)
            axes[1, 0].set_title(f'Absolute Error (LC{lc_id})')
            axes[1, 0].set_xlabel('X')
            axes[1, 0].set_ylabel('Y')
            plt.colorbar(sc3, ax=axes[1, 0])

            # 预测vs真实散点图
            axes[1, 1].scatter(gt, pred, alpha=0.6, s=10)
            min_val = min(gt.min(), pred.min())
            max_val = max(gt.max(), pred.max())
            axes[1, 1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            axes[1, 1].set_xlabel('Ground Truth')
            axes[1, 1].set_ylabel('Predicted')
            axes[1, 1].set_title(f'Predicted vs Ground Truth (LC{lc_id})')
            axes[1, 1].grid(True, alpha=0.3)

            # 计算并显示R²
            r2 = 1 - np.sum((pred - gt) ** 2) / np.sum((gt - np.mean(gt)) ** 2)
            axes[1, 1].text(0.05, 0.95, f'R² = {r2:.4f}', transform=axes[1, 1].transAxes,
                            bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        heatmap_path = os.path.join(config.output_dir, f'stress_comparison_lc{lc_id}.png')
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        print(f"✓ 热图保存至: {heatmap_path}")
        plt.close()

        # 2. 误差分布直方图
        if gt is not None:
            plt.figure(figsize=(10, 6))
            error = pred - gt
            plt.hist(error, bins=50, alpha=0.7, edgecolor='black')
            plt.xlabel('Prediction Error')
            plt.ylabel('Frequency')
            plt.title(f'Error Distribution (LC{lc_id})')
            plt.grid(True, alpha=0.3)

            # 添加统计信息
            stats_text = f'Mean: {np.mean(error):.4f}\nStd: {np.std(error):.4f}'
            plt.annotate(stats_text, xy=(0.02, 0.95), xycoords='axes fraction',
                         bbox=dict(boxstyle="round", facecolor='wheat', alpha=0.5))

            error_path = os.path.join(config.output_dir, f'error_distribution_lc{lc_id}.png')
            plt.savefig(error_path, dpi=300, bbox_inches='tight')
            print(f"✓ 误差分布图保存至: {error_path}")
            plt.close()

        # 3. 多工况趋势图
        if len(predictions) > 1 and gt is not None:
            plt.figure(figsize=(12, 6))

            # 计算每个工况的平均应力
            mean_preds = [np.mean(p.squeeze()) for p in predictions]
            mean_gts = [np.mean(g.squeeze()) for g in ground_truths]

            plt.plot(range(len(mean_preds)), mean_preds, 'b-', label='Predicted Mean Stress', linewidth=2)
            plt.plot(range(len(mean_gts)), mean_gts, 'r--', label='Ground Truth Mean Stress', linewidth=2)

            plt.xlabel('Load Case ID')
            plt.ylabel('Mean Stress')
            plt.title('Mean Stress Across Load Cases')
            plt.legend()
            plt.grid(True, alpha=0.3)

            trend_path = os.path.join(config.output_dir, 'mean_stress_trend.png')
            plt.savefig(trend_path, dpi=300, bbox_inches='tight')
            print(f"✓ 趋势图保存至: {trend_path}")
            plt.close()

    except Exception as e:
        print(f"可视化错误: {e}")
        import traceback
        traceback.print_exc()

# =======计算排序相关性函数=========
def compute_correlation_coefficient(predictions, ground_truths, stresses_std,stresses_mean):
    """
    计算相关系数
    """

    # predictions = np.array(predictions * stresses_std + stresses_mean, dtype=object)
    # ground_truths = np.array(ground_truths * stresses_std + stresses_mean, dtype=object)
    predictions = [p * stresses_std + stresses_mean for p in predictions]
    ground_truths = [g * stresses_std + stresses_mean for g in ground_truths]
    pred_scores = []
    prior_scores = []
    for lc in range(len(predictions)):
        temp_pred_scores = torch.tensor(predictions[lc], dtype=torch.float32)
        temp_prior_scores = torch.tensor(ground_truths[lc], dtype=torch.float32)

        temp_pred_scores = compute_stress_feature(temp_pred_scores, stress_std=1, stress_mean=0)
        temp_prior_scores = compute_stress_feature(temp_prior_scores, stress_std=1, stress_mean=0)

        pred_scores.append(temp_pred_scores)
        prior_scores.append(temp_prior_scores)

    pred_scores_tensor = torch.stack(pred_scores)
    prior_scores_tensor = torch.stack(prior_scores)

    # 计算截面级排序损失
    _, pred_sort_indices = torch.sort(pred_scores_tensor, descending=False)
    pred_ranks = torch.argsort(pred_sort_indices) + 1

    _, prior_sort_indices = torch.sort(prior_scores_tensor, descending=False)
    prior_ranks = torch.argsort(prior_sort_indices) + 1

    corr, _ = spearmanr(pred_ranks.numpy(), prior_ranks.numpy())
    mse = np.mean((pred_ranks.numpy() - prior_ranks.numpy()) ** 2)
    # MSE_visluization = np.mean((pred_scores_tensor - prior_scores_tensor) ** 2)
    print(f"{'-'*50}")
    print(f"MSE: {mse:.4f}")
    print(f"相关系数: {corr:.4f}")
    print(f"{'-' * 50}")

    return corr,pred_ranks,prior_ranks


def visualize_stress_heatmaps(predictions, ground_truths, sections_data, config, lc_id=0, stresses_std=1, stresses_mean=0):
    """
    生成指定工况的预测热图、真实热图和误差热图，三个子图在一张图上。

    :param predictions: 预测应力列表 (标准化或未标准化)
    :param ground_truths: 真实应力列表 (如果有)
    :param sections_data: 包含 'nodes' 的数据字典
    :param config: PredictionConfig 对象，用于输出目录
    :param lc_id: 要可视化的工况 ID (默认 0)
    """
    if ground_truths is None:
        print("无真实值，无法生成对比热图")
        return
    predictions = [p * stresses_std + stresses_mean for p in predictions]
    ground_truths = [g * stresses_std + stresses_mean for g in ground_truths]
    nodes = sections_data['nodes'][lc_id]  # (N, 3) 或 (N, 2)，假设使用 x,y
    pred = predictions[lc_id].squeeze()  # (N,)
    gt = ground_truths[lc_id].squeeze()  # (N,)
    error = np.abs(pred - gt)  # (N,)

    # 创建 1x3 子图布局
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Stress Heatmaps for Load Case {lc_id}', fontsize=16)

    # 1. 预测热图
    sc1 = axes[0].scatter(nodes[:, 0], nodes[:, 1], c=pred, cmap='viridis', s=20)
    axes[0].set_title('Predicted Stress')
    axes[0].set_xlabel('X')
    axes[0].set_ylabel('Y')
    plt.colorbar(sc1, ax=axes[0])

    # 2. 真实热图
    sc2 = axes[1].scatter(nodes[:, 0], nodes[:, 1], c=gt, cmap='viridis', s=20)
    axes[1].set_title('Ground Truth Stress')
    axes[1].set_xlabel('X')
    axes[1].set_ylabel('Y')
    plt.colorbar(sc2, ax=axes[1])

    # 3. 误差热图
    sc3 = axes[2].scatter(nodes[:, 0], nodes[:, 1], c=error, cmap='hot', s=20)
    axes[2].set_title('Absolute Error')
    axes[2].set_xlabel('X')
    axes[2].set_ylabel('Y')
    plt.colorbar(sc3, ax=axes[2])

    plt.tight_layout()
    output_path = os.path.join(config.output_dir, f'stress_heatmaps_lc{lc_id}.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ 热图保存至: {output_path}")

    # 显示热图
    plt.show()


# ==================== 主函数 ====================
if __name__ == "__main__":
    config = PredictionConfig()
    print(f"使用设备: {config.device}")

    # 加载标准化参数
    if os.path.exists(config.norm_params_path):
        norm_data = np.load(config.norm_params_path)
        norm_params = {
            'force_mean': norm_data['force_mean'],
            'force_std': norm_data['force_std'],
            'stress_mean': norm_data['stress_mean'],
            'stress_std': norm_data['stress_std']
        }
        print("✓ 标准化参数加载完成")
    else:
        print("⚠ 标准化参数文件不存在，将尝试从模型检查点加载")
        norm_params = None

    # 加载模型（关键改进）
    model, checkpoint = load_trained_model_for_prediction(config.model_path, config.device, config)

    # 如果标准化参数文件不存在，使用检查点中的参数
    if norm_params is None and 'normalization_params' in checkpoint:
        norm_params = checkpoint['normalization_params']
        print("✓ 使用检查点中的标准化参数")
    elif norm_params is None:
        raise ValueError("无法找到标准化参数")

    # 加载测试数据
    sections_data = load_and_preprocess_data(config, norm_params, has_ground_truth=True)

    # 进行预测
    predictions, ground_truths = predict_stress(model, sections_data, config, norm_params)
    # visualize_stress_heatmaps(predictions, ground_truths, sections_data, config, lc_id=0, stresses_std=norm_params['stress_std'], stresses_mean=norm_params['stress_mean'])

    # 最终相关性结果
    corr,pred_ranks,prior_ranks = compute_correlation_coefficient(predictions, ground_truths, norm_params['stress_std'], norm_params['stress_mean'])
    # 假设 pred_ranks 和 prior_rank 已定义
    MSE_visulization = (pred_ranks.numpy() - prior_ranks.numpy()) ** 2

    df_mse = pd.DataFrame(MSE_visulization, columns=['MSE'])
    df_mse.to_csv(config.save_path + 'MSE_visulization_1.csv', index=False)

    # 计算指标
    if ground_truths is not None:
        metrics, avg_metrics = compute_prediction_metrics(predictions, ground_truths, sections_data)

        # 保存指标到文件
        metrics_df = pd.DataFrame({
            'load_case': range(len(predictions)),
            'mse': metrics['mse_per_lc'],
            'mae': metrics['mae_per_lc'],
            'rmse': metrics['rmse_per_lc'],
            'r2': metrics['r2_per_lc'],
            'max_error': metrics['max_error_per_lc']
        })
        metrics_path = os.path.join(config.output_dir, 'prediction_metrics.csv')
        metrics_df.to_csv(metrics_path, index=False)
        print(f"✓ 详细指标保存至: {metrics_path}")

    # 可视化多个工况
    num_visualize = min(3, len(predictions))
    # for lc_id in range(num_visualize):
    #     print(f"\n可视化工况 {lc_id}...")
    #     visualize_predictions(predictions, ground_truths, sections_data, config, lc_id)

    print("\n预测和可视化完成!")

    # print(f'{"-" * 50}')
    # print(f'可视化程序')
    # print(f'{"-" * 50}')
    # for lc_id in range(num_visualize):
    #     nodes = sections_data['nodes'][lc_id]
    #     pred = predictions[lc_id].squeeze()
    #     gt = ground_truths[lc_id].squeeze() if ground_truths else None
    #
    #     # 调用新函数
    #     visualize.visualize_stress_heatmap(nodes[:, :2], pred, title=f'Predicted Stress (LC{lc_id})',
    #                                        save_path=os.path.join(config.output_dir, f'pred_heatmap_lc{lc_id}.png'))
    #
    #     if gt is not None:
    #         visualize.visualize_stress_heatmap(nodes[:, :2], gt, title=f'Ground Truth Stress (LC{lc_id})',
    #                                            save_path=os.path.join(config.output_dir, f'gt_heatmap_lc{lc_id}.png'))
    #
    #         error = pred - gt
    #         visualize.visualize_error_distribution(error, title=f'Error Distribution (LC{lc_id})',
    #                                                save_path=os.path.join(config.output_dir,
    #                                                                       f'error_dist_lc{lc_id}.png'))
    #
    #         visualize.visualize_pred_vs_gt(pred, gt, title=f'Pred vs GT (LC{lc_id})',
    #                                        save_path=os.path.join(config.output_dir, f'pred_vs_gt_lc{lc_id}.png'))
    #
    #         visualize.visualize_comparative_heatmaps(nodes, pred, gt, lc_id, config.output_dir)
    #
    #
    #         visualize.visualize_comparative_normalized_contours(nodes, pred, gt, lc_id, config.output_dir,sort_values=False)
    #
    #         # 单张预测contour
    #         visualize.visualize_normalized_contour_heatmap(nodes, pred,
    #                                                        title=f'Predicted Normalized Stress (LC{lc_id})',
    #                                                        save_path=os.path.join(config.output_dir,
    #                                                                               f'pred_norm_contour_lc{lc_id}.png'))
    #
    #         # 单张真实
    #         visualize.visualize_normalized_contour_heatmap(nodes, gt,
    #                                                        title=f'Ground Truth Normalized Stress (LC{lc_id})',
    #                                                        save_path=os.path.join(config.output_dir,
    #                                                                               f'gt_norm_contour_lc{lc_id}.png'))
    #
    # # 多工况可视化
    # mean_preds = [np.mean(p.squeeze()) for p in predictions]
    # mean_gts = [np.mean(g.squeeze()) for g in ground_truths] if ground_truths else None
    # visualize.visualize_mean_stress_trend(mean_preds, mean_gts,
    #                                       save_path=os.path.join(config.output_dir, 'mean_stress_trend.png'))
    #
    # # 误差箱线图
    # errors_per_lc = [np.abs(predictions[i].squeeze() - ground_truths[i].squeeze()) for i in
    #                  range(len(predictions))] if ground_truths else None
    # if errors_per_lc:
    #     visualize.visualize_error_boxplot(errors_per_lc, save_path=os.path.join(config.output_dir, 'error_boxplot.png'))
    #
    # # 排序相关性（从compute_correlation_coefficient中获取pred_ranks, prior_ranks, corr）
    # # 假设你有pred_ranks, prior_ranks, corr
    # visualize.visualize_rank_correlation(pred_ranks.flatten(), prior_ranks.flatten(), corr,
    #                                      save_path=os.path.join(config.output_dir, 'rank_correlation.png'))
    #
    # # 应力小提琴图
    # stresses_per_lc = [p.squeeze() for p in predictions]
    # visualize.visualize_stress_violin(stresses_per_lc, is_pred=True,
    #                                   save_path=os.path.join(config.output_dir, 'pred_stress_violin.png'))
    #
    # if ground_truths:
    #     gt_stresses_per_lc = [g.squeeze() for g in ground_truths]
    #     visualize.visualize_stress_violin(gt_stresses_per_lc, is_pred=False,
    #                                       save_path=os.path.join(config.output_dir, 'gt_stress_violin.png'))

    # 如果有更多数据，如内力和应力的相关性，可以创建DataFrame并调用visualize_correlation_matrix


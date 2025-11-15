import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import glob
import os
from tqdm import tqdm
from scipy.linalg import svd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 用于3D点云可视化
import seaborn as sns  # 用于热图和分布可视化

# 从 class_and_def_FandC.py 导入必要的类
from class_and_def_FandC import GNNEncoder, GlobalPooling, ForceFusion, GeometryEncoder, \
    ContextAggregator, AdaptiveGridEncoder2D, ConditionalFNO1d, GridToPointDecoder, \
    StressProjection  # 使用 CompleteStressPredictionModel

from train import CompleteStressPredictionModel


# ==================== 预测配置 ====================
class PredictionConfig:
    def __init__(self):
        self.feature_dim = 128
        self.num_grid_points = 256
        self.num_refs = 7  # 从训练中获取的参考截面数量
        self.device = torch.device('cpu')
        self.model_path = 'final_model.pth'  # 或 'final_model.pth'
        self.norm_params_path = 'normalization_params.npz'
        self.test_stress_node_path = r"C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\预测数据集"  # 测试应力节点CSV路径（如果有真实值用于比较）
        self.test_force_path = r"C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\预测数据集"  # 测试内力CSV路径
        self.rank_prior = r"C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\预测数据集" # 先验知识文件路径（如果有）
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
    stress_node_files = glob.glob(os.path.join(config.test_stress_node_path, "JY_*_processed.csv"))  # 调整为测试文件
    force_files = glob.glob(os.path.join(config.test_force_path, "JY_*_forces.csv"))

    stress_node_files.sort()
    force_files.sort()

    if len(stress_node_files) != 1 or len(force_files) != 1:
        raise ValueError("预期只有一个截面的数据文件")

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
            # 对于预测，输入stresses设置为零（假设模型可处理；如果不适用，需调整模型结构）
            stresses_input = np.zeros(nodes.shape[0])  # numpy array

            nodes_tensor = torch.tensor(nodes, dtype=torch.float32).to(config.device) # 转为tensor,便于模型输入
            stresses_input_tensor = torch.tensor(stresses_input, dtype=torch.float32).to(config.device) # 转为tensor,便于模型输入

            predicted_stress = model(nodes_tensor, forces)  # 模型forward: nodes (numpy), forces (tensor)

            # 反标准化
            predicted_stress = predicted_stress.cpu().numpy() * norm_params['stress_std'] + norm_params['stress_mean']
            predictions.append(predicted_stress)

    # 如果有ground truth，也反标准化
    if ground_truths is not None:
        ground_truths = [gt * norm_params['stress_std'] + norm_params['stress_mean'] for gt in ground_truths]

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
def visualize_predictions(predictions, ground_truths, sections_data, config, lc_id=0):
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

# ==================== 主函数 ==================

if __name__ == "__main__":
    config = PredictionConfig()
    print(f"使用设备: {config.device}")

    # 加载标准化参数
    norm_data = np.load(config.norm_params_path)
    norm_params = {
        'force_mean': norm_data['force_mean'],
        'force_std': norm_data['force_std'],
        'stress_mean': norm_data['stress_mean'],
        'stress_std': norm_data['stress_std']
    }

    # 加载测试数据
    sections_data = load_and_preprocess_data(config, norm_params, has_ground_truth=True)

    # 初始化并加载模型
    model = CompleteStressPredictionModel(
        feature_dim=config.feature_dim,
        num_sections=7,
        num_grid_points=config.num_grid_points
    ).to(config.device)

    # 创建 dummy ref_h_geoms_list
    dummy_refs = [torch.zeros(1, config.feature_dim).to(config.device) for _ in range(config.num_refs)]
    model.context_aggregator = ContextAggregator(
        feature_dim=config.feature_dim, ref_h_geoms_list=dummy_refs
    ).to(config.device)

    # 加载模型权重
    checkpoint = torch.load(config.model_path, map_location=config.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✓ 模型加载完成")

    # 进行预测
    predictions, ground_truths = predict_stress(model, sections_data, config, norm_params)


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
    num_visualize = min(3, len(predictions))  # 可视化前3个工况
    for lc_id in range(num_visualize):
        print(f"\n可视化工况 {lc_id}...")
        visualize_predictions(predictions, ground_truths, sections_data, config, lc_id)

    print("\n预测和可视化完成!")
"""
预测脚本：使用训练好的神经算子模型预测测试数据集的应力值

修改说明：
- 支持预测单个load_id或整个测试集（--all_loads True）。
- 适应测试数据集格式：JY_test_processed.csv包含坐标和应力。
- 可选：如果提供--rank_file，计算预测排序与先验排序的相关性。
- 新增：为方便在PyCharm等IDE中直接运行，添加调试模式。如果不提供命令行参数，使用硬编码的默认路径和参数（你可以修改这些默认值）。

使用示例（命令行，单个工况）：
python predict_new_grok.py --coord_file "path/to/JY_test_processed.csv" --force_file "path/to/JY_test_forces.csv" --stress_file "path/to/JY_test_processed.csv" --load_id 201 --sec_id 7 --device cpu

使用示例（命令行，整个测试集）：
python predict_new_grok.py --coord_file "path/to/JY_test_processed.csv" --force_file "path/to/JY_test_forces.csv" --stress_file "path/to/JY_test_processed.csv" --sec_id 7 --device cpu --all_loads True --rank_file "path/to/JY_rank_prior.csv"

在PyCharm中直接Run：脚本会使用以下硬编码默认参数（修改这些值以匹配你的路径）。
"""

import argparse
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from scipy.linalg import svd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr  # 添加spearmanr用于排序相关性
from class_and_def_FandC import GeometryEncoder, ContextAggregator  # 确保导入ContextAggregator
from loss_function import compute_stress_feature  # 如果需要计算分数
import os
import sys  # 新增：用于检测命令行参数

from train import CompleteStressPredictionModel  # 导入模型训练函数

# ==================== 数据预处理函数 ====================
def standardize_coordinates(nodes):
    """计算形心并使用SVD对齐主轴"""
    centroid = np.mean(nodes, axis=0)
    nodes_centered = nodes - centroid
    U, S, Vt = svd(nodes_centered)
    rotation = Vt.T
    nodes_local = nodes_centered @ rotation
    return nodes_local

def normalize_coordinates(nodes):
    """Min-Max归一化到[0,1]"""
    min_coords = np.min(nodes, axis=0)
    max_coords = np.max(nodes, axis=0)
    nodes_normalized = (nodes - min_coords) / (max_coords - min_coords + 1e-8)
    return nodes_normalized

def preprocess_nodes(nodes):
    """预处理节点坐标：标准化 + 归一化"""
    nodes = standardize_coordinates(nodes)
    nodes = normalize_coordinates(nodes)
    return nodes

def preprocess_forces(forces, force_mean, force_std):
    """标准化内力"""
    return (forces - force_mean) / force_std

def unnormalize_stress(stress, stress_mean, stress_std):
    """反标准化应力"""
    return stress * stress_std + stress_mean

# ==================== 模型加载函数 ====================
def load_model(model_path, feature_dim=128, num_sections=7, num_grid_points=256, device=torch.device('cpu')):
    """加载模型、标准化参数和参考截面"""
    checkpoint = torch.load(model_path, map_location=device)

    # 初始化模型
    model = CompleteStressPredictionModel(
        feature_dim=feature_dim,
        num_sections=num_sections,
        num_grid_points=num_grid_points
    )

    # 从 checkpoint 读取 ref_h_geoms_list，并初始化 context_aggregator
    ref_h_geoms_list = checkpoint['ref_h_geoms_list']
    model.context_aggregator = ContextAggregator(
        feature_dim=feature_dim,
        ref_h_geoms_list=ref_h_geoms_list
    ).to(device)

    # 加载模型权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # 加载标准化参数
    norm_params = checkpoint['normalization_params']
    force_mean = norm_params['force_mean']
    force_std = norm_params['force_std']
    stress_mean = norm_params['stress_mean']
    stress_std = norm_params['stress_std']

    return model, force_mean, force_std, stress_mean, stress_std

# ==================== 预测函数 ====================
def predict_stress(model, nodes, forces, device):  # 移除sec_id，因为forward不使用
    """使用模型预测应力"""
    # 预处理输入
    nodes_processed = preprocess_nodes(nodes)
    forces_processed = preprocess_forces(forces, force_mean, force_std)

    # 转换为tensor
    nodes_tensor = torch.tensor(nodes_processed, dtype=torch.float32).to(device)
    forces_tensor = torch.tensor(forces_processed, dtype=torch.float32).unsqueeze(0).to(device)

    # 前向传播
    with torch.no_grad():
        predicted_stress = model(nodes_tensor, forces_tensor)

    return predicted_stress.cpu().numpy()

# ==================== 评估函数 ====================
def evaluate_predictions(pred_stress, true_stress, stress_mean, stress_std):
    """计算评估指标"""
    # 反标准化
    pred_unnorm = unnormalize_stress(pred_stress, stress_mean, stress_std)
    true_unnorm = unnormalize_stress(true_stress, stress_mean, stress_std)

    # 计算指标
    mse = mean_squared_error(true_unnorm, pred_unnorm)
    mae = mean_absolute_error(true_unnorm, pred_unnorm)
    pearson_corr, _ = pearsonr(true_unnorm.flatten(), pred_unnorm.flatten())

    return mse, mae, pearson_corr, pred_unnorm, true_unnorm

# ==================== 主函数 ====================
if __name__ == "__main__":
    # 新增：调试模式，如果在IDE中运行且无参数，使用硬编码默认值
    if len(sys.argv) == 1:  # 没有命令行参数，假设在PyCharm直接Run
        print("Running in debug mode with hardcoded parameters...")
        class Args:
            model_path = 'best_model.pth'  # 修改为你的模型路径
            coord_file = r'C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\预测数据集\JY_test_processed.csv'  # 修改为你的路径
            force_file = r'C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\预测数据集\JY_test_forces.csv'
            stress_file = r'C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\预测数据集\JY_test_processed.csv'
            load_id = None  # 设置为None以处理所有，或指定如201
            sec_id = 7
            device = 'cpu'
            all_loads = True  # 默认处理所有工况
            rank_file = r'C:\Users\15095\Desktop\课题一-飞机载荷相关研究\第五篇论文-模型迁移泛化\数据集建立\预测数据集\JY_rank_prior.csv'  # 可选

        args = Args()
    else:
        # 正常argparse模式
        parser = argparse.ArgumentParser(description="Predict stress using trained neural operator model")
        parser.add_argument('--model_path', type=str, default='best_model.pth', help='Path to the trained model')
        parser.add_argument('--coord_file', type=str, required=True, help='Path to node coordinates CSV (e.g., JY_test_processed.csv)')
        parser.add_argument('--force_file', type=str, required=True, help='Path to internal forces CSV (e.g., JY_test_forces.csv)')
        parser.add_argument('--stress_file', type=str, required=True, help='Path to true stress CSV (same as coord_file for test data)')
        parser.add_argument('--load_id', type=int, default=None, help='Load case ID to predict (if not using --all_loads)')
        parser.add_argument('--sec_id', type=int, default=7, help='Section ID (for new test section, default 7)')
        parser.add_argument('--device', type=str, default='cpu', help='Device: cpu or cuda')
        parser.add_argument('--all_loads', action='store_true', help='Predict for all load_ids in the file')
        parser.add_argument('--rank_file', type=str, default=None, help='Path to rank prior CSV (optional, for rank correlation)')

        args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载模型和参数
    model, force_mean, force_std, stress_mean, stress_std = load_model(
        args.model_path, device=device
    )

    # 读取数据
    nodes_df = pd.read_csv(args.coord_file, header=None)  # 无表头
    forces_df = pd.read_csv(args.force_file)  # 有表头
    stress_df = pd.read_csv(args.stress_file, header=None)  # 无表头，同coord_file

    # 获取所有唯一load_id
    all_load_ids = nodes_df.iloc[:, 0].unique()
    print(f"Found {len(all_load_ids)} unique load_ids: {all_load_ids}")

    # 准备结果列表
    results = []
    all_preds = []
    all_trues = []
    all_scores = []  # 用于排序分数

    if args.all_loads:
        load_ids_to_process = all_load_ids
    else:
        if args.load_id is None:
            raise ValueError("Must provide --load_id or use --all_loads True")
        load_ids_to_process = [args.load_id]

    for load_id in load_ids_to_process:
        print(f"\nProcessing load_id: {load_id}")

        # 提取数据
        nodes = nodes_df.loc[nodes_df.iloc[:, 0] == load_id, 2:5].values  # 坐标 (columns 2-4)
        true_stress = stress_df.loc[stress_df.iloc[:, 0] == load_id, 1].values  # 应力 (column 1)
        forces_row = forces_df.loc[forces_df.iloc[:, 0] == load_id, :].iloc[:, 1:]  # 内力 (columns 1+)

        if len(nodes) == 0 or len(forces_row) == 0 or len(true_stress) == 0:
            print(f"Skipping load_id {load_id}: No data found")
            continue

        forces = forces_row.values

        # 预测
        pred_stress = predict_stress(model, nodes, forces, device)

        # 评估
        mse, mae, pearson_corr, pred_unnorm, true_unnorm = evaluate_predictions(pred_stress, true_stress, stress_mean, stress_std)
        print(f"load_id {load_id} - MSE: {mse:.6f}, MAE: {mae:.6f}, Pearson: {pearson_corr:.4f}")

        results.append({'load_id': load_id, 'mse': mse, 'mae': mae, 'pearson': pearson_corr})

        # 保存预测和真实值
        all_preds.extend(pred_unnorm.flatten())
        all_trues.extend(true_unnorm.flatten())

        score_pred_stress = torch.tensor(pred_stress.flatten(), dtype=torch.float32, device=device)
        # 可选：计算排序分数（用于后续相关性）
        score = compute_stress_feature(score_pred_stress, stress_mean=stress_mean, stress_std=stress_std)
        all_scores.append({'load_id': load_id, 'pred_score': score})

    # 保存所有预测结果到CSV
    pd.DataFrame(results).to_csv('evaluation_results.csv', index=False)
    pd.DataFrame({'predicted_stress': all_preds, 'true_stress': all_trues}).to_csv('all_predictions.csv', index=False)
    print("\nAll predictions saved to 'all_predictions.csv' and evaluation to 'evaluation_results.csv'")

    # 可选：如果提供rank_file，计算整体排序相关性
    if args.rank_file:
        rank_df = pd.read_csv(args.rank_file)
        # 假设rank_df列：load_id (col0), prior_score (col1)
        prior_scores = rank_df.iloc[:, 1].values  # 先验分数
        pred_scores = pd.DataFrame(all_scores)['pred_score'].values

        if len(pred_scores) == len(prior_scores):
            spearman_corr, _ = spearmanr(pred_scores, prior_scores)
            print(f"Overall Spearman Rank Correlation: {spearman_corr:.4f}")
        else:
            print("Warning: Number of pred_scores and prior_scores mismatch, skipping rank correlation")
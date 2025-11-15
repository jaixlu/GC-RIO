#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MeshNO模型预测脚本
使用训练好的模型对新的160个工况进行应力场预测和危险程度排序
"""

import os
import torch
import numpy as np
import scipy.io as sio
import pandas as pd
from utilities3 import RangeNormalizer, LpLoss
from utilsLNO import MeshNO
from lapy import TetMesh, Solver
from utilities3 import GetDLO  # 假设这是正确的导入，根据main.py
from scipy.stats import spearmanr


def load_model(model_path, modes, width, data_path, device):
    """
    加载训练好的模型
    """
    print(f"正在加载模型: {model_path}")

    # 加载模型权重
    model_state_dict = torch.load(model_path, map_location=device)

    # 从数据中重建必要的矩阵和基础（类似于训练脚本）
    Data = sio.loadmat(data_path)
    n_t = Data['stress'].shape[1]  # 时间步或节点数
    points = Data['nodes']
    faces = Data['elements'] - 1
    faces = faces.astype(int)
    mesh = TetMesh(points, faces)
    fem = Solver(mesh)
    k = 128  # 从main.py中固定
    evals, LBO_MATRIX = fem.eigs(k=k)
    lbo_basis = torch.Tensor(LBO_MATRIX[:, :modes])
    MATRIX = torch.Tensor(lbo_basis).to(device)
    INVERSE = (MATRIX.T @ MATRIX).inverse() @ MATRIX.T

    # 重建DLO部分
    dataX = torch.tensor(Data['force'].astype(np.float32))
    DLO = GetDLO(modes)
    L_matrix = DLO.Get1dLaplace(dataX.shape[1])
    eigenvalue, E = DLO.GetE(L_matrix)
    E = torch.Tensor(E).to(device)
    E_inverse = torch.Tensor(E.T).to(device)  # 注意main.py中E_inverse = E.T

    # 重建模型
    model = MeshNO(modes, width, MATRIX, INVERSE, E, E_inverse).to(device)
    model.load_state_dict(model_state_dict)
    model.eval()

    print("模型加载完成！")
    return model


def compute_stress_feature(stress_data, thresholds=[600, 500, 400, 300, 200, 150, 100, 40],
                           ratios=[0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1], stress_mean=None, stress_std=None):
    """
    计算应力特征分数
    """
    # 确保输入是1D数组
    stress_data = stress_data.flatten()
    stress_data = stress_data * stress_std + stress_mean  # 标准化

    num_nodes = stress_data.shape[0]

    # 将阈值和比例转换为张量，与stress_data相同设备
    device = stress_data.device
    thresholds_tensor = torch.tensor(thresholds, dtype=torch.float32, device=device)
    ratios_tensor = torch.tensor(ratios, dtype=torch.float32, device=device)

    # 拓展维度以便于广播机制比较
    stress_data = stress_data.unsqueeze(1)  # (num_nodes, 1)
    thresholds_tensor = thresholds_tensor.unsqueeze(0)  # (1, num_thresholds)

    # 比较每个节点是否超过阈值
    greater_than_threshold = stress_data > thresholds_tensor  # (num_nodes, num_thresholds)
    B = greater_than_threshold.sum(dim=0).float()  # (num_thresholds,)

    # 加权求得分
    stress_score = torch.sum(B * ratios_tensor)

    return stress_score


def compute_danger_ranking(y_pred, case_ids, stress_mean=None, stress_std=None):
    """
    计算所有样本的危险程度分数并排序
    """
    if stress_mean is None:
        stress_mean = 0.0
    if stress_std is None:
        stress_std = 1.0

    num_samples = y_pred.shape[0]
    danger_scores = []

    print(f"开始计算 {num_samples} 个样本的危险程度分数...")

    for i in range(num_samples):
        # 计算每个样本的危险分数
        stress_data = torch.tensor(y_pred[i], dtype=torch.float32)
        score = compute_stress_feature(stress_data, stress_mean=stress_mean, stress_std=stress_std)
        danger_scores.append(score.item())

        if (i + 1) % 50 == 0:  # 每50个样本显示一次进度
            print(f"已处理 {i + 1}/{num_samples} 个样本")

    # 转换为numpy数组
    danger_scores = np.array(danger_scores)

    # 创建排序索引（从高到低，分数越高越危险）
    sorted_indices = np.argsort(danger_scores)[::-1]

    # 构建排序结果
    ranking_results = {
        'danger_scores': danger_scores,
        'sorted_indices': sorted_indices,
        'sorted_scores': danger_scores[sorted_indices],
        'sample_rankings': np.arange(1, num_samples + 1)[sorted_indices],  # 排名（1为最危险）
        'case_ids': case_ids,  # 工况ID数组
        'sorted_case_ids': case_ids[sorted_indices]  # 排序后的工况ID
    }

    print(f"危险程度计算完成！")
    print(f"最高危险分数: {np.max(danger_scores):.4f}")
    print(f"最低危险分数: {np.min(danger_scores):.4f}")
    print(f"平均危险分数: {np.mean(danger_scores):.4f}")

    return ranking_results


def compute_correlation_coefficient(predictions, prior_rank):
    """
    计算相关系数
    注意: predictions 和 ground_truths 已经是反归一化的，所以 stress_std=1, stress_mean=0
    """

    pred_scores = []
    for lc in range(len(predictions)):
        temp_pred_scores = torch.tensor(predictions[lc], dtype=torch.float32)
        temp_pred_scores = compute_stress_feature(temp_pred_scores, stress_std=1, stress_mean=0)
        pred_scores.append(temp_pred_scores)

    pred_scores_tensor = torch.stack(pred_scores)

    # 计算截面级排序损失
    _, pred_sort_indices = torch.sort(pred_scores_tensor, descending=False)
    pred_ranks = torch.argsort(pred_sort_indices) + 1

    corr, _ = spearmanr(pred_ranks.cpu().numpy(), prior_rank)
    print(f"相关系数: {corr:.4f}")

    return corr, pred_ranks, prior_rank


def predict_stress(model, data_path, device, save_path, prior_rank, modes, width):
    """
    使用训练好的模型进行应力场预测

    参数:
        model: 训练好的模型
        data_path: 新数据文件路径
        device: 计算设备
        save_path: 结果保存路径
    """
    print("开始加载新数据...")

    # 加载新数据
    Data = sio.loadmat(data_path)
    dataX = torch.tensor(Data['force'].astype(np.float32))
    dataY = torch.tensor(Data['stress'].astype(np.float32))  # 真实值（如果有的话）

    num = dataX.shape[0]
    print(f"数据样本数: {num}")

    # 生成工况ID
    case_ids = np.arange(201, 201 + num)
    print(f"工况ID范围: {case_ids[0]}-{case_ids[-1]}")

    # 数据归一化（使用新数据的归一化，但假设与训练类似；实际中可能需要加载训练时的normalizer）
    print("正在进行数据归一化...")
    norm_x = RangeNormalizer(dataX)
    x_norm = norm_x.encode(dataX).to(device)

    norm_y = RangeNormalizer(dataY)  # 用于反归一化
    # 注意：实际中应加载训练时的norm_y参数，这里假设新数据类似

    print("开始进行应力场预测...")

    # 预测（批量处理）
    batch_size = 1  # 可调整
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x_norm, torch.zeros_like(dataY)),
                                              batch_size=batch_size, shuffle=False)

    y_pred = []
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            out = model(x)
            out_denorm = norm_y.decode(out.view(batch_size, -1).cpu())
            y_pred.append(out_denorm.numpy())

    y_pred = np.concatenate(y_pred, axis=0)
    print(f"预测结果: {y_pred}")

    print("预测完成！")

    # 计算危险程度排序
    print("开始计算危险程度排序...")
    ranking_results = compute_danger_ranking(y_pred, case_ids, stress_mean=0.0, stress_std=1.0)

    # 显示排序结果
    print("\n=== 危险程度排序（前10个最危险的工况）===")
    for i in range(min(10, len(ranking_results['sorted_indices']))):
        case_id = ranking_results['sorted_case_ids'][i]
        score = ranking_results['sorted_scores'][i]
        print(f"排名 {i + 1}: 工况ID {case_id}, 危险分数: {score:.4f}")

    # 如果有真实值，计算相关系数
    if dataY is not None:
        ground_truths = dataY.cpu().numpy()
        print("开始计算预测排序与真实排序的相关系数...")
        corr, pred_ranks, true_ranks = compute_correlation_coefficient(y_pred, prior_rank)
        print(f"{'-' * 50}")
        mse = np.mean((pred_ranks.cpu().numpy() - true_ranks) ** 2)
        print(f"MSE: {mse:.4f}")
        print(f"相关系数: {corr:.4f}")
        print(f"{'-' * 50}")

        # 可以保存或进一步处理 corr, pred_ranks, true_ranks
    else:
        print("数据中无真实应力值，无法计算相关系数。")
        corr = None
        pred_ranks = None
        true_ranks = None

    # 保存结果
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # 保存预测结果
    prediction_results = {
        'y_pred': y_pred,  # 预测的应力场
        'case_ids': case_ids,  # 工况ID
        'danger_scores': ranking_results['danger_scores'],  # 危险分数
        'sorted_indices': ranking_results['sorted_indices'],  # 排序索引
        'sorted_scores': ranking_results['sorted_scores'],  # 排序后的分数
        'sorted_case_ids': ranking_results['sorted_case_ids']  # 排序后的工况ID
    }

    # 保存为.mat文件
    sio.savemat(save_path + 'prediction_results.mat', mdict=prediction_results)

    # 保存为CSV文件
    ranking_data = []
    for i, idx in enumerate(ranking_results['sorted_indices']):
        case_id = ranking_results['sorted_case_ids'][i]
        ranking_data.append({
            'case_id': case_id,
            'original_index': idx,
            'ranking': i + 1,
            'danger_score': ranking_results['sorted_scores'][i],
            'max_stress': np.max(y_pred[idx]),
            'mean_stress': np.mean(y_pred[idx])
        })

    ranking_df = pd.DataFrame(ranking_data)
    ranking_df.to_csv(save_path + 'danger_ranking.csv', index=False, sep=',')

    print(f"预测结果已保存到: {save_path}")
    print(f"- 预测数据: {save_path}prediction_results.mat")
    print(f"- 危险程度排序: {save_path}danger_ranking.csv")

    return y_pred, ranking_results, pred_ranks, true_ranks


def main():
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 设置路径和参数（从main.py中提取）
    modes = 128  # 示例，从args
    width = 64
    model_path = "../Results/04.NORM/qianyuan2_e3_1000_07/0/_MeshNO_net_params.pkl"  # 模型权重路径，调整为实际
    data_path = "../Data/05.NORM/DeepONet_dataTransfer_2.mat"  # 新数据路径
    prior_path = r"D:\第五篇论文代码环境\论文实验\case 3 3D Fuselage 10分辨率\Data\01.GC-FNO\先验知识框架结果\ZJS_10.csv"  # 先验数据路径
    save_path = "../Results/04.NORM/"  # 预测结果保存路径

    # 加载先验知识
    prior_data = pd.read_csv(prior_path)
    prior_rank = prior_data['last_rank_ind'].values.astype(int)

    # 加载模型
    model = load_model(model_path, modes, width, data_path, device)

    # 进行预测
    y_pred, ranking_results, pred_ranks, true_ranks = predict_stress(model, data_path, device, save_path, prior_rank,
                                                                     modes, width)
    # 假设 pred_ranks 和 prior_rank 已定义
    MSE_visulization = (pred_ranks.cpu().numpy() - prior_rank) ** 2

    df_mse = pd.DataFrame(MSE_visulization, columns=['MSE'])
    df_mse.to_csv(save_path + 'MSE_visulization_10.csv', index=False)

    print("\n预测任务完成！")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
POD-DeepONet模型预测脚本
使用训练好的模型对新的160个工况进行应力场预测和危险程度排序
"""

import os
import torch
import deepxde as dde
import numpy as np
import scipy.io as sio
import pandas as pd
from utilities3 import UnitGaussianNormalizer
from scipy.stats import spearmanr


def load_model(model_path, device):
    """
    加载训练好的POD-DeepONet模型
    """
    print(f"正在加载模型: {model_path}")

    # 加载模型权重和参数
    checkpoint = torch.load(model_path, map_location=device)

    # 提取模型信息
    model_info = {
        'n_t': checkpoint['n_t'],
        'num_nodes': checkpoint['num_nodes'],
        'network_config': checkpoint['network_config'],
        'norm_y_mean': checkpoint['norm_y_mean'],
        'norm_y_std': checkpoint['norm_y_std'],
        'norm_x_mean': checkpoint['norm_x_mean'],
        'norm_x_std': checkpoint['norm_x_std'],
        'norm_o_mean': checkpoint['norm_o_mean'],
        'norm_o_std': checkpoint['norm_o_std'],
        'pod_basis': checkpoint['pod_basis']
    }

    # 重建网络结构
    net = dde.nn.pytorch.deeponet.PODDeepONet(
        model_info['pod_basis'],
        model_info['network_config']['branch_layers'],
        model_info['network_config']['activation'],
        model_info['network_config']['initializer']
    )

    # 加载权重
    net.load_state_dict(checkpoint['model_state_dict'])
    net.to(device)
    net.eval()

    # 创建真实的训练数据（使用部分真实数据来初始化normalizer）
    Data = sio.loadmat("../Data/DeepONet_dataTransfer.mat")  # 使用真实数据路径
    dataX = torch.tensor(Data['force'].astype(np.float32))
    dataY = torch.tensor(Data['stress'].astype(np.float32))
    dataO = torch.tensor(Data['nodes'].astype(np.float32))

    # 均匀采样800个点作为数据输入
    num_features = dataX.shape[1]
    indices = np.linspace(0, num_features - 1, 800, dtype=int)
    dataX = dataX[:, indices]
    dataY = dataY[:, indices]
    dataO = dataO[indices,]

    num = dataX.shape[0]
    ntrain = int(0.7 * num)

    # 创建normalizers并设置保存的mean和std
    # 初始化以获取结构，然后覆盖mean和std
    norm_x = UnitGaussianNormalizer(dataX[:ntrain])
    norm_x.mean = model_info['norm_x_mean']
    norm_x.std = model_info['norm_x_std']

    norm_y = UnitGaussianNormalizer(dataY[:ntrain])
    norm_y.mean = model_info['norm_y_mean']
    norm_y.std = model_info['norm_y_std']

    norm_o = UnitGaussianNormalizer(dataO)
    norm_o.mean = model_info['norm_o_mean']
    norm_o.std = model_info['norm_o_std']

    # 准备dummy数据用于创建Model
    x_train = norm_x.encode(dataX[:ntrain]).cpu().numpy()
    y_train = norm_y.encode(dataY[:ntrain]).cpu().numpy()
    O_input = norm_o.encode(dataO).cpu().numpy()

    x_train_tuple = (x_train, O_input)
    x_test_tuple = (x_train[:10], O_input)  # 少量测试数据

    data = dde.data.TripleCartesianProd(
        X_train=x_train_tuple,
        y_train=y_train,
        X_test=x_test_tuple,
        y_test=y_train[:10]
    )

    # 创建并编译模型
    model = dde.Model(data, net)
    model.compile("adam", lr=0.001, metrics=["l2 relative error"])

    print("模型加载完成！")
    return model, norm_x, norm_y, norm_o, model_info


def compute_stress_feature(stress_data, thresholds=[600, 500, 400, 300, 200, 150, 100, 40],
                           ratios=[0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1], stress_mean=0.0, stress_std=1.0):
    """
    计算应力特征分数
    """
    # 确保输入是1D数组
    stress_data = stress_data.flatten()
    stress_data = stress_data * stress_std + stress_mean  # 反标准化（如果需要）

    num_nodes = stress_data.shape[0]

    # 将阈值和比例转换为张量，与stress_data相同设备
    device = torch.device('cpu')  # 默认cpu
    thresholds_tensor = torch.tensor(thresholds, dtype=torch.float32, device=device)
    ratios_tensor = torch.tensor(ratios, dtype=torch.float32, device=device)

    # 拓展维度以便于广播机制比较
    stress_data = torch.tensor(stress_data, device=device).unsqueeze(1)  # (num_nodes,1)
    thresholds_tensor = thresholds_tensor.unsqueeze(0)  # (1, num_thresholds)

    # 比较每个节点是否超过阈值
    greater_than_threshold = stress_data > thresholds_tensor  # (num_nodes, num_thresholds)
    B = greater_than_threshold.sum(dim=0).float()  # (num_thresholds,)

    # 加权求得分
    stress_score = torch.sum(B * ratios_tensor)

    return stress_score


def compute_danger_ranking(y_pred, case_ids, stress_mean=0.0, stress_std=1.0):
    """
    计算所有样本的危险程度分数并排序
    """
    num_samples = y_pred.shape[0]
    danger_scores = []

    print(f"开始计算 {num_samples} 个样本的危险程度分数...")

    for i in range(num_samples):
        # 计算每个样本的危险分数
        stress_data = y_pred[i]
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
    true_scores = []
    for lc in range(len(predictions)):
        temp_pred_scores = torch.tensor(predictions[lc], dtype=torch.float32)
        # temp_true_scores = torch.tensor(ground_truths[lc], dtype=torch.float32)

        temp_pred_scores = compute_stress_feature(temp_pred_scores, stress_std=1, stress_mean=0)
        # temp_true_scores = compute_stress_feature(temp_true_scores, stress_std=1, stress_mean=0)

        pred_scores.append(temp_pred_scores)
        # true_scores.append(temp_true_scores)

    pred_scores_tensor = torch.stack(pred_scores)
    # true_scores_tensor = torch.stack(true_scores)

    # 计算截面级排序损失
    _, pred_sort_indices = torch.sort(pred_scores_tensor, descending=False)
    pred_ranks = torch.argsort(pred_sort_indices) + 1

    # _, true_sort_indices = torch.sort(true_scores_tensor, descending=False)
    # true_ranks = torch.argsort(true_sort_indices) + 1

    corr, _ = spearmanr(pred_ranks.numpy(), prior_rank)
    print(f"相关系数: {corr:.4f}")

    return corr, pred_ranks, prior_rank


def predict_stress(model, norm_x, norm_y, norm_o, model_info, data_path, device, save_path, prior_rank):
    """
    使用训练好的模型进行应力场预测

    参数:
        model: 训练好的模型
        norm_x, norm_y, norm_o: 归一化器
        model_info: 模型信息
        data_path: 新数据文件路径
        device: 计算设备
        save_path: 结果保存路径
    """
    print("开始加载新数据...")

    # 加载新数据
    Data = sio.loadmat(data_path)
    dataX = torch.tensor(Data['force'].astype(np.float32))
    dataO = torch.tensor(Data['nodes'].astype(np.float32))

    # 均匀采样800个点作为数据输入
    num_features = dataX.shape[1]
    indices = np.linspace(0, num_features - 1, 800, dtype=int)
    dataX = dataX[:, indices]
    dataO = dataO[indices,]

    # 如果有stress，加载；否则忽略
    dataY = torch.tensor(Data['stress'].astype(np.float32)) if 'stress' in Data else None

    num = dataX.shape[0]
    print(f"数据样本数: {num}")

    # 生成工况ID
    case_ids = np.arange(201, 201 + num)
    print(f"工况ID范围: {case_ids[0]}-{case_ids[-1]}")

    # 数据归一化（使用训练时的归一化参数）
    print("正在进行数据归一化...")

    norm_x = UnitGaussianNormalizer(dataX)
    x_norm = norm_x.encode(dataX).cpu().numpy()

    norm_o = UnitGaussianNormalizer(dataO)
    O_input = norm_o.encode(dataO).cpu().numpy()

    # 准备预测数据
    x_pred = (x_norm, O_input)

    print("开始进行应力场预测...")

    # 预测（归一化）
    y_pred_norm = model.predict(x_pred).astype(np.float32)

    # 反归一化
    y_pred_denorm = norm_y.decode(torch.from_numpy(y_pred_norm).to(device=device)).cpu().numpy()

    print("预测完成！")

    # 计算危险程度排序
    print("开始计算危险程度排序...")
    ranking_results = compute_danger_ranking(y_pred_denorm, case_ids, stress_mean=0.0, stress_std=1.0)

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
        corr, pred_ranks, true_ranks = compute_correlation_coefficient(y_pred_denorm, prior_rank)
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
        'y_pred': y_pred_denorm,  # 预测的应力场
        'case_ids': case_ids,  # 工况ID
        'danger_scores': ranking_results['danger_scores'],  # 危险分数
        'sorted_indices': ranking_results['sorted_indices'],  # 排序索引
        'sorted_scores': ranking_results['sorted_scores'],  # 排序后的分数
        'sorted_case_ids': ranking_results['sorted_case_ids']  # 排序后的工况ID
    }
    if corr is not None:
        prediction_results['correlation_coefficient'] = corr
        prediction_results['pred_ranks'] = pred_ranks.numpy()
        prediction_results['true_ranks'] = true_ranks

    # 保存为.mat文件
    sio.savemat(save_path + 'pod_prediction_results.mat', mdict=prediction_results)

    # 保存为CSV文件
    ranking_data = []
    for i, idx in enumerate(ranking_results['sorted_indices']):
        case_id = ranking_results['sorted_case_ids'][i]
        ranking_data.append({
            'case_id': case_id,
            'original_index': idx,
            'ranking': i + 1,
            'danger_score': ranking_results['sorted_scores'][i],
            'max_stress': np.max(y_pred_denorm[idx]),
            'mean_stress': np.mean(y_pred_denorm[idx])
        })

    ranking_df = pd.DataFrame(ranking_data)
    ranking_df.to_csv(save_path + 'pod_danger_ranking.csv', index=False, sep=',')

    print(f"预测结果已保存到: {save_path}")
    print(f"- 预测数据: {save_path}pod_prediction_results.mat")
    print(f"- 危险程度排序: {save_path}pod_danger_ranking.csv")

    return y_pred_denorm, ranking_results, pred_ranks, true_ranks


def main():
    """主函数"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 设置路径
    model_path = "../Results/03.POD-DeepONet/_vane07/4/model_weights.pth"  # 模型权重路径
    data_path = "../Data/DeepONet_dataTransfer_2.mat"  # 新数据路径
    prior_path = r"D:\第五篇论文代码环境\数据集建立\先验知识框架结果\JY_7.csv"  # 先验数据路径
    save_path = "../Results/03.POD-DeepONet/"  # 预测结果保存路径

    # 加载先验知识
    prior_data = pd.read_csv(prior_path)
    prior_rank = prior_data['last_rank_ind'].values.astype(int)

    # 加载模型
    model, norm_x, norm_y, norm_o, model_info = load_model(model_path, device)

    # 进行预测
    y_pred, ranking_results, pred_ranks, true_ranks = predict_stress(model, norm_x, norm_y, norm_o, model_info, data_path, device, save_path, prior_rank)

    # 假设 pred_ranks 和 prior_rank 已定义
    MSE_visulization = (pred_ranks.cpu().numpy() - prior_rank) ** 2

    df_mse = pd.DataFrame(MSE_visulization, columns=['MSE'])
    df_mse.to_csv(save_path + 'MSE_visulization_7.csv', index=False)

    print("\n预测任务完成！")


if __name__ == "__main__":
    main()
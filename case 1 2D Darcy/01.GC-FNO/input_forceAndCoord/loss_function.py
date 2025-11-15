import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr


def compute_stress_feature_grid(stress_data, thresholds=[600, 500, 400, 300, 200, 150, 100, 40],
                           ratios=[0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1],
                           stress_mean=None, stress_std=None, temperature=0.1):
    """
    借鉴 Matlab 代码计算应力特征分数（软化版本，支持梯度传播）
    输入:
        stress_data: (num_nodes,) 或 (num_nodes,1) - 一个工况的节点应力值（忽略 load_id）
        temperature: float - 软化参数，越小越接近硬阈值（默认0.1）
    输出:
        stress_score: Tensor (scalar) - 该工况的危险分数（带 grad_fn）
    """
    # 确保输入是1D Tensor
    stress_data = stress_data.flatten().to(torch.float32)

    # 转换为 Tensor（如果传入的是 scalar）
    stress_mean = torch.tensor(stress_mean, dtype=torch.float32, device=stress_data.device)
    stress_std = torch.tensor(stress_std, dtype=torch.float32, device=stress_data.device)

    # 反标准化（原代码中是 * std + mean，注释说“标准化”但实际是反标准化）
    stress_data = stress_data * stress_std + stress_mean

    # 将阈值和比例转换为 Tensor，与 stress_data 相同设备
    device = stress_data.device
    thresholds_tensor = torch.tensor(thresholds, dtype=torch.float32, device=device)
    ratios_tensor = torch.tensor(ratios, dtype=torch.float32, device=device)

    # 拓展维度以便广播
    stress_data = stress_data.unsqueeze(1)  # (num_nodes, 1)
    thresholds_tensor = thresholds_tensor.unsqueeze(0)  # (1, num_thresholds)

    # 软比较：用 sigmoid 近似 > 操作
    # (stress_data - thresholds_tensor) > 0 等价于 stress_data > thresholds_tensor
    soft_greater = torch.sigmoid(
        (stress_data - thresholds_tensor) / temperature)  # (num_nodes, num_thresholds), 值在 [0,1]

    # 软计数：sum over nodes (dim=0)
    B = soft_greater.sum(dim=0)  # (num_thresholds,) 已经是 float

    # 加权求和
    stress_score = torch.sum(B * ratios_tensor)  # scalar Tensor

    return stress_score

def compute_stress_feature(stress_data, thresholds=[0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1],
                           ratios=[0.8, 0.7, 0.5, 0.3, 0.2, 0.1, 0.1, 0.1], stress_mean=None, stress_std=None):
    """
    借鉴 Matlab 代码计算应力特征分数
    输入:
        stress_data: (num_nodes,) 或 (num_nodes,1) - 一个工况的节点应力值（忽略 load_id）
    输出:
        stress_score: float - 该工况的危险分数
    """
    # 确保输入是1D数组
    stress_data = stress_data.flatten()
    stress_data = stress_data * stress_std + stress_mean  # 标准化
    # print(f'预测应力：{stress_data}')

    num_nodes = stress_data.shape[0]

    # 将阈值和比例转换为张量，与stress_data相同设备
    device = stress_data.device
    thresholds_tensor = torch.tensor(thresholds, dtype=torch.float32, device=device)
    ratios_tensor = torch.tensor(ratios, dtype=torch.float32, device=device)

    # 拓展维度以便于广播机制比较
    stress_data = stress_data.unsqueeze(1)  # (1, num_thresholds)
    thresholds_tensor = thresholds_tensor.unsqueeze(0)  # (1, num_thresholds)

    # 比较每个节点是否超过阈值
    greater_than_threshold = stress_data > thresholds_tensor  # (num_nodes, num_thresholds)
    B = greater_than_threshold.sum(dim=0).float()  # (num_thresholds,)

    # 加权求得分
    stress_score = torch.sum(B * ratios_tensor)

    return stress_score


def multi_task_loss(total_stress_loss, scores, num_sections=7, num_load_cases=160, rank_prior=None, lambda_rank=0.5, device=torch.device('cpu')):
    """
    多任务损失函数
    输入:
        num_sections: int - 截面数 (7)
        num_load_cases: int - 每截面工况数 (160)
        rank_prior: dict {sec_id: (160,) 先验 rank_scores} - 先验排序分数
        lambda_rank: float - 排序损失权重
    输出:
        total_loss: float - 加权总损失
        l_stress: float - 平均节点级损失
        l_rank_avg: float - 平均截面级排序损失
    """
    # 将 stress_loss 转换为 PyTorch 张量
    if not isinstance(total_stress_loss, torch.Tensor):
        stress_loss = torch.tensor(total_stress_loss, dtype=torch.float32, device=device,  requires_grad=True)

    # 将 scores 列表转换为 PyTorch 张量
    scores_tensor = torch.tensor(scores, dtype=torch.float32, device=device)

    # 重塑分数为(num_sections, num_load_cases)
    scores_2d = scores_tensor.view(num_sections, num_load_cases)

    l_rank_total = torch.tensor(0.0, device=device)

    for sec_id in range(num_sections):
        pred_scores = scores_2d[sec_id]  # (num_load_cases,)
        prior_scores = torch.tensor(rank_prior[sec_id], dtype=torch.float32, device=device)

        # 去中心化
        pred_centered = pred_scores - pred_scores.mean()
        prior_centered = prior_scores - prior_scores.mean()

        # Spearman/Pearson 相关
        numerator = torch.sum(pred_centered * prior_centered)
        denominator = torch.sqrt(torch.sum(pred_centered ** 2) * torch.sum(prior_centered ** 2) + 1e-8)
        corr = numerator / denominator

        l_rank = 1.0 - corr  # 相关性越高，损失越小
        l_rank_total += l_rank

    l_rank_avg = l_rank_total / num_sections

    # 加权总损失
    total_loss = total_stress_loss + lambda_rank * l_rank_avg

    return total_loss, l_rank_avg


def compute_multi_task_loss_for_batch(batch_preds, batch_targets, indices,
                                      rank_prior, config):
    """
    为批次计算多任务损失（不带梯度，仅用于记录）

    输入:
        batch_preds: (batch_size, num_nodes, 1) - 预测（CPU）
        batch_targets: (batch_size, num_nodes, 1) - 真实值（CPU）
        indices: list - 样本的截面ID
        rank_prior: dict - 先验排序
        config: 配置对象
    """
    # 应力损失
    stress_loss = F.mse_loss(batch_preds, batch_targets).item()

    # 排序损失
    # 按截面分组
    section_preds = {}
    for i, sec_id in enumerate(indices):
        if sec_id not in section_preds:
            section_preds[sec_id] = []

        # 计算分数
        pred_np = batch_preds[i].squeeze(-1).numpy()
        score = compute_stress_feature(pred_np)
        section_preds[sec_id].append(score)

    # 计算Spearman相关
    rank_loss_sum = 0.0
    num_sections = 0

    for sec_id, pred_scores in section_preds.items():
        if len(pred_scores) < 2:
            continue

        pred_scores = np.array(pred_scores)
        prior_scores = rank_prior[sec_id][:len(pred_scores)]

        pred_ranks = np.argsort(pred_scores)
        prior_ranks = np.argsort(prior_scores)

        corr, _ = spearmanr(pred_ranks, prior_ranks)
        if not np.isnan(corr):
            rank_loss_sum += (1 - corr)
            num_sections += 1

    rank_loss = rank_loss_sum / max(num_sections, 1)

    # 总损失
    total_loss = stress_loss + config.lambda_rank * rank_loss

    return total_loss, stress_loss, rank_loss


def Rank_loss(sec_batch_scores, rank_prior=None):
    """
    计算基于Spearman相关系数的排序损失。
    sec_batch_scores: 每个载荷工况的分数列表或数组。
    rank_prior: 先验位次，可以是数组或字典 {sec_id: array}。
    返回: 1 - spearman_corr
    """
    scores_tensor = torch.tensor(sec_batch_scores, dtype=torch.float32, device=torch.device('cpu'))
    # 如果rank_prior是字典，提取值（假设只有一个键）
    if isinstance(rank_prior, dict):
        rank_prior = next(iter(rank_prior.values()))

    rank_prior_tensor = torch.tensor(rank_prior, dtype=torch.float32, device=torch.device('cpu'))

    # 计算截面级排序损失
    _, sort_indices = torch.sort(scores_tensor, descending=False)  # 降序排序索引
    pred_ranks = torch.argsort(sort_indices)+1

    corr, _ = spearmanr(pred_ranks.numpy(), rank_prior_tensor.numpy())

    return corr
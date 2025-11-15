"""
------------------------------------------------------------------------------
版本说明：在这版程序中，只使用坐标数据与截面内力数据，不使用应力数据，更加贴合神经算子的结构规则
损失函数使用的是应力损失
-------------------------------------------------------------------------------
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
from class_and_def_FandC import GNNEncoder, GlobalPooling, ForceFusion, GeometryEncoder, ConditionalFNO1d, \
    GridToPointDecoder, StressProjection, ContextAggregator, AdaptiveGridEncoder2D
from loss_function import compute_stress_feature, multi_task_loss, Rank_loss, compute_stress_feature_grid
import glob # 用于读取多个文件
import os # 用于文件路径拼接
import pandas as pd # 用于读取csv文件
from scipy.linalg import svd # 用于主轴对齐
from scipy.stats import spearmanr    # 用于计算相关系数

import torch.nn.functional as F # 用于激活函数
import matplotlib.pyplot as plt # 用于绘图
import seaborn as sns # 用于绘图
import random
torch.cuda.empty_cache()
# ==================== 阶段一：数据预处理与标准化 ====================
# 数据集路径
filePath_StressNode = r"C:\Users\Lenovo\Desktop\论文实验\case 4 民航飞机\机翼实验\Data\01.GC-FNO\stress_and_coord"
filePath_Force = r"C:\Users\Lenovo\Desktop\论文实验\case 4 民航飞机\机翼实验\Data\01.GC-FNO\force"

# 读取目录下所有csv文件
StressNode_files = glob.glob(os.path.join(filePath_StressNode, "JY_*_processed.csv"))
Force_files = glob.glob(os.path.join(filePath_Force, "JY_*.csv"))

# 按文件名排序
StressNode_files.sort()
Force_files.sort()

# 存储数据
num_sections = len(Force_files)  # 截面数量
nodes_per_section = []  # 节点数量
num_load_cases = 160  # 存储工况数据
sections_data = {}  # 存储截面数据
for sec_id, (stress_file, force_file) in enumerate(zip(StressNode_files, Force_files)):  # enumerate(zip(*))返回二元数组(index, pair)
    # 读取节点数据
    nodes = pd.read_csv(stress_file, header=None)
    # nodes_per_section.append(nodes.shape[0] / num_load_cases)
    # 读取内力数据
    forces = pd.read_csv(force_file)

    # 存储数据
    sections_dict = {
        'nodes': [],  # 节点坐标
        'stresses': [],  # 应力数据
        'internal_forces': [],  # 内力数据
        'load_ids': [],  # 荷载工况标识
        'sex_id': []
    }

    for lc in range(num_load_cases):
        # 索引工况下的应力与坐标数据
        load_case_id = 200 + lc + 1 # 工况ID
        # print(load_case_id)
        coor_lc = nodes.loc[nodes.iloc[:, 0] == load_case_id, 2:5] # 坐标,iloc不支持布尔索引,
        stress_lc = nodes.loc[nodes.iloc[:, 0] == load_case_id, 1]   # 应力
        force_lc = forces.loc[forces.iloc[:, 0] == load_case_id, :]    # 内力,有表头无法数字索引
        force_lc = force_lc.iloc[:, 1:]  # 内力数据

        # 存储数据
        sections_dict['nodes'].append(coor_lc.values)
        sections_dict['stresses'].append(stress_lc.values)
        sections_dict['internal_forces'].append(force_lc.values)
        sections_dict['load_ids'].append(load_case_id)
    nodes_per_section.append(coor_lc.shape[0])  # 每个截面的节点数
    sections_data[sec_id] = sections_dict

for sec_id, data in sections_data.items():
    print(f"截面 {sec_id}: {nodes_per_section[sec_id]} 个节点, {len(data['load_ids'])} 个工况")


# 坐标系统标准化：每个截面计算形心并使用SVD对齐主轴
def standardize_coordinates(nodes):
    centroid = np.mean(nodes, axis=0)  # 计算形心
    nodes_centered = nodes - centroid  # 中心化
    U, S, Vt = svd(nodes_centered)  # SVD获取主轴
    rotation = Vt.T  # 旋转矩阵
    nodes_local = nodes_centered @ rotation  # 转换为局部坐标
    return nodes_local

def normalize_coordinates(nodes):
    """节点坐标Min-Max归一化到[0,1]"""
    min_coords = np.min(nodes, axis=0)
    max_coords = np.max(nodes, axis=0)
    nodes_normalized = (nodes - min_coords) / (max_coords - min_coords + 1e-8)
    return nodes_normalized

for sec_id in sections_data:
    for lc in range(num_load_cases):
        sections_data[sec_id]['nodes'][lc] = standardize_coordinates(sections_data[sec_id]['nodes'][lc])
        sections_data[sec_id]['nodes'][lc] = normalize_coordinates(sections_data[sec_id]['nodes'][lc])
print(f"截面坐标标准化完成")


# 数据归一化
# 内力全局标准化
all_forces = np.vstack([data['internal_forces'] for data in sections_data.values()])
force_mean = np.mean(all_forces, axis=0)
force_std = np.std(all_forces, axis=0) + 1e-8
for sec_id in sections_data:
    sections_data[sec_id]['internal_forces'] = (sections_data[sec_id]['internal_forces'] - force_mean) / force_std

print(f"截面内力标准化完成")

# 节点坐标按截面Min-Max归一化到[0,1]
# for sec_id in sections_data:
#     for lc in range(num_load_cases):
#         nodes = sections_data[sec_id]['nodes'][lc]
#         min_coords = np.min(nodes, axis=0)
#         max_coords = np.max(nodes, axis=0)
#         sections_data[sec_id]['nodes'][lc] = (nodes - min_coords) / (max_coords - min_coords + 1e-8)
#
# print(f"截面 节点坐标归一化完成")

# 应力按截面和工况标准化 (mean=0, std=1)
all_stresses = []

for sec_id in sections_data:
    for lc in range(num_load_cases):
        all_stresses.append(sections_data[sec_id]['stresses'][lc])
# 拼接为一个
all_stresses_flat = np.concatenate(all_stresses, axis=0)

# 计算全局均值和标准差
stress_mean = np.mean(all_stresses_flat)
stress_std = np.std(all_stresses_flat) + 1e-8

# 标准化
for sec_id in sections_data:
    for lc in range(num_load_cases):
        stresses = sections_data[sec_id]['stresses'][lc]
        sections_data[sec_id]['stresses'][lc] = (stresses - stress_mean) / stress_std

print(f"截面节点坐标归一化完成")

# 构建数据集：每个样本为 (nodes, stresses_lc, forces_lc, load_id, sec_id)
dataset = []

for sec_id, sec_data in sections_data.items():
    num_cases = len(sec_data['load_ids'])
    for i in range(num_cases):
        sample = (
            sec_data['nodes'][i],          # 节点坐标
            sec_data['stresses'][i],       # 应力
            sec_data['internal_forces'][i],# 内力
            sec_data['load_ids'][i],       # 工况号
            sec_id                         # 截面号
        )
        dataset.append(sample)

# 标准化参数保存，用于预测时标准化
np.savez('normalization_params.npz',
         force_mean=force_mean,
         force_std=force_std,
         stress_mean=stress_mean,
         stress_std=stress_std)

print(f"✓ 标准化参数已保存")
# %%
# ==================== 数据集类定义 ====================
class StressDataset(Dataset):
    """自定义数据集类"""

    def __init__(self, dataset, rank_prior):
        """
        参数:
            dataset: list of tuples (nodes, stresses, forces, load_id, sec_id)
            rank_prior: dict {sec_id: array of prior rank scores}
        """
        self.dataset = dataset
        self.rank_prior = rank_prior

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        nodes, stresses, forces, load_id, sec_id = self.dataset[idx]

        return {
            'nodes': torch.tensor(nodes, dtype=torch.float32),
            'stresses': torch.tensor(stresses, dtype=torch.float32),
            'forces': torch.tensor(forces, dtype=torch.float32),
            'load_id': load_id,
            'sec_id': sec_id
        }

# ==================== 训练配置与循环 ====================
class TrainingConfig:
    """训练超参数配置"""

    def __init__(self):
        self.batch_size = 1  # 由于每个样本节点数不同,使用batch_size=1
        self.num_epochs = 50
        self.learning_rate = 1e-3
        self.weight_decay = 1e-5
        self.lambda_rank = 0.5  # 排序损失权重
        self.feature_dim = 128 # 128
        self.num_sections = 7
        self.num_load_cases = 160
        self.num_grid_points = 256 #256
        self.dropout_rate = 0.3  # 添加dropout率

        # 学习率调度
        self.lr_scheduler_step = 30
        self.lr_scheduler_gamma = 0.5

        # 早停
        self.patience = 15
        self.min_delta = 1e-4

# ==================== 端到端完整模型 ====================
class CompleteStressPredictionModel(nn.Module):
    """整合所有阶段的完整端到端模型"""

    def __init__(self, feature_dim=128, num_sections=7, num_grid_points=256):
        super(CompleteStressPredictionModel, self).__init__()

        # 在关键模块后添加Dropout
        self.dropout = nn.Dropout(0.3)

        # 阶段二: GNN编码器
        self.gnn_encoder = GNNEncoder(feature_dim=feature_dim)

        # 阶段二: 全局池化
        self.global_pooling = GlobalPooling(feature_dim=feature_dim)

        # 阶段二: 内力融合 (使用FiLM方法)
        self.force_fusion = ForceFusion(feature_dim=feature_dim, method='film')

        # 阶段二: 纯几何编码器 (用于上下文聚合)
        self.geom_encoder = GeometryEncoder(feature_dim=feature_dim)

        # 阶段三: 上下文聚合器 (需要在训练前初始化参考截面)
        self.context_aggregator = None  # 训练前单独初始化

        # 阶段四: 规则网格编码器
        self.grid_encoder = AdaptiveGridEncoder2D(
            feature_dim=feature_dim,
            num_grid_points=num_grid_points
        )

        # 阶段四: 条件化FNO
        self.conditional_fno = ConditionalFNO1d(
            modes=64,
            width=feature_dim,
            condition_dim=feature_dim,
            input_dim=feature_dim,
            output_dim=feature_dim
        )

        # 阶段六: 解码器
        self.grid_to_point_decoder = GridToPointDecoder(feature_dim=feature_dim)

        # 阶段六: 应力投影器
        self.stress_projector = StressProjection(feature_dim=feature_dim)

    def forward(self, nodes, forces):
        """
        完整前向传播流程

        参数:
            nodes: (num_nodes, 3) - 节点坐标
            stresses: (num_nodes,) - 应力值 (用于编码)
            forces: (1, 8) - 内力向量

        返回:
            predicted_stress: (num_points, 1) - 预测应力
        """
        # 1. GNN编码: 节点特征提取
        per_node_feats = self.gnn_encoder(nodes)  # (1, feature_dim, num_nodes)

        # 2. 全局池化
        h_global = self.global_pooling(per_node_feats)  # (1, feature_dim)

        # 3. 内力融合
        h_fused, h_force = self.force_fusion(h_global, forces)  # (1, feature_dim)

        # 4. 融合特征到节点级
        h_fusion_perNode = per_node_feats + h_force.unsqueeze(-1)  # (1, feature_dim, num_nodes)
        h_fusion_perNode = self.dropout(h_fusion_perNode)  # 新增防止过拟合

        # 5. 获取纯几何编码 (用于上下文)
        # h_geom = self.geom_encoder(nodes.cpu().numpy())  # (1, feature_dim)
        h_geom = self.geom_encoder(nodes)  # (1, feature_dim)

        # 6. 上下文聚合
        if self.context_aggregator is not None:
            context_vector, _ = self.context_aggregator(h_geom)  # (1, feature_dim)
        else:
            context_vector = h_geom  # fallback

        # 7. 准备规则网格编码输入
        feats = h_fusion_perNode.squeeze(0).transpose(0, 1)  # (num_nodes, feature_dim)

        # 8. 规则网格编码
        grid_features, grid_coords = self.grid_encoder.forward_single(
            feats, nodes
        )  # (num_grid_points, feature_dim), (num_grid_points, 3)

        # 9. 准备FNO输入
        grid_features_for_fno = grid_features.unsqueeze(0)  # (1, num_grid_points, feature_dim)

        # 10. 条件化FNO处理
        grid_features_processed = self.conditional_fno(
            grid_features_for_fno, context_vector
        )  # (1, num_grid_points, feature_dim)

        grid_features_processed = self.dropout(grid_features_processed)  # 新增防止过拟合

        # 11. 解码到原始点云
        point_features_decoded, _ = self.grid_to_point_decoder(
            grid_features_processed,
            grid_coords,
            nodes,
            original_point_features=h_fusion_perNode
        )  # (num_points, feature_dim)

        # 12. 投影到应力值
        predicted_stress = self.stress_projector(point_features_decoded)  # (num_points, 1)

        return predicted_stress





def initialize_context_aggregator(model, dataset, device):
    """
    初始化上下文聚合器的参考截面数据库
    需要在训练前运行一次
    """
    print("初始化上下文聚合器参考截面...")

    geom_encodings = {}
    model.eval()

    with torch.no_grad():
        # 为每个截面计算几何编码
        for sample in dataset:
            nodes = sample['nodes'].numpy()
            sec_id = sample['sec_id']

            if sec_id not in geom_encodings:
                h_geom = model.geom_encoder(nodes)
                geom_encodings[sec_id] = h_geom

    # 构建参考列表
    ref_h_geoms_list = [geom_encodings[sec_id] for sec_id in range(config.num_sections)]

    # 初始化上下文聚合器
    model.context_aggregator = ContextAggregator(feature_dim=config.feature_dim, ref_h_geoms_list=ref_h_geoms_list).to(device)
    # model.context_aggregator.ref_h_geoms = nn.Parameter(torch.stack(ref_h_geoms_list))
    model.context_aggregator = model.context_aggregator.to(device)

    model.train()
    print(f"上下文聚合器初始化完成: {len(ref_h_geoms_list)} 个参考截面")

    return ref_h_geoms_list  # 返回这个列表供后续使用


def train_one_epoch(model, dataloader, optimizer, criterion, rank_prior, config, device):
    """单个epoch训练"""
    model.train()

    total_loss = 0.0
    total_stress_loss = 0.0
    total_rank_loss = 0.0

    # 计算每个批次的排序分数
    sec_batch_scores = []
    current_sec_id = None

    progress_bar = tqdm(dataloader, desc="Training")

    for batch_idx, batch in enumerate(progress_bar):
        # print(f'{batch_idx}')
        # 数据移到设备
        nodes = batch['nodes'].squeeze(0).to(device)  # (num_nodes, 3)
        stresses = batch['stresses'].squeeze(0).to(device)  # (num_nodes,)
        forces = batch['forces'].to(device)  # (1, 8)
        sec_id = batch['sec_id'].item()

        # 前向传播
        try:
            predicted_stress = model(nodes, forces)  # (num_points, 1)
        except Exception as e:
            print(f"前向传播错误: {e}")
            continue

        # 计算损失
        true_stress = stresses.unsqueeze(-1)  # (num_nodes, 1)

        # un_normal_predicted_stress = predicted_stress * stress_std + stress_mean  # 反归一化
        # un_normal_true_stress = true_stress * stress_std + stress_mean  # 反归一化
        # 节点级MSE损失
        loss_stress = criterion(predicted_stress, true_stress)

        # pre_score = compute_stress_feature_grid(predicted_stress, stress_mean=stress_mean, stress_std=stress_std)
        # ture_score = compute_stress_feature_grid(true_stress, stress_mean=stress_mean, stress_std=stress_std)
        # # print("预测评分",pre_score)
        # # print("真实评分", ture_score)
        # loss_stress = criterion(pre_score,ture_score)

        # 这里简化处理:排序损失在批次间累积不太合理
        # 实际应该收集完整截面的所有工况后再计算
        # 为简化,这里只用节点级损失
        loss = loss_stress

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # 记录
        total_loss += loss.item()
        total_stress_loss += loss_stress.item()

        # 更新进度条
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'stress_loss': f'{total_stress_loss:.4f}'
        })

        # 计算排序分数
        batch_score = compute_stress_feature(predicted_stress, stress_mean=stress_mean,
                                             stress_std=stress_std)  # 缺少应力反归一化
        sec_batch_scores.append(batch_score)
        if ((batch_idx+1) % 160 == 0) and (current_sec_id is not None) and (len(sec_batch_scores) == 160):
            corr = Rank_loss(sec_batch_scores, rank_prior={current_sec_id: rank_prior[current_sec_id]})
            print(f'这个截面的相关系数是{corr}')
            # 重置得分矩阵
            sec_batch_scores = []

        else:
            print(f'这个批次的排序分数是{batch_score},大小为{len(sec_batch_scores)}')

        # 记录当前截面ID
        current_sec_id = sec_id

    avg_loss = total_loss / len(dataloader)
    avg_stress_loss = total_stress_loss / len(dataloader)

    return avg_loss, avg_stress_loss, 0.0  # 返回0作为rank_loss占位


def validate(model, dataloader, criterion, rank_prior, config, device):
    """验证函数"""
    model.eval()

    total_loss = 0.0
    total_stress_loss = 0.0


    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            nodes = batch['nodes'].squeeze(0).to(device)
            stresses = batch['stresses'].squeeze(0).to(device)
            forces = batch['forces'].to(device)

            predicted_stress = model(nodes, forces)
            true_stress = stresses.unsqueeze(-1)

            loss_stress = criterion(predicted_stress, true_stress)
            loss = loss_stress

            total_loss += loss.item()
            total_stress_loss += loss_stress.item()

            unormal_predicted_stress = predicted_stress.detach().cpu().numpy() * stress_std + stress_mean
            unormal_true_stress = true_stress.detach().cpu().numpy() * stress_std + stress_mean

            print(f'应力场实际差异：{np.mean((unormal_predicted_stress - unormal_true_stress) ** 2)}')


    avg_loss = total_loss / len(dataloader)
    avg_stress_loss = total_stress_loss / len(dataloader)

    return avg_loss, avg_stress_loss, 0.0


def train_model(model, train_loader, val_loader, rank_prior, config, device, ref_h_geoms_list):
    """完整训练流程"""

    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config.lr_scheduler_step,
        gamma=config.lr_scheduler_gamma
    )

    # 损失函数
    criterion = nn.MSELoss()

    # 早停机制
    best_val_loss = float('inf')
    patience_counter = 0

    # 训练历史
    history = {
        'train_loss': [],
        'train_stress_loss': [],
        'val_loss': [],
        'val_stress_loss': []
    }

    print("开始训练...")
    print(f"总epochs: {config.num_epochs}, 学习率: {config.learning_rate}")

    for epoch in range(config.num_epochs):
        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch + 1}/{config.num_epochs}")
        print(f"{'=' * 50}")

        # 训练
        train_loss, train_stress_loss, _ = train_one_epoch(
            model, train_loader, optimizer, criterion, rank_prior, config, device
        )

        # 验证
        val_loss, val_stress_loss, _ = validate(
            model, val_loader, criterion, rank_prior, config, device
        )

        # 学习率调整
        scheduler.step()

        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_stress_loss'].append(train_stress_loss)
        history['val_loss'].append(val_loss)
        history['val_stress_loss'].append(val_stress_loss)

        # 打印统计
        print(f"\n训练损失: {train_loss:.6f} (应力: {train_stress_loss:.6f})")
        print(f"验证损失: {val_loss:.6f} (应力: {val_stress_loss:.6f})")
        print(f"当前学习率: {scheduler.get_last_lr()[0]:.6f}")

        # 早停检查
        if val_loss < best_val_loss - config.min_delta:
            best_val_loss = val_loss
            patience_counter = 0
            # 保存最佳模型
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'normalization_params': {  # 新增这部分
                    'force_mean': force_mean,
                    'force_std': force_std,
                    'stress_mean': stress_mean,
                    'stress_std': stress_std
                },
                'ref_h_geoms_list': [geom.cpu() for geom in ref_h_geoms_list]  # 现在可以正确访问
            }, 'best_model.pth')
            print(f"✓ 保存最佳模型 (验证损失: {val_loss:.6f})")
        else:
            # 保存最终模型（包含上下文信息）
            torch.save({
                'model_state_dict': model.state_dict(),
                'normalization_params': {
                    'force_mean': force_mean,
                    'force_std': force_std,
                    'stress_mean': stress_mean,
                    'stress_std': stress_std
                },
                'ref_h_geoms_list': [geom.cpu() for geom in ref_h_geoms_list]  # 现在可以正确访问
            }, 'final_model.pth')
            patience_counter += 1
            print(f"早停计数: {patience_counter}/{config.patience}")

            if patience_counter >= config.patience:
                print("\n早停触发,训练结束!")
                break

    print("\n训练完成!")
    return history

# ==================== 主训练脚本 ====================
if __name__ == "__main__":
    # 配置
    config = TrainingConfig()
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device('cpu')
    print(f"使用设备: {device}")

    # 准备数据 (使用你已有的dataset和rank_prior)
    # 这里假设你已经有:
    # - dataset: list of tuples
    # - rank_prior: dict {sec_id: prior_scores}

    # 读取先验知识
    filepath_prior = r'C:\Users\Lenovo\Desktop\论文实验\case 4 民航飞机\机翼实验\Data\01.GC-FNO\先验知识框架结果'
    file_name_prior = glob.glob(os.path.join(filepath_prior, 'JY*.csv'))

    file_name_prior.sort()
    rank_prior = {}
    for index, file_name in enumerate(file_name_prior):
        sec_id = index
        rank_prior[sec_id] = pd.read_csv(file_name)
        rank_prior[sec_id] = rank_prior[sec_id].iloc[:, 1]

    # 创建数据集
    full_dataset = StressDataset(dataset, rank_prior)

    all_section_ids = range(config.num_sections) # 所有截面编号
    # val_section_id = random.choice(all_section_ids)  # 随机选择一个验证截面编号
    val_section_id = 3
    train_section_ids = [sid for sid in all_section_ids if sid != val_section_id] # 训练截面编号, if sid != val_section_id
    print(f"训练截面: {train_section_ids}")
    print(f"验证截面: {val_section_id}")

    # 根据截面ID划分数据集
    train_indices = []
    val_indices = []
    # 遍历所有样本, 划分训练集和验证集
    for index, sample in enumerate(full_dataset):
        if sample['sec_id'] in train_section_ids:
            train_indices.append(index)
        elif sample['sec_id'] == val_section_id:
            val_indices.append(index)

    # 划分训练集与验证集
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)

    # # 划分训练集和验证集 (80/20)
    # train_size = int(0.8 * len(full_dataset))
    # val_size = len(full_dataset) - int(0.8*len(full_dataset))
    # train_dataset, val_dataset = torch.utils.data.random_split(
    #     full_dataset, [train_size, val_size]
    # )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0  # Windows上设为0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0
    )

    print(f"训练样本: {len(train_dataset)}, 验证样本: {len(val_dataset)}")

    # 初始化模型
    model = CompleteStressPredictionModel(
        feature_dim=config.feature_dim,
        num_sections=config.num_sections,
        num_grid_points=config.num_grid_points
    ).to(device)

    # 初始化上下文聚合器
    ref_h_geoms_list = initialize_context_aggregator(model, full_dataset, device)
    # initialize_context_aggregator(model, full_dataset, device)

    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    # 开始训练
    history = train_model(
        model, train_loader, val_loader, rank_prior, config, device, ref_h_geoms_list
    )

    # 保存最终模型（包含上下文信息）
    torch.save({
        'model_state_dict': model.state_dict(),
        'normalization_params': {
            'force_mean': force_mean,
            'force_std': force_std,
            'stress_mean': stress_mean,
            'stress_std': stress_std
        },
        'ref_h_geoms_list': [geom.cpu() for geom in ref_h_geoms_list]  # 现在可以正确访问
    }, 'final_model.pth')
    print("\n最终模型已保存!")
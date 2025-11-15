import numpy as np
from scipy.linalg import svd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr  # 用于Spearman相关系数计算
import pandas as pd  # 用于读取外部CSV文件
import glob # 用于读取多个文件
import os # 用于文件路径拼接
from tqdm import tqdm


#%%

# ==================== 阶段二：截面表示学习与几何编码 ====================
# 目标：使用图神经网络(GNN)处理不规则点云数据，提取截面特征
# 核心思想：将截面节点视为图结构，通过边卷积(EdgeConv)学习节点间关系
# 输出：1) 节点级特征(用于后续FNO输入) 2) 全局特征(与内力信息融合)

def knn(x, k):  # 使用k近邻构图，当网格加密时，k近邻会无线接近自己，因此可以通过修改这个函数来控制，以达到分辨率不变性【***】
    """
    计算k近邻图，构建图结构
    输入:
        x: 点云特征 (batch_size, feature_dim, num_points)
        k: 近邻数量
    输出:
        idx: 近邻索引 (batch_size, num_points, k)
    """
    # 计算内积矩阵
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    # 计算每个点的平方和，用于距离计算
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    # 计算欧几里得距离的平方（负值，因为topk取最大）
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    # 获取k个最近邻的索引
    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # (batch, n_nodes, k)
    return idx


class EdgeConv(nn.Module):
    """
    边卷积层 (来自DGCNN模型)，卷积层构建局部图，MLP学习边特征
    核心思想：对每个点及其k近邻构建局部图，通过MLP学习边特征
    """

    def __init__(self, in_feat, out_feat):
        super(EdgeConv, self).__init__()
        # MLP处理边特征：输入是中心点特征和邻域点特征的拼接
        self.mlp = nn.Sequential(
            nn.Conv2d(in_feat * 2, out_feat, kernel_size=1, bias=False),  # 1x1卷积
            nn.BatchNorm2d(out_feat),  # 批归一化
            nn.LeakyReLU(negative_slope=0.2)  # 激活函数
        )

    def forward(self, x, k=20):
        # x: (batch_size, feature_dim, num_points)
        batch_size, num_dims, num_points = x.size()
        # print(x)
        # 步骤1: 构建kNN图
        idx = knn(x, k)  # (batch, num_points, k)
        # print(idx)
        # 步骤2: 重组特征，构建边特征矩阵
        device = x.device
        # print("这是num", num_points)
        # print("这是batch_size", batch_size)
        idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points   # 调整索引以处理批次
        # print("这是idx_base", idx_base)
        idx = idx + idx_base  # 调整索引以处理批次
        # print("这是idx", idx)
        idx = idx.view(-1)

        # 调整特征维度以便索引
        x = x.transpose(2, 1).contiguous()  # (batch, num_points, feature_dim)
        # 获取邻域点特征
        feature = x.view(batch_size * num_points, -1)[idx, :]
        # print("这是feature", feature)
        feature = feature.view(batch_size, num_points, k, num_dims)
        # print("这是feature2", feature)

        # 重复中心点特征以匹配邻域结构
        x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

        # 步骤3: 构建边特征 = [邻域点特征 - 中心点特征, 中心点特征]
        feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2)    # 通道数、高不变，宽度翻倍拼接后。再使用permute,交换维度

        # 步骤4: 通过MLP处理边特征并池化
        out = self.mlp(feature)  # (batch, out_feat, num_points, k)
        out = F.max_pool2d(out, kernel_size=(1, k))  # (batch, out_feat, num_points, 1)
        # 最大池化：对每个点的k个邻域边特征取最大值
        out = out.squeeze(3)  # (batch, out_feat, num_points)
        return out


class GNNEncoder(nn.Module):
    """
    图神经网络编码器：处理节点坐标+应力信息
    输入: 节点坐标(n,3) + 应力数据(n,3) = 6维节点特征
    输出: 节点级特征 (batch, feature_dim, num_nodes)
    """

    def __init__(self, feature_dim=128):
        super(GNNEncoder, self).__init__()
        # 三层边卷积，逐步提升特征维度
        self.edgeconv1 = EdgeConv(3, 64)  # 输入6D: xyz坐标 + 1个应力分量
        self.edgeconv2 = EdgeConv(64, 128)
        self.edgeconv3 = EdgeConv(128, feature_dim)
        # 批归一化层
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(feature_dim)

    def forward(self, nodes):
        """
        前向传播
        输入:
            nodes: 节点坐标 (num_nodes, 3)
            stresses: 应力数据 (num_nodes, 3)
        输出:
            per-node features: (1, feature_dim, num_nodes)
        """

        if not isinstance(nodes, torch.Tensor):
            # 仅使用坐标特征
            features = torch.tensor(nodes, dtype=torch.float32).unsqueeze(0)
        else:
            features = nodes.unsqueeze(0) if nodes.dim() == 2 else nodes

        features = features.permute(0, 2, 1)  # (1, 3, num_nodes)

        # 三层EdgeConv + BatchNorm + ReLU
        x = F.relu(self.bn1(self.edgeconv1(features)))
        x = F.relu(self.bn2(self.edgeconv2(x)))
        x = self.bn3(self.edgeconv3(x))  # 输出: (1, feature_dim, num_nodes)
        return x


class GlobalPooling(nn.Module): # 这里使用全局池化操作将截面内力与几何-应力特征融合，后续看情况进行修改
    """
    全局池化层：将节点级特征聚合成全局特征向量
    使用注意力机制，让模型学习哪些节点更重要
    """
    def __init__(self, feature_dim=128):
        super(GlobalPooling, self).__init__()
        self.attention = nn.Linear(feature_dim, 1)  # 注意力打分层

    def forward(self, per_node_feats):
        """
        输入: per_node_feats (1, feature_dim, num_nodes)
        输出: h_global (1, feature_dim)
        """
        # 计算每个节点的注意力分数
        attn_scores = self.attention(per_node_feats.transpose(1, 2)).squeeze(2)  # (1, num_nodes)
        attn_weights = F.softmax(attn_scores, dim=1)  # 归一化为权重
        # 加权求和得到全局特征
        h_global = torch.sum(per_node_feats * attn_weights.unsqueeze(1), dim=2)  # (1, feature_dim)
        return h_global


class ForceFusion(nn.Module):    # 这里的融合也可以先用MLP，然后再用FiLM进行调制
    """
    内力融合模块：将几何特征与内力信息融合
    提供两种融合策略：
    1. concat_mlp: 拼接后通过MLP
    2. film: 特征线性调制(FiLM)，更精细的条件控制
    """

    def __init__(self, feature_dim=128, method='film'):
        super(ForceFusion, self).__init__()
        self.method = method
        self.force_proj = nn.Linear(404, feature_dim)  # 内力投影到特征空间

        if method == 'concat_mlp':
            # 方法1: 拼接 + MLP
            self.mlp = nn.Sequential(
                nn.Linear(feature_dim * 2, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, feature_dim)
            )
        elif method == 'film':
            # 方法2: FiLM (Feature-wise Linear Modulation)
            self.gamma_mlp = nn.Linear(feature_dim, feature_dim)  # 缩放参数
            self.beta_mlp = nn.Linear(feature_dim, feature_dim)  # 平移参数

    def forward(self, h_global, forces):
        """
        输入:
            h_global: 全局几何特征 (1, feature_dim)
            forces: 内力向量 (1, 8)
        输出:
            融合后的特征 (1, feature_dim)
        """
        h_force = self.force_proj(forces)  # 投影内力到特征空间
        h_force = h_force.squeeze(0)    # 确保2D

        if self.method == 'concat_mlp':
            # 拼接方法
            h = torch.cat([h_global, h_force], dim=1)
            h = self.mlp(h)
        elif self.method == 'film':
            # FiLM方法: h_global * gamma + beta
            gamma = self.gamma_mlp(h_force)  # 学习缩放系数
            beta = self.beta_mlp(h_force)  # 学习平移系数
            h = h_global * gamma + beta  # 特征调制

        return h, h_force

class GeometryEncoder(nn.Module):
    """
    纯几何编码器：仅基于节点坐标学习几何特征
    用于方法B，与完整GNNEncoder对比
    """

    def __init__(self, feature_dim=128):
        super(GeometryEncoder, self).__init__()
        # 三层边卷积，仅输入3D坐标
        self.edgeconv1 = EdgeConv(3, 64)  # 输入3D: xyz坐标
        self.edgeconv2 = EdgeConv(64, 128)
        self.edgeconv3 = EdgeConv(128, feature_dim)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(feature_dim)

    def forward(self, nodes):
        """仅基于节点坐标提取几何特征"""
        features = torch.tensor(nodes, dtype=torch.float32).unsqueeze(0).permute(0, 2, 1)
        x = F.relu(self.bn1(self.edgeconv1(features)))
        x = F.relu(self.bn2(self.edgeconv2(x)))
        x = self.bn3(self.edgeconv3(x))  # (1, feature_dim, num_nodes)
        return x.mean(dim=2)  # 全局平均池化 (1, feature_dim)

print("阶段二完成: 生成per-node features和融合向量 (两种方法)")

#%%
# ==================== 阶段三：几何感知上下文聚合 ====================【思考验证模块的设计】

class ContextAggregator(nn.Module): # 是否可以用多头注意力机制呢？
    def __init__(self, feature_dim=128,ref_h_geoms_list=None):
        super(ContextAggregator, self).__init__()
        self.feature_dim = feature_dim
        self.W_q = nn.Linear(feature_dim, feature_dim)
        self.W_k = nn.Linear(feature_dim, feature_dim)
        self.W_v = nn.Linear(feature_dim, feature_dim)
        self.ref_h_geoms = nn.Parameter(torch.stack(ref_h_geoms_list))  # (num_refs, feat)
        print("参数化数据库编码",torch.stack(ref_h_geoms_list).shape)
    def forward(self, h_target_geom):
        Q = self.W_q(h_target_geom)  # (1, feat)
        K = self.W_k(self.ref_h_geoms).squeeze(1)  # (num_refs, feat)
        V = self.W_v(self.ref_h_geoms).squeeze(1)  # (num_refs, feat)

        # print(Q.shape,"+",K.shape,"+",V.shape)
        e = torch.matmul(Q, K.T) / np.sqrt(self.feature_dim)  # (1, num_refs)
        alpha = F.softmax(e, dim=1)  # 注意力权重

        c = torch.matmul(alpha, V)  # 条件向量 (1, feat)
        # print("条件向量 c 形状: ", c.shape)
        return c, alpha

print("阶段三完成: 生成条件上下文向量 c")

#%%

# ==================== 阶段四：GNN规则化网格化 ====================
# 用于生成规则化数据用于训练FNO神经算子
# 输入: 不规则点云(1,feature_dim,num_points)
# 输出: 规则化特征 (1,feature_dim, latent_grid)
# 从 不规则点云 (num_points) 中选出固定数量的 规则采样点 (num_grid_points)，
# 然后在每个规则点的邻域内聚合周围节点的特征（带注意力权重），
# 最终得到一个更平滑、空间规则化的 latent feature map。

class AdaptiveGridEncoder2D(nn.Module):
    """
    自适应2D规则网格编码器

    后续需要遍历每个截面来创造规则点网格，然后训练FNO来学习规则化特征

    核心思想：
    1. 从不规则的点云中通过最远点采样(FPS)选出均匀分布的网格点
    2. 对每个网格点，找到其周围半径内的邻居点
    3. 使用注意力机制聚合邻居点的特征，生成网格点的特征表示

    应用场景：将不规则点云转换为规则网格表示，便于后续处理
    """

    def __init__(self, feature_dim=128, num_grid_points=256, radius=0.1, k_neighbors=32):
        """
        初始化编码器

        参数:
            feature_dim: 特征维度，每个点的特征向量长度
            num_grid_points: 目标网格点数量，即要采样多少个代表点
            radius: 邻域搜索半径，决定一个网格点能"看到"多远的邻居
            k_neighbors: 每个网格点最多考虑的邻居数量，防止某些区域邻居过多
        """
        super(AdaptiveGridEncoder2D, self).__init__()
        self.feature_dim = feature_dim
        self.num_grid_points = num_grid_points
        self.radius = radius
        self.k_neighbors = k_neighbors

        # 特征聚合网络：将邻居的特征和相对位置信息融合
        # 输入: [节点特征(feature_dim维) + 相对坐标(2维)]
        # 输出: 聚合后的特征(feature_dim维)
        self.feature_aggregator = nn.Sequential(
            nn.Linear(feature_dim + 3, feature_dim),  # 第一层：融合特征和位置
            nn.ReLU(),  # 非线性激活
            nn.Linear(feature_dim, feature_dim),  # 第二层：特征变换
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim)  # 第三层：生成最终特征
        )

        # 注意力网络：计算每个邻居的重要性权重
        # 输入: [节点特征 + 相对坐标]
        # 输出: 标量注意力分数
        self.attention_net = nn.Sequential(
            nn.Linear(feature_dim + 3, feature_dim // 2),  # 降维
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 1)  # 输出单个分数
        )

    def farthest_point_sampling(self, points, num_samples): # FPS最远点采样算法
        """
        最远点采样(Farthest Point Sampling, FPS)算法

        目的：从点云中选出num_samples个点，使它们尽可能均匀分布

        算法流程：
        1. 随机选择一个起始点
        2. 迭代选择距离已选点集最远的点
        3. 重复直到选够num_samples个点

        参数:
            points: (N, 2) - N个2D点的坐标
            num_samples: 要采样的点数

        返回:
            centroids: (num_samples,) - 采样点的索引
        """

        """
                最远点采样(Farthest Point Sampling, FPS)算法

                目的：从点云中选出num_samples个点，使它们尽可能均匀分布

                算法流程：
                1. 随机选择一个起始点
                2. 迭代选择距离已选点集最远的点
                3. 重复直到选够num_samples个点

                参数:
                    points: (N, 2) - N个2D点的坐标
                    num_samples: 要采样的点数

                返回:
                    centroids: (num_samples,) - 采样点的索引
                """
        device = torch.device('cpu')  # 明确 device

        N, _ = points.shape  # N是总点数

        # centroids存储已选点的索引
        centroids = torch.zeros(num_samples, dtype=torch.long, device=device)

        # distance记录每个点到已选点集的最小距离，初始化为无穷大
        distance = torch.ones(N, device=device) * 1e10

        # 随机选择第一个点作为起始点
        farthest = torch.randint(0, N, (1,), device=device)

        # 迭代选择num_samples个点
        for i in range(num_samples):
            centroids[i] = farthest  # 记录当前最远点
            centroid = points[farthest, :]  # 获取最远点的坐标

            # 计算所有点到当前选中点的距离
            dist = torch.sum((points - centroid) ** 2, -1)  # 欧氏距离平方

            # 更新每个点到已选点集的最小距离
            mask = dist < distance  # 如果当前距离更小
            distance[mask] = dist[mask]  # 更新最小距离

            # 选择距离已选点集最远的点作为下一个采样点
            farthest = torch.argmax(distance, -1)

            # 定期清理中间张量
            if i % 10 == 0:
                torch.cuda.empty_cache()

        return torch.tensor(centroids, device=device)

    def find_neighbors_within_radius(self, query_points, source_points, radius, max_neighbors=None):
        """
        半径邻域搜索：为每个查询点找到指定半径内的所有邻居点

        参数:
            query_points: (batch, num_queries, 2) - 查询点坐标(网格点)
            source_points: (batch, num_sources, 2) - 源点坐标(原始点云)
            radius: 搜索半径
            max_neighbors: 每个查询点最多保留的邻居数(如果邻居过多，保留最近的)

        返回:
            neighbor_indices: 列表，每个查询点的邻居索引
            neighbor_dists: 列表，每个查询点与邻居的距离
        """
        dist_matrix = torch.cdist(query_points.unsqueeze(0), source_points.unsqueeze(0))[0]
        neighbor_mask = dist_matrix < radius
        neighbor_indices = []
        for j in range(query_points.shape[0]):
            valid_indices = torch.where(neighbor_mask[j])[0]
            if max_neighbors and len(valid_indices) > max_neighbors:
                valid_dists = dist_matrix[j, valid_indices]
                _, topk_idx = torch.topk(valid_dists, max_neighbors, largest=False)
                valid_indices = valid_indices[topk_idx]
            neighbor_indices.append(valid_indices)

        return neighbor_indices

    def forward_single(self, point_features, point_coords):
        """
        单个截面前向传播
        """
        print(f'特征点的形状: {point_features.shape}')
        # ====数据准备====
        num_points, feat_dim = point_features.shape

        # ====最远点采样，获取网格点====
        # 从原始点云中采样num_grid_points个均匀分布的点作为网格点
        grid_indices = self.farthest_point_sampling(point_coords, self.num_grid_points)
        grid_coords = point_coords[grid_indices]  # (num_grid_points, 3)
        grid_features = point_features[grid_indices]    # (num_grid_points, feature_dim)

        # ====邻域搜索====
        # 为每个网格点找到半径内的邻居点
        point_coords_batch = point_coords.unsqueeze(0)  # (1, num_points, 3)
        neighbor_indices = self.find_neighbors_within_radius(
            grid_coords, point_coords, self.radius, self.k_neighbors
        )

        # ====特征聚合====
        grid_features_list = []
        for i, nbr_idx in enumerate(neighbor_indices):
            if len(nbr_idx) == 0:
                # 如果没有邻居，使用零向量作为特征
                grid_features_list.append(torch.zeros(feat_dim, device=point_coords.device))
                continue

            # 获取邻居的特征和坐标
            neighbor_features = point_features[nbr_idx]  # (k, feature_dim)
            neighbor_coords = point_coords[nbr_idx]  # (k, 3)
            # 计算相对坐标：邻居相对于当前网格点的位置偏移
            # 这提供了空间位置信息，帮助模型理解特征的空间分布
            relative_coords = neighbor_coords - grid_coords[i].unsqueeze(0)

            # 拼接特征和相对坐标，形成增强的邻居表示
            # shape: (k, feature_dim + 3)
            neighbor_enhanced = torch.cat([neighbor_features, relative_coords], dim=1)

            # 使用注意力网络计算每个邻居的重要性权重
            attention_scores = self.attention_net(neighbor_enhanced)  # (k, 1)
            attention_weights = F.softmax(attention_scores, dim=0)  # 归一化为概率分布

            # 使用特征聚合网络变换邻居特征
            aggregated = self.feature_aggregator(neighbor_enhanced)  # (k, feature_dim)

            # 加权求和：重要的邻居贡献更多
            grid_feature = torch.sum(aggregated * attention_weights, dim=0)
            grid_features_list.append(grid_feature)

        grid_features = torch.stack(grid_features_list, dim=0)  # (num_grid_points, feature_dim)
        # print("规则化网格迭代", grid_features.shape, grid_coords.shape)

        return grid_features, grid_coords

    def forward(self, point_features, point_coords):
        """
        批次前向传播: 处理多个截面
        输入:
            point_features_list: list[Tensor(num_points, feat_dim)]
            point_coords_list: list[Tensor(num_points, 3)]
        输出:
            grid_features: (num_sections, feat_dim, num_grid_points)
            grid_coords: (num_sections, num_grid_points, 3)
        """
        batch_features = []
        batch_coords = []

        # 遍历每个截面
        for feats, coords in zip(point_features_list, point_coords_list):
            gf, gc = self.forward_single(feats, coords)
            # print("规则化网格迭代", gf.shape, gc.shape)
            batch_features.append(gf)
            batch_coords.append(gc)
        # print("形状", batch_features, batch_coords)

        # 堆叠为批次结果
        batch_features = torch.stack(batch_features, dim=0).transpose(1, 2)  # (num_sections, feat_dim, num_grid_points)
        batch_coords = torch.stack(batch_coords, dim=0)  # (num_sections, num_grid_points, 3)

        return batch_features, batch_coords

if   __name__ == '__main__':
    # 设备设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 初始化自适应2D规则网格编码器
    Grid_encoder = AdaptiveGridEncoder2D(feature_dim=128, num_grid_points=256, radius=0.1, k_neighbors=32).to(device)

    # 收集批次数据
    point_features_list = [] # 存储规则化网格特征
    point_coords_list = []   # 存储规则化网格坐标

    for index, sample in enumerate(dataset):
        nodes, stresses, forces, load_id, sec_id = sample
        feats = h_fusion_Force_perNode_list[index].to(device)   # (1, feature_dim, num_points)
        feats = feats.squeeze(0).transpose(0, 1)    # (num_points,feature_dim)
        nodes = torch.tensor(nodes, dtype=torch.float32, device=device)  # (num_points,3)
        point_features_list.append(feats)
        point_coords_list.append(nodes)

    with torch.no_grad():
        # 批量处理
        gird_features, grid_coords = Grid_encoder(point_features_list, point_coords_list)
        # gird_features.reshape(num_sections, num_load_cases, 256, 128)   # (num_sections, num_load_cases, num_grid_points, feature_dim)
        # grid_coords.reshape(num_sections, num_load_cases, 256, 3)       # (num_sections, num_load_cases, num_grid_points, 3)
        # print("规则化网格特征", gird_features.shape)



# %%
# ==================== 阶段五：条件化神经算子网络结构 ==============
class SpectralConv1d(nn.Module):
    """
    1D频域卷积（FNO核心算子）
    输入: x (B, C_in, L)
    输出: (B, C_out, L)
    对应公式: v_{k+1} = F^{-1}( R_theta * F(v_k) )
    """

    def __init__(self, in_chan, out_chan, modes):
        super().__init__()
        self.in_chan = in_chan  # 输入通道数
        self.out_chan = out_chan  # 输出通道数
        self.modes = modes  # 保留的频率分量个数

        # 权重缩放，防止初始化过大
        self.scale = 1 / (in_chan * out_chan)

        # 权重分为实部与虚部，便于torch实现
        self.weights_real = nn.Parameter(
            self.scale * torch.randn(in_chan, out_chan, self.modes)
        )
        self.weights_imag = nn.Parameter(
            self.scale * torch.randn(in_chan, out_chan, self.modes)
        )

    def compl_mul1d(self, input_ft, weights_r, weights_i):
        """
        复数乘法：
        input_ft: 输入的傅里叶系数 (B, C_in, L_freq)
        weights:  学习到的频域滤波器 (C_in, C_out, modes)
        """
        # 把实部和虚部拼成一个复数权重矩阵
        w = torch.complex(weights_r, weights_i)  # (C_in, C_out, modes)

        # 仅在低频部分做乘法（只更新前modes个频率分量）
        out_ft = torch.einsum(
            "bcf, cof -> bof",  # 更清晰的命名,  # (batch, in_ch, freq)-(in_ch, out_ch, freq)-->(batch, out_ch, freq)
            input_ft[:, :, :self.modes],
            w
        )
        return out_ft

    def forward(self, x):
        """
        输入: x (B, C_in, L)
        输出: 频域卷积结果 (B, C_out, L)
        """
        B, C, L = x.shape

        # 1) 空间域 -> 频域 (1D FFT)，得到复数张量
        x_ft = torch.fft.rfft(x, dim=-1)  # (B, C, L_freq)

        # 2) 分配输出频域张 量，大小与输入一致
        out_ft = torch.zeros(
            B, self.out_chan, x_ft.shape[-1],
            dtype=torch.cfloat, device=x.device
        )

        # 3) 在低频部分乘以学习到的权重
        out_ft[:, :, :self.modes] = self.compl_mul1d(
            x_ft, self.weights_real, self.weights_imag
        )

        # 4) 频域 -> 空间域 (1D iFFT)
        x_out = torch.fft.irfft(out_ft, n=L, dim=-1)
        return x_out


class FiLMConditioner1d(nn.Module):
    """1D FiLM条件化模块"""

    def __init__(self, feature_dim=128, condition_dim=128, hidden_dim=64):
        super(FiLMConditioner1d, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim * 2)
        )

    def forward(self, Z, c):
        batch_size, channels, length = Z.shape
        params = self.mlp(c)
        gamma, beta = params.chunk(2, dim=1)

        gamma = gamma.view(batch_size, channels, 1)
        beta = beta.view(batch_size, channels, 1)

        return Z * gamma + beta

class ConditionalFNO1d(nn.Module):
    """1D条件化傅里叶神经算子"""

    def __init__(self, modes, width, condition_dim, input_dim=128, output_dim=128):
        super(ConditionalFNO1d, self).__init__()
        self.modes = modes
        self.width = width

        # 输入投影：将input_dim维特征映射到width维
        self.fc0 = nn.Linear(input_dim, self.width)

        # 谱卷积层
        self.conv0 = SpectralConv1d(self.width, self.width, modes)
        self.conv1 = SpectralConv1d(self.width, self.width, modes)
        self.conv2 = SpectralConv1d(self.width, self.width, modes)

        # 1D卷积层
        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)

        # FiLM条件化
        self.film0 = FiLMConditioner1d(self.width, condition_dim)
        self.film1 = FiLMConditioner1d(self.width, condition_dim)
        self.film2 = FiLMConditioner1d(self.width, condition_dim)

        # 输出投影
        self.fc1 = nn.Linear(self.width, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, output_dim)

    def forward(self, x, condition):
        """
        参数:
            x: (batch, sequence_length, input_dim) - 包含全部特征
            condition: (batch, condition_dim)
        返回:
            grid_features: (batch, sequence_length, output_dim)
        """
        # 输入投影：将高维特征映射到FNO工作维度
        x = self.fc0(x)  # (batch, sequence_length, width)
        x = x.permute(0, 2, 1)  # (batch, width, sequence_length)

        # 第一层残差块 + 条件化
        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = x1 + x2
        x = self.film0(x, condition)
        x = F.gelu(x)

        # 第二层残差块 + 条件化
        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = x1 + x2
        x = self.film1(x, condition)
        x = F.gelu(x)

        # 第三层残差块 + 条件化
        x1 = self.conv2(x)
        x2 = self.w2(x)
        x = x1 + x2
        x = self.film2(x, condition)

        # 输出解码
        x = x.permute(0, 2, 1)  # (batch, sequence_length, width)
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        x = F.gelu(x)
        x = self.fc3(x)  # (batch, sequence_length, output_dim)

        return x


#%%
# ==================== 阶段六：解码器网络结构 ===============
class GridToPointDecoder(nn.Module):
    """规则网格到原始点云的解码器"""

    def __init__(self, feature_dim=128, hidden_dim=256):
        super(GridToPointDecoder, self).__init__()
        self.feature_dim = feature_dim

        # 交叉注意力机制：原始点查询，规则网格提供键值
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=8,
            batch_first=True
        )

        # 位置编码
        self.position_encoder = nn.Sequential(
            nn.Linear(3, feature_dim // 2), # 2D位置编码，这里维度2在处理三维坐标时需要修改为3
            nn.ReLU(),
            nn.Linear(feature_dim // 2, feature_dim)
        )

        # 特征融合网络
        self.feature_fusion = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(),
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU()
        )

    def forward(self, grid_features, grid_coords, point_coords, original_point_features=None):
        """
        参数:
            grid_features: (1, num_grid_points, feature_dim) - FNO输出的规则网格特征
            grid_coords: (num_grid_points, 2) - 规则网格坐标
            point_coords: (num_points, 2) - 原始点云坐标
            original_point_features: (1, feature_dim, num_points) - 可选的原始点特征
        返回:
            point_features_decoded: (num_points, feature_dim) - 解码后的点特征
        """
        batch_size, num_grid_points, feat_dim = grid_features.shape
        num_points = point_coords.shape[0]

        # 1. 位置编码
        grid_pos_encoding = self.position_encoder(grid_coords)  # (num_grid_points, feature_dim)
        point_pos_encoding = self.position_encoder(point_coords)  # (num_points, feature_dim)

        # 2. 增强网格特征（特征 + 位置编码）
        grid_enhanced = grid_features.squeeze(0) + grid_pos_encoding  # (num_grid_points, feature_dim)

        # 3. 准备查询：原始点位置编码
        queries = point_pos_encoding.unsqueeze(0)  # (1, num_points, feature_dim)

        # 4. 交叉注意力：原始点查询网格特征
        point_features_attn, attention_weights = self.cross_attention(
            query=queries,
            key=grid_enhanced.unsqueeze(0),
            value=grid_enhanced.unsqueeze(0)
        )  # (1, num_points, feature_dim)

        point_features_attn = point_features_attn.squeeze(0)  # (num_points, feature_dim)

        # 5. 可选：与原始点特征融合
        if original_point_features is not None:
            original_feats = original_point_features.squeeze(0).transpose(0, 1)  # (num_points, feature_dim)
            # 融合注意力特征和原始特征
            combined_features = torch.cat([point_features_attn, original_feats], dim=1)
            point_features_decoded = self.feature_fusion(combined_features)
        else:
            point_features_decoded = point_features_attn

        return point_features_decoded, attention_weights


class StressProjection(nn.Module):
    """将高维特征投影到一维应力值"""

    def __init__(self, feature_dim=128, hidden_dims=[256, 128, 64]):
        super(StressProjection, self).__init__()

        layers = []
        input_dim = feature_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            input_dim = hidden_dim

        # 最终投影到1维应力值
        layers.append(nn.Linear(input_dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, features):
        """
        参数:
            features: (num_points, feature_dim) - 解码后的点特征
        返回:
            stress: (num_points, 1) - 预测的一维应力值
        """
        return self.mlp(features)

#%%
# # ==================== 阶段七：完整的神经算子结构 ====================
class Stage4_CompleteNeuralOperator(nn.Module):
    """阶段四完整神经算子架构（包含完整解码流程）"""

    def __init__(self, feature_dim=128, condition_dim=128, num_grid_points=256):
        super(Stage4_CompleteNeuralOperator, self).__init__()

        # 规则网格编码器
        self.grid_encoder = AdaptiveGridEncoder2D(
            feature_dim=feature_dim,
            num_grid_points=num_grid_points
        )

        # 修正的条件化FNO - 接受全部特征
        self.conditional_fno = ConditionalFNO1d(
            modes=64,
            width=feature_dim,  # 保持与特征维度一致
            condition_dim=condition_dim,
            input_dim=feature_dim,  # 使用全部特征维度
            output_dim=feature_dim
        )

        # 规则网格到点云解码器
        self.grid_to_point_decoder = GridToPointDecoder(feature_dim=feature_dim)

        # 应力投影器
        self.stress_projector = StressProjection(feature_dim=feature_dim)

    def forward(self, point_features, point_coords, condition, return_attention=False):
        """
        修正后的完整前向传播流程
        """
        # 1. 规则网格编码
        grid_features_encoded, grid_coords = self.grid_encoder(point_features, point_coords)
        # grid_features_encoded: (1, feature_dim, num_grid_points)

        # 2. 准备FNO输入（使用全部特征通道）✅ 修正
        grid_features_for_fno = grid_features_encoded.permute(0, 2, 1)  # (1, num_grid_points, feature_dim)
        fno_input = grid_features_for_fno  # ✅ 使用全部特征，不再切片

        # 3. 条件化FNO处理
        grid_features_processed = self.conditional_fno(fno_input, condition)
        # grid_features_processed: (1, num_grid_points, feature_dim)

        # 4. 规则网格到原始点云解码
        point_features_decoded, attention_weights = self.grid_to_point_decoder(
            grid_features_processed,
            grid_coords,
            point_coords,
            original_point_features=point_features
        )

        # 5. 特征投影到一维应力值
        predicted_stress = self.stress_projector(point_features_decoded)

        if return_attention:
            return predicted_stress, attention_weights
        else:
            return predicted_stress


#%%
# # ==================== 阶段八：测试阶段 ====================
class CompleteNeuralOperator(nn.Module):
    """完整的端到端神经算子模型"""

    def __init__(self, feature_dim=128, condition_dim=128, num_grid_points=256):
        super(CompleteNeuralOperator, self).__init__()

        # 阶段二：几何编码
        self.gnn_encoder = GNNEncoder(feature_dim)
        self.pooling = GlobalPooling(feature_dim)
        self.fusion_film = ForceFusion(feature_dim, method='film')
        self.geom_encoder = GeometryEncoder(feature_dim)

        # 阶段三：上下文聚合
        self.aggregator = ContextAggregator(feature_dim)

        # 阶段四：规则化网格编码器
        self.grid_encoder = AdaptiveGridEncoder2D(
            feature_dim=feature_dim,
            num_grid_points=num_grid_points
        )

        # 阶段五：条件化FNO
        self.conditional_fno = ConditionalFNO1d(
            modes=64,
            width=feature_dim,
            condition_dim=condition_dim,
            input_dim=feature_dim,
            output_dim=feature_dim
        )

        # 阶段六：解码器
        self.grid_to_point_decoder = GridToPointDecoder(feature_dim)
        self.stress_projector = StressProjection(feature_dim)

    def forward(self, nodes, stresses, forces, return_attention=False):
        """
        完整前向传播
        输入:
            nodes: 节点坐标
            stresses: 应力数据
            forces: 内力向量
        """
        batch_size = nodes.shape[0] if len(nodes.shape) > 2 else 1

        # 阶段二：几何编码
        per_node_feats = self.gnn_encoder(nodes, stresses)
        h_global = self.pooling(per_node_feats)
        h_i_film, _ = self.fusion_film(h_global, forces)
        h_geom = self.geom_encoder(nodes)

        # 阶段三：上下文聚合
        c, alpha = self.aggregator(h_geom)

        # 增强节点特征
        h_film_perNode = per_node_feats + h_i_film.unsqueeze(-1)

        # 调整维度用于网格编码器
        feats_for_grid = h_film_perNode.squeeze(0).transpose(0, 1)
        nodes_tensor = nodes if torch.is_tensor(nodes) else torch.tensor(nodes, dtype=torch.float32)

        # 阶段四：规则化网格编码
        grid_features, grid_coords = self.grid_encoder.forward_single(feats_for_grid, nodes_tensor)

        # 准备FNO输入
        grid_features_for_fno = grid_features.unsqueeze(0).permute(0, 2, 1)  # (1, num_grid_points, feature_dim)

        # 阶段五：条件化FNO处理
        grid_features_processed = self.conditional_fno(grid_features_for_fno, c)

        # 阶段六：解码到原始点云
        point_features_decoded, attention_weights = self.grid_to_point_decoder(
            grid_features_processed,
            grid_coords,
            nodes_tensor,
            original_point_features=h_film_perNode
        )

        # 应力预测
        predicted_stress = self.stress_projector(point_features_decoded)

        if return_attention:
            return predicted_stress, attention_weights, c, alpha
        else:
            return predicted_stress



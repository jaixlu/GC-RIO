import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 指定GPU设备
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 解决库冲突
import torch
import deepxde as dde
import numpy as np
import scipy.io as sio
from utilities3 import get_parameter_number, UnitGaussianNormalizer
import time
import pandas as pd

start = time.perf_counter()  # 开始计时


def pod(y):
    """
    本征正交分解(POD)函数，用于数据降维

    参数:
    y: 输入数据矩阵 [样本数, 特征数]

    返回:
    v: POD模态(特征向量)
    """
    n = len(y)  # 样本数量
    y = np.array(y)  # 转换为numpy数组
    y_mean = np.mean(y, axis=0)  # 计算均值
    y = y - y_mean  # 中心化处理(减去均值)

    # 计算协方差矩阵
    C = 1 / (n - 1) * y.T @ y  # 协方差矩阵 = (1/(n-1)) * Y^T * Y

    # 特征值分解
    w, v = np.linalg.eigh(C)  # w: 特征值, v: 特征向量
    v = np.fliplr(v)  # 翻转特征向量，使按特征值降序排列

    return v  # 返回POD模态


def compute_stress_feature(stress_data, thresholds=[600, 500, 400, 300, 200, 150, 100, 40],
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
    stress_data = stress_data * stress_std + stress_mean  # 反标准化
    # print(f'预测应力：{stress_data}')

    num_nodes = stress_data.shape[0]

    # 将阈值和比例转换为张量，与stress_data相同设备
    device = stress_data.device
    thresholds_tensor = torch.tensor(thresholds, dtype=torch.float32, device=device)
    ratios_tensor = torch.tensor(ratios, dtype=torch.float32, device=device)

    # 拓展维度以便于广播机制比较
    stress_data = stress_data.unsqueeze(1)  # (num_nodes,1)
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

    参数:
        y_pred: (num_samples, num_nodes) - 预测的应力场数据
        case_ids: (num_samples,) - 对应的工况ID数组
        stress_mean: 应力数据的均值（用于反标准化）
        stress_std: 应力数据的标准差（用于反标准化）

    返回:
        ranking_results: dict - 包含排序结果的字典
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


def train_net(device, data_path, modes, epoch, batch_sizes, l_r, part):
    """
    训练POD-DeepONet网络

    参数:
    device: 计算设备
    data_path: 数据文件路径
    modes: POD模态数量(降维维度)
    epoch: 训练轮数
    batch_sizes: 批次大小
    l_r: 学习率
    part: 结果保存路径标识
    """

    # 加载数据
    Data = sio.loadmat(data_path)
    # 输入数据: 时间序列 [600, 2, 采样点数]
    dataX = torch.tensor(Data['force'].astype(np.float32))
    # 输出数据: 空间场分布 [600, 节点数]
    dataY = torch.tensor(Data['stress'].astype(np.float32))
    # 空间坐标: [节点数, 3]
    dataO = torch.tensor(Data['nodes'].astype(np.float32))

    # 均匀采样800个点作为数据输入
    num_features = dataX.shape[1]
    indices = np.linspace(0, num_features - 1, 800, dtype=int)
    dataX = dataX[:, indices]
    dataY = dataY[:, indices]
    dataO = dataO[indices, ]

    # 数据基本信息
    num = dataX.shape[0]  # 总样本数: 160
    n_t = dataX.shape[1]  # 输入特征维度: 2*采样点数

    # 生成工况ID：根据实际样本数量生成201开始的编号
    case_ids = np.arange(201, 201 + num)  # 生成工况ID数组，确保数量与样本数一致
    print(f"数据样本数: {num}, 工况ID范围: {case_ids[0]}-{case_ids[-1]}")

    # 划分训练测试集 (70%训练, 30%测试)
    ntrain = int(0.7 * num)  # 420个训练样本
    ntest = int(0.3 * num)  # 180个测试样本

    x_train = dataX[:ntrain, :]  # 训练输入
    y_train = dataY[:ntrain, :]  # 训练输出
    x_test = dataX[-ntest:, :]  # 测试输入
    y_test = dataY[-ntest:, :]  # 测试输出

    # 对应的工况ID
    train_case_ids = case_ids[:ntrain]  # 训练集工况ID
    test_case_ids = case_ids[-ntest:]  # 测试集工况ID

    # 数据归一化 - 使用UnitGaussianNormalizer(零均值单位方差)
    norm_y = UnitGaussianNormalizer(y_train)  # 输出数据归一化
    y_train = norm_y.encode(y_train).cpu().numpy()
    y_test = norm_y.encode(y_test).cpu().numpy()

    norm_x = UnitGaussianNormalizer(x_train)  # 输入数据归一化
    x_train = norm_x.encode(x_train).cpu().numpy()
    x_test = norm_x.encode(x_test).cpu().numpy()

    norm_o = UnitGaussianNormalizer(dataO)  # 空间坐标归一化
    O_input = norm_o.encode(dataO).cpu().numpy()

    # 准备DeepONet输入格式
    x_train = (x_train, O_input)  # (函数输入, 空间坐标)
    y_train = y_train
    x_test = (x_test, O_input)
    y_test = y_test

    # 创建数据对象
    data = dde.data.TripleCartesianProd(
        X_train=x_train, y_train=y_train,
        X_test=x_test, y_test=y_test
    )

    # ============ POD降维关键步骤 ============
    # 对训练输出进行POD分解，获取POD模态
    vv = pod(y_train).copy()  # 获取所有POD模态
    pod_basis = vv[:, :modes]  # 取前modes个主要模态

    # ============ 构建POD-DeepONet网络 ============
    net = dde.nn.pytorch.deeponet.PODDeepONet(
        pod_basis,  # POD基向量 [节点数, modes]
        [n_t, 512, 512, 512, modes],  # 分支网络架构
        "relu",  # 激活函数
        "Glorot normal"  # 权重初始化
    )

    # 创建并编译模型
    model = dde.Model(data, net)
    model.compile(
        "adam",
        lr=l_r,
        loss="mean l2 relative error",
        decay=("step", 2000, 0.5),  # 学习率衰减
        metrics=["MSE"],
    )

    # 训练模型
    losshistory, train_state = model.train(
        epochs=epoch,
        batch_size=batch_sizes,
        display_every=100
    )

    # 预测并反归一化
    y_predtest = model.predict(data.test_x).astype(np.float32)
    y_predtrain = model.predict(data.train_x).astype(np.float32)

    # 将预测结果转换回原始尺度
    y_predtest = norm_y.decode(torch.from_numpy(y_predtest).to(device=device)).cpu().numpy()
    y_predtrain = norm_y.decode(torch.from_numpy(y_predtrain).to(device=device)).cpu().numpy()
    Y_test = norm_y.decode(torch.from_numpy(y_test).to(device=device)).cpu().numpy()
    Y_train = norm_y.decode(torch.from_numpy(y_train).to(device=device)).cpu().numpy()
    X_train = norm_x.decode(torch.from_numpy(x_train[0]).to(device=device)).cpu().numpy()
    X_test = norm_x.decode(torch.from_numpy(x_test[0]).to(device=device)).cpu().numpy()

    # 计算误差
    Test_error = np.abs(y_predtest - Y_test)
    Train_error = np.abs(y_predtrain - Y_train)

    # 统计信息
    num_paras = get_parameter_number(net)  # 网络参数量
    end = time.perf_counter()
    runTime = end - start  # 运行时间

    # 误差分析
    E_max_t = np.max(Test_error)
    E_max = np.max(Test_error[:, :], axis=(1))
    E_mean = np.mean(Test_error[:, :], axis=(1))

    E_max_a = np.max(Train_error)
    E_max_ta = np.max(Train_error[:, :], axis=(1))
    E_mean_ta = np.mean(Train_error[:, :], axis=(1))

    # 输出结果
    print('\n最大误差:', np.round(E_max_t, 5))
    print('\n平均最大误差:', np.round(np.mean(E_max), 5), '方差:', np.round(np.std(E_max), 5))
    print('平均误差:', np.round(np.mean(E_mean), 5), '方差:', np.round(np.std(E_mean), 5))
    print('Runtime:', runTime)
    print('num_paras:', num_paras)
    print("============================================\n")

    # 计算危险程度排序
    print("开始计算测试集工况危险程度排序...")
    test_ranking = compute_danger_ranking(y_predtest, test_case_ids,
                                          stress_mean=norm_y.mean,
                                          stress_std=norm_y.std)

    print("开始计算训练集工况危险程度排序...")
    train_ranking = compute_danger_ranking(y_predtrain, train_case_ids,
                                           stress_mean=norm_y.mean,
                                           stress_std=norm_y.std)

    # 显示排序结果
    print("\n=== 测试集危险程度排序（前10个最危险的工况）===")
    for i in range(min(10, len(test_ranking['sorted_indices']))):
        case_id = test_ranking['sorted_case_ids'][i]
        score = test_ranking['sorted_scores'][i]
        print(f"排名 {i + 1}: 工况ID {case_id}, 危险分数: {score:.4f}")

    print("\n=== 训练集危险程度排序（前10个最危险的工况）===")
    for i in range(min(10, len(train_ranking['sorted_indices']))):
        case_id = train_ranking['sorted_case_ids'][i]
        score = train_ranking['sorted_scores'][i]
        print(f"排名 {i + 1}: 工况ID {case_id}, 危险分数: {score:.4f}")

    # 保存结果
    sava_path = "../Results/03.POD-DeepONet/" + part + "/"
    if not os.path.exists(sava_path):
        os.makedirs(sava_path)

    # 保存日志和参数
    dataframe = pd.DataFrame({
        'num_paras': [num_paras],
        'train_time': [runTime]})
    dataframe.to_csv(sava_path + 'log.csv', index=False, sep=',')

    dataframe2 = pd.DataFrame({
        'epochs': [epoch],
        'lr': [l_r],
        'ntrain': [ntrain],
        'ntest': [ntest],
        'batch_size': [batch_sizes]})
    dataframe2.to_csv(sava_path + 'paraments.csv', index=False, sep=',')

    # 保存预测结果和损失历史
    filename = sava_path + 'POD_DeepONet_pre' + '.mat'
    filenameloss = sava_path + 'POD_DeepONet_loss' + '.mat'

    # 保存损失曲线
    dde.saveplot(losshistory, train_state, issave=True, isplot=False)

    loss_dict = {
        'L2_train': np.array(losshistory.loss_train),
        'L2_test': np.array(losshistory.loss_test),
        'MSE_test': np.array(losshistory.metrics_test),
    }

    out_data_dict = {
        'pre_train': y_predtrain,
        'pre_test': y_predtest,
        'x_train': X_train,
        'x_test': X_test,
        'y_train': Y_train,
        'y_test': Y_test,
        # 危险程度排序结果
        'test_danger_scores': test_ranking['danger_scores'],  # 测试集危险分数
        'test_sorted_indices': test_ranking['sorted_indices'],  # 测试集排序索引
        'test_sorted_scores': test_ranking['sorted_scores'],  # 测试集排序后的分数
        'test_sample_rankings': test_ranking['sample_rankings'],  # 测试集样本排名
        'test_case_ids': test_ranking['case_ids'],  # 测试集工况ID
        'test_sorted_case_ids': test_ranking['sorted_case_ids'],  # 测试集排序后的工况ID
        'train_danger_scores': train_ranking['danger_scores'],  # 训练集危险分数
        'train_sorted_indices': train_ranking['sorted_indices'],  # 训练集排序索引
        'train_sorted_scores': train_ranking['sorted_scores'],  # 训练集排序后的分数
        'train_sample_rankings': train_ranking['sample_rankings'],  # 训练集样本排名
        'train_case_ids': train_ranking['case_ids'],  # 训练集工况ID
        'train_sorted_case_ids': train_ranking['sorted_case_ids'],  # 训练集排序后的工况ID
    }

    sio.savemat(filename, mdict=out_data_dict)
    sio.savemat(filenameloss, mdict=loss_dict)

    # 保存模型权重和参数
    model_path = sava_path + 'model_weights.pth'
    torch.save({
        'model_state_dict': net.state_dict(),
        'norm_y_mean': norm_y.mean,
        'norm_y_std': norm_y.std,
        'norm_x_mean': norm_x.mean,
        'norm_x_std': norm_x.std,
        'norm_o_mean': norm_o.mean,
        'norm_o_std': norm_o.std,
        'pod_basis': pod_basis,
        'n_t': n_t,
        'num_nodes': dataO.shape[0],
        'network_config': {
            'branch_layers': [n_t, 512, 512, 512, modes],
            'activation': 'relu',
            'initializer': 'Glorot normal'
        }
    }, model_path)

    print(f"模型权重已保存到: {model_path}")

    # 保存危险程度排序结果为CSV文件
    ranking_filename = sava_path + 'danger_ranking.csv'

    # 创建排序结果DataFrame
    ranking_data = []

    # 测试集排序结果
    for i, idx in enumerate(test_ranking['sorted_indices']):
        case_id = test_ranking['sorted_case_ids'][i]
        ranking_data.append({
            'dataset': 'test',
            'case_id': case_id,
            'original_index': idx,
            'ranking': i + 1,
            'danger_score': test_ranking['sorted_scores'][i],
            'max_stress': np.max(y_predtest[idx]),
            'mean_stress': np.mean(y_predtest[idx])
        })

    # 训练集排序结果
    for i, idx in enumerate(train_ranking['sorted_indices']):
        case_id = train_ranking['sorted_case_ids'][i]
        ranking_data.append({
            'dataset': 'train',
            'case_id': case_id,
            'original_index': idx,
            'ranking': i + 1,
            'danger_score': train_ranking['sorted_scores'][i],
            'max_stress': np.max(y_predtrain[idx]),
            'mean_stress': np.mean(y_predtrain[idx])
        })

    # 保存为CSV
    ranking_df = pd.DataFrame(ranking_data)
    ranking_df.to_csv(ranking_filename, index=False, sep=',')

    print(f"危险程度排序结果已保存到: {ranking_filename}")


if __name__ == "__main__":
    # 主程序设置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_path = "../Data/DeepONet_dataTransfer.mat"

    # 超参数设置
    modes = 128  # POD模态数量
    epochs = 1000  # 训练轮数
    batch_size = 10  # 批次大小
    lr = 1e-3  # 学习率

    # 进行5次独立训练
    for i in range(5):
        print('====================================')
        print('NO ' + str(i) + ' train......')
        print('====================================')

        part = "_vane07/" + str(i)
        train_net(device, data_path, modes, epochs, batch_size, lr, part)
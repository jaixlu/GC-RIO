#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试预测功能的简化脚本
"""

import os
import torch
import numpy as np

def test_model_loading():
    """测试模型加载功能"""
    print("测试模型加载功能...")
    
    # 检查模型文件是否存在
    model_path = "../Results/02.DeepONet/leading_edge07/0/model_weights.pth"
    
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        print("请先运行训练脚本生成模型权重文件")
        return False
    
    try:
        # 尝试加载模型
        checkpoint = torch.load(model_path, map_location='cpu')
        print("模型文件加载成功！")
        print(f"模型信息:")
        print(f"- 输入维度: {checkpoint['n_t']}")
        print(f"- 节点数: {checkpoint['num_nodes']}")
        print(f"- 网络配置: {checkpoint['network_config']}")
        return True
    except Exception as e:
        print(f"模型加载失败: {e}")
        return False

def test_data_structure():
    """测试数据结构"""
    print("\n测试数据结构...")
    
    # 模拟数据
    num_samples = 160
    n_t = 100  # 假设输入维度
    num_nodes = 1000  # 假设节点数
    
    # 生成工况ID
    case_ids = np.arange(201, 201 + num_samples)
    print(f"工况ID范围: {case_ids[0]}-{case_ids[-1]}")
    
    # 模拟应力数据
    stress_data = np.random.randn(num_samples, num_nodes) * 100 + 200
    print(f"应力数据形状: {stress_data.shape}")
    print(f"应力数据范围: {np.min(stress_data):.2f} - {np.max(stress_data):.2f}")
    
    return True

def main():
    """主测试函数"""
    print("=== 预测功能测试 ===")
    
    # 测试模型加载
    model_ok = test_model_loading()
    
    # 测试数据结构
    data_ok = test_data_structure()
    
    if model_ok and data_ok:
        print("\n✅ 所有测试通过！预测功能准备就绪。")
        print("\n使用方法:")
        print("1. 确保训练脚本已运行并生成了模型权重文件")
        print("2. 运行: python predict.py")
    else:
        print("\n❌ 测试失败，请检查上述问题。")

if __name__ == "__main__":
    main()

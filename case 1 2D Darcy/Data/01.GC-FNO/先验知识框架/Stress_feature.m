function prior_rank = Stress_feature(stress_data)
    %% 后面接入应力排序程序
    stress_data = sortrows(stress_data,1);
    A=stress_data(:,2:end);%只提取数据
    load_case_name = stress_data(:,1);%载荷工况名字
    B=[];%建立一个矩阵，用来存储大于各阈值的单元个数
    [row,line]=size(A);
    % 针对已经开始出红区域工况的阈值
    yuzhi=[0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3, 0.1];
    len_big = length(yuzhi);
    
    for v=1:len_big
    %循环一，向矩阵B中添加每一列大于某阈值的单元个数
        for i=1:row
            count=0;
            for j=2:line
                s=A(i,j)>yuzhi(v);
                if s==1
                    count=count+1;
                end
                B(i,v)=count;
            end
        end
    end
    %设定大阈值系数
    ratio_big = [0.8 0.7 0.5 0.3 0.2 0.1 0.1 0.1];
    %计算单元数量综合值
    stress_feature_data =B .* repmat(ratio_big,row,1);
    %计算单元数量综合得分
    stress_score = sum(B .* repmat(ratio_big,row,1),2);
    
    %数据组合
    name_stress = [load_case_name,stress_score];
    %数据排序
    [sort_stress,idx] = sortrows(name_stress,2);

    [~,idx_final] = sortrows(idx);

    %最终先验知识组合
    prior_rank = [load_case_name,idx_final];

end



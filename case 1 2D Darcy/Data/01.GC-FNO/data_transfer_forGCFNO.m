
% 从子区域中获取坐标、PDE值、边界条件
load('sub_region_rangle.mat')

sample_num = height(sub_u_field);
stress_coord = [];
bc = [];
% 坐标与应力输出
for i = 1:sample_num
    sample_id = i;
    coord_x = sub_xx;
    coord_y = sub_yy;
    coord_z = zeros(size(coord_x));

    stress = sub_u_field(i,:)';

    bc1 = bc_bottom(i,:);
    bc2 = bc_top(i,:);
    bc3 = bc_left(i,:);
    bc4 = bc_right(i,:);

    temp_stress_coord = [repmat(sample_id,size(coord_x)),stress,coord_x,coord_y,coord_z];
    temp_bc = [sample_id,bc1,bc2,bc3,bc4];
    
    stress_coord = [stress_coord;temp_stress_coord];
    bc = [bc;temp_bc];
end
% 子区域坐标输出
coord_all = [coord_x,coord_y,coord_z];
coord_all = array2table(coord_all,"VariableNames",{'x','y','z'});
writetable(coord_all,'D:\第五篇论文代码环境\论文实验\case 1 2D Darcy\Data\01.GC-FNO\subArea_1_coordinate_xyz.csv');

writematrix(stress_coord,'D:\第五篇论文代码环境\论文实验\case 1 2D Darcy\Data\01.GC-FNO\stress_and_coord\subArea_1.csv')
writematrix(bc,'D:\第五篇论文代码环境\论文实验\case 1 2D Darcy\Data\01.GC-FNO\bc\subArea_1.csv')

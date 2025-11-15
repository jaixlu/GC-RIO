
%加载场域数据
load('D:\第五篇论文代码环境\论文实验\case 1 2D Darcy\Data\data_generate\sub_region_rangle.mat')

num_case = height(sub_u_field);

sample_id = 1:1:num_case;
stress_and_id = [sample_id',sub_u_field];

prior_rank = Stress_feature(stress_and_id);

prior_rank = array2table(prior_rank,'VariableNames',{'LC_fina_name','last_rank_ind'});

writetable(prior_rank,'sub_Area_1.csv')

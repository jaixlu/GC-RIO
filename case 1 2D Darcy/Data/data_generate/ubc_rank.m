rng('default');

N = 101;
xf = linspace(0, 1, N);
l = 0.2;
len = length(xf);

cov = zeros(len, len);
for i = 1:len
    for j = 1:len
        cov(i, j) = exp(-0.5 * (xf(i) - xf(j)) .^ 2 / l / l);
    end
end

mu = zeros(1, len);
num_samples = 1000;  % 总样本数
f_bc = mvnrnd(mu, cov, num_samples);

% 定义偏移量
offset = 5:5:50;

% 定义偏移索引
samples_per_group = floor(num_samples / 10);
for i = 1:10
    idx_low = (i-1)*samples_per_group+1;
    idx_high =i*samples_per_group;

    idx = idx_low:idx_high;

    f_bc(idx,:)+offset(i);
end

save('bc', 'f_bc', 'xf');

disp('Offsets applied and data saved!');
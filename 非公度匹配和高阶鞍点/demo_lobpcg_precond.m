function demo_lobpcg_precond
n = 500;
d = (1:n).';
e = ones(n-1,1);
lower = [e; 0];
upper = [0; e];
A = spdiags([lower d upper], [-1 0 1], n, n);

diagA = full(diag(A));

T1 = @(x) A \ x;
T2 = @(x) x ./ diagA;
T3 = @(x) x;

k = 10;
maxit = 5000;

rng(1);
V0 = randn(n,k);
[V0, ~] = qr(V0, 0);

eps0 = 1.0e-12;
[lam10, it10, resh10] = lobpcg_minblock(A, T2, V0, eps0, maxit);
fprintf('T2, epsilon = %.1e, it = %d\n', eps0, it10);
fprintf('前十个特征值(近似)：\n');
disp(lam10(:).');

figure;
semilogy(0:(numel(resh10)-1), resh10, 'LineWidth', 1.5);
grid on;
xlabel('iteration');
ylabel('max ||Av_i-\\lambda_i v_i||_2');
title('Block LOBPCG (k=10), T2');

eps_list = [1e-6 1e-8 1e-10];

Tlist = {T1, T2, T3};
Iter = zeros(numel(eps_list), 3);
MaxRes = zeros(numel(eps_list), 3);

for i = 1:numel(eps_list)
    tol = eps_list(i);
    for j = 1:3
        [lam, it, relhist] = lobpcg_minblock(A, Tlist{j}, V0, tol, maxit);
        Iter(i,j) = it;
        MaxRes(i,j) = relhist(end);
    end
end

T = table(eps_list(:), ...
    Iter(:,1), Iter(:,2), Iter(:,3), ...
    MaxRes(:,1), MaxRes(:,2), MaxRes(:,3), ...
    'VariableNames', {'epsilon', ...
    'it_T1','it_T2','it_T3', ...
    'maxres_T1','maxres_T2','maxres_T3'});

disp(T);
end

function [lambda, it, reshist] = lobpcg_minblock(A, Tfun, V, tol, maxit)
k = size(V,2);
P = zeros(size(V));

AV = A * V;
lambda = sum(V .* AV, 1).';
R = AV - V .* lambda.';

res = max(vecnorm(R, 2, 1));
reshist = res;

it = 0;
while res > tol && it < maxit
    W = apply_T(Tfun, R);

    W = W - V * (V' * W);
    [W, ~] = qr(W, 0);

    if any(P(:) ~= 0)
        P = P - V * (V' * P) - W * (W' * P);
        [P, ~] = qr(P, 0);
    else
        P = zeros(size(W));
    end

    U = [V, W, P];
    AU = A * U;
    G = U' * AU;
    H = U' * U;
    G = (G + G') / 2;
    H = (H + H') / 2;

    [C, D] = eig(full(G), full(H));
    [dvals, idx] = sort(diag(D), 'ascend');
    C = C(:, idx(1:k));
    lambda = dvals(1:k);

    Vnew = U * C;
    [Vnew, ~] = qr(Vnew, 0);

    Cw = C(k+1:2*k, :);
    Cp = C(2*k+1:3*k, :);
    Pnew = W * Cw + P * Cp;
    Pnew = Pnew - Vnew * (Vnew' * Pnew);
    [Pnew, ~] = qr(Pnew, 0);

    V = Vnew;
    P = Pnew;

    AV = A * V;
    lambda = sum(V .* AV, 1).';
    R = AV - V .* lambda.';

    res = max(vecnorm(R, 2, 1));
    reshist(end+1,1) = res;
    it = it + 1;
end
end

function Y = apply_T(Tfun, X)
Y = Tfun(X);
end


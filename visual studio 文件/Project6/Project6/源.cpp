#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>

using namespace std;

const double PI = 3.14159265358979323846;
const double TOL = 1e-10;
const int MAX_ITER = 30000;

// 精确解用于验证
double exact_solution(double x, double y) {
    return cos(3 * x) * sin(PI * y) / (9 + PI * PI);
}

// 右端项函数
double source_term(double x, double y) {
    return cos(3 * x) * sin(PI * y);
}

// Jacobi迭代求解
vector<double> jacobi(const vector<vector<pair<int, double>>>& A,
    const vector<double>& b,
    int max_iter) {
    int n = b.size();
    vector<double> x(n, 0.0);
    vector<double> x_new(n);

    for (int iter = 0; iter < max_iter; ++iter) {
        double max_diff = 0.0;
        for (int i = 0; i < n; ++i) {
            double sigma = 0.0;
            double a_ii = 0.0;
            for (auto& [j, a_ij] : A[i]) {
                if (j != i) sigma += a_ij * x[j];
                else a_ii = a_ij;
            }
            x_new[i] = (b[i] - sigma) / a_ii;
            max_diff = max(max_diff, abs(x_new[i] - x[i]));
        }
        x = x_new;
        if (max_diff < TOL) break;
    }
    return x;
}

void solve_poisson(int N) {
    double hx = PI / N;
    double hy = 1.0 / N;

    // 创建节点映射
    vector<vector<int>> K(N + 1, vector<int>(N + 1));
    int node_count = 0;
    for (int i = 0; i <= N; ++i)
        for (int j = 1; j < N; ++j)
            K[i][j] = node_count++;

    int total_nodes = node_count;

    // 初始化稀疏矩阵和右端项
    vector<vector<pair<int, double>>> A(total_nodes);
    vector<double> b(total_nodes, 0.0);

    // 构建线性系统
    for (int i = 0; i <= N; ++i) {
        for (int j = 1; j < N; ++j) {
            int row = K[i][j];
            double x = i * hx;
            double y = j * hy;

            // 主对角线
            double diag = 2.0 / (hx * hx) + 2.0 / (hy * hy);
            A[row].emplace_back(row, diag);

            // x方向处理
            if (i == 0) {  // Neumann左边界
                A[row].emplace_back(K[i + 1][j], -2.0 / (hx * hx));
                b[row] += 0.0;  // 因为u_x=0，无附加项
            }
            else if (i == N) {  // Neumann右边界
                A[row].emplace_back(K[i - 1][j], -2.0 / (hx * hx));
                b[row] += 0.0;
            }
            else {  // 内部节点
                A[row].emplace_back(K[i - 1][j], -1.0 / (hx * hx));
                A[row].emplace_back(K[i + 1][j], -1.0 / (hx * hx));
            }

            // y方向处理 (Dirichlet边界已隐含)
            if (j == 1) {  // 下边界
                b[row] += exact_solution(x, 0.0) / (hy * hy);
            }
            else if (j == N - 1) {  // 上边界
                b[row] += exact_solution(x, 1.0) / (hy * hy);
            }
            else {  // 内部节点
                A[row].emplace_back(K[i][j - 1], -1.0 / (hy * hy));
                A[row].emplace_back(K[i][j + 1], -1.0 / (hy * hy));
            }

            // 右端项
            b[row] += source_term(x, y);
        }
    }

    // Jacobi迭代求解
    vector<double> x = jacobi(A, b, MAX_ITER);

    // 计算误差
    double max_error = 0.0;
    for (int i = 0; i <= N; ++i) {
        for (int j = 1; j < N; ++j) {
            double u_num = x[K[i][j]];
            double u_exact = exact_solution(i * hx, j * hy);
            max_error = max(max_error, abs(u_num - u_exact));
        }
    }

    // 输出结果
    cout << "N = " << setw(2) << N
        << " | Error = " << scientific << setprecision(4) << max_error
        << endl;
}

int main() {
    vector<int> N_values = { 4, 8, 16, 32, 64 };
    cout << "二维泊松方程五点差分法求解" << endl;
    cout << "============================" << endl;
    for (int N : N_values) {
        solve_poisson(N);
    }
    return 0;
}
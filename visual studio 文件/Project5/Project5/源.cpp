#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <fstream>

using namespace std;

const double PI = 3.14159265358979323846;

// 精确解
double exact_solution(double x, double y) {
    return cos(3 * x) * sin(PI * y) / (9 + PI * PI);
}

// 右端项
double source_term(double x, double y) {
    return cos(3 * x) * sin(PI * y);
}

// 五点差分法求解泊松方程
void solve_poisson(int N, int bc_order, vector<vector<double>>& u, double& max_error) {
    double hx = PI / N;
    double hy = 1.0 / N;

    // 初始化网格
    u.assign(N + 1, vector<double>(N + 1, 0.0));

    // 设置边界条件
    for (int i = 0; i <= N; ++i) {
        u[i][0] = exact_solution(i * hx, 0);   // y=0边界
        u[i][N] = exact_solution(i * hx, 1);   // y=1边界
    }

    // Jacobi迭代参数
    double tol = 1e-10;
    int max_iter = 100000;
    double diff;
    int iter = 0;

    do {
        diff = 0.0;
        auto u_old = u;

        // 内部点更新 (五点差分格式)
        for (int i = 1; i < N; ++i) {
            for (int j = 1; j < N; ++j) {
                double x = i * hx;
                double y = j * hy;

                u[i][j] = (hy * hy * (u_old[i + 1][j] + u_old[i - 1][j]) +
                    hx * hx * (u_old[i][j + 1] + u_old[i][j - 1]) +
                    hx * hx * hy * hy * source_term(x, y)) / (2 * (hx * hx + hy * hy));

                diff = max(diff, abs(u[i][j] - u_old[i][j]));
            }
        }

        // Neumann边界处理 (x=0和x=π)
        for (int j = 1; j < N; ++j) {
            if (bc_order == 1) {
                // 一阶格式: u_x=0 => u(0,y)=u(h,y)
                u[0][j] = u[1][j];
                u[N][j] = u[N - 1][j];
            }
            else {
                // 二阶格式: 使用虚拟点法
                // u(-h,y) = u(h,y) => (u(-h,y)-u(h,y))/(2h) ≈ 0
                // 代入五点格式得到:
                u[0][j] = (4 * u[1][j] - u[2][j]) / 3.0;
                u[N][j] = (4 * u[N - 1][j] - u[N - 2][j]) / 3.0;
            }
        }

        iter++;
    } while (diff > tol && iter < max_iter);

    // 计算最大误差
    max_error = 0.0;
    for (int i = 0; i <= N; ++i) {
        for (int j = 0; j <= N; ++j) {
            double x = i * hx;
            double y = j * hy;
            max_error = max(max_error, abs(u[i][j] - exact_solution(x, y)));
        }
    }
}

int main() {
    vector<int> N_values = { 4, 8, 16, 32, 64, 128 };
    vector<double> errors_1st, errors_2nd;

    cout << "五点差分法求解二维泊松方程\n";
    cout << setw(5) << "N" << setw(15) << "一阶误差" << setw(15) << "二阶误差"
        << setw(15) << "一阶收敛阶" << setw(15) << "二阶收敛阶" << endl;

    for (size_t k = 0; k < N_values.size(); ++k) {
        int N = N_values[k];
        vector<vector<double>> u1, u2;
        double err1, err2;

        solve_poisson(N, 1, u1, err1);
        solve_poisson(N, 2, u2, err2);

        errors_1st.push_back(err1);
        errors_2nd.push_back(err2);

        double rate1 = (k == 0) ? 0.0 : log(errors_1st[k - 1] / err1) / log(2.0);
        double rate2 = (k == 0) ? 0.0 : log(errors_2nd[k - 1] / err2) / log(2.0);

        cout << setw(5) << N
            << setw(15) << scientific << setprecision(3) << err1
            << setw(15) << err2
            << setw(15) << fixed << setprecision(2) << rate1
            << setw(15) << rate2 << endl;
    }

    // 输出误差数据到文件
    ofstream out("error_data.txt");
    out << "N h error_1st error_2nd\n";
    for (size_t k = 0; k < N_values.size(); ++k) {
        out << N_values[k] << " " << 1.0 / N_values[k] << " "
            << errors_1st[k] << " " << errors_2nd[k] << "\n";
    }
    out.close();

    return 0;
}
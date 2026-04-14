#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <fstream>

const double PI = 3.14159265358979323846;

using Complex = std::complex<double>;

// 手动实现离散傅里叶变换 (DFT)
std::vector<Complex> dft(const std::vector<double>& u) {
    int N = u.size();
    std::vector<Complex> u_hat(N, 0.0);
    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < N; ++j) {
            double angle = -2.0 * PI * k * j / N;
            u_hat[k] += u[j] * Complex(std::cos(angle), std::sin(angle));
        }
    }
    return u_hat;
}

// 手动实现逆离散傅里叶变换 (IDFT)
std::vector<double> idft(const std::vector<Complex>& u_hat) {
    int N = u_hat.size();
    std::vector<double> u(N, 0.0);
    for (int j = 0; j < N; ++j) {
        Complex sum(0.0, 0.0);
        for (int k = 0; k < N; ++k) {
            double angle = 2.0 * PI * j * k / N;
            sum += u_hat[k] * Complex(std::cos(angle), std::sin(angle));
        }
        u[j] = (sum / static_cast<double>(N)).real();
    }
    return u;
}

int main() {
    // 参数设置
    const int N = 128;  // 空间离散点数
    const double L = 2.0 * PI;  // 空间定义域长度 [0, 2pi]
    const double dx = L / N;  // 空间步长
    const double dt = 0.0001;  // 时间步长（减小以确保稳定性）
    const double T = 1.0;  // 总时间
    const int nt = static_cast<int>(T / dt);  // 时间步数

    // 分配数组
    std::vector<double> x(N);  // 空间网格
    std::vector<double> u(N);  // 当前解
    std::vector<double> k(N);  // 波数
    std::vector<double> k2(N);  // 波数的平方
    std::vector<double> u_xx(N);  // u_xx

    // 初始化空间网格和初始条件
    for (int j = 0; j < N; ++j) {
        x[j] = j * dx;  // x_j = j * (2pi / N)
        u[j] = std::sin(x[j]);  // u(x, 0) = sin(x)
    }

    // 初始化波数 k
    for (int j = 0; j < N; ++j) {
        int k_idx = (j <= N / 2) ? j : j - N;  // 波数范围 [-N/2, N/2-1]
        k[j] = k_idx * (2.0 * PI / L);  // 物理波数
        k2[j] = k[j] * k[j];  // 波数的平方
    }

    // 时间推进
    for (int n = 0; n < nt; ++n) {
        // 1. 傅里叶变换：u -> u_hat
        std::vector<Complex> u_hat = dft(u);

        // 2. 计算 u_xx 的傅里叶系数：u_xx_hat = -k^2 * u_hat
        std::vector<Complex> u_xx_hat(N);
        for (int j = 0; j < N; ++j) {
            u_xx_hat[j] = -k2[j] * u_hat[j];
        }

        // 3. 逆傅里叶变换：u_xx_hat -> u_xx
        u_xx = idft(u_xx_hat);

        // 4. 时间推进：u = u + dt * u_xx
        for (int j = 0; j < N; ++j) {
            u[j] += dt * u_xx[j];
        }
    }

    // 计算精确解并输出结果
    std::ofstream outfile("result.txt");
    for (int j = 0; j < N; ++j) {
        double u_exact = std::sin(x[j]) * std::exp(-T);
        outfile << x[j] << " " << u[j] << " " << u_exact << "\n";
    }
    outfile.close();

    // 计算最大误差
    double max_error = 0.0;
    for (int j = 0; j < N; ++j) {
        double u_exact = std::sin(x[j]) * std::exp(-T);
        double error = std::fabs(u[j] - u_exact);
        max_error = std::max(max_error, error);
    }
    std::cout << "Maximum error at t = " << T << ": " << max_error << std::endl;

    return 0;
}
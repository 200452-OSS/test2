#include <iostream>
#include <cmath>
#include <complex>
#include <fftw3.h>

const double PI = 3.14159265358979323846;
const int N = 4;  // 离散点数（推荐2的幂次）
const double alpha = 0.001;  // 梯度下降步长
const int max_iter = 20000;  // 最大迭代次数
const double tol = 1e-8;     // 收敛容差

int main() {
    // 分配内存
    double* u_real = new double[N];      // 物理空间解
    double* f_real = new double[N];      // 右端项f(x)
    fftw_complex* u_hat = fftw_alloc_complex(N);  // 频域解
    fftw_complex* f_hat = fftw_alloc_complex(N);  // 频域右端项
    fftw_complex* residual = fftw_alloc_complex(N);  // 残差/梯度
    double* k2 = new double[N];          // 波数平方k^2

    // 创建FFTW计划
    fftw_plan forward_u = fftw_plan_dft_r2c_1d(N, u_real, u_hat, FFTW_ESTIMATE);
    fftw_plan forward_f = fftw_plan_dft_r2c_1d(N, f_real, f_hat, FFTW_ESTIMATE);
    fftw_plan backward = fftw_plan_dft_c2r_1d(N, u_hat, u_real, FFTW_ESTIMATE);

    // 初始化坐标和波数
    double dx = 2 * PI / N;
    for (int j = 0; j < N; ++j) {
        double x = j * dx;
        // 初始化右端项 f(x) = sin(x) + sin^2(x)
        f_real[j] = sin(x) + sin(x) * sin(x);

        // 初始化解（全零）
        u_real[j] = 0.0;
    }

    // 计算右端项的FFT
    fftw_execute(forward_f);

    // 设置波数k (FFTW的半复数格式)
    for (int k = 0; k <= N / 2; ++k) {
        k2[k] = k * k;  // k^2
    }

    // 梯度下降迭代
    double current_error = 0.0;
    int iter = 0;
    do {
        // 1. 计算当前解的FFT
        fftw_execute(forward_u);

        // 2. 计算非线性项 u^2 (在物理空间)
        double* u_sq = new double[N];
        for (int j = 0; j < N; ++j) {
            u_sq[j] = u_real[j] * u_real[j];
        }

        // 3. 转换非线性项到频域
        fftw_complex* u_sq_hat = fftw_alloc_complex(N);
        fftw_plan forward_u_sq = fftw_plan_dft_r2c_1d(N, u_sq, u_sq_hat, FFTW_ESTIMATE);
        fftw_execute(forward_u_sq);
        fftw_destroy_plan(forward_u_sq);

        // 4. 计算残差/梯度: residual = k^2 * u_hat + u_sq_hat - f_hat
        for (int k = 0; k <= N / 2; ++k) {
            residual[k][0] = k2[k] * u_hat[k][0] + u_sq_hat[k][0] - f_hat[k][0];
            residual[k][1] = k2[k] * u_hat[k][1] + u_sq_hat[k][1] - f_hat[k][1];
        }

        // 5. 更新频域解: u_hat = u_hat - alpha * residual
        for (int k = 0; k <= N / 2; ++k) {
            u_hat[k][0] -= alpha * residual[k][0];
            u_hat[k][1] -= alpha * residual[k][1];
        }

        // 6. 处理边界条件 (调整零频分量)
        double sum_real = 0.0, sum_imag = 0.0;
        for (int k = 1; k <= N / 2; ++k) {
            sum_real += u_hat[k][0];
            sum_imag += u_hat[k][1];
        }
        u_hat[0][0] = -sum_real;
        u_hat[0][1] = -sum_imag;

        // 7. 转换回物理空间
        fftw_execute(backward);

        // 8. 标准化FFT结果 (FFTW不自动归一化)
        for (int j = 0; j < N; ++j) {
            u_real[j] /= N;
        }

        // 9. 计算收敛误差 (残差范数)
        current_error = 0.0;
        for (int k = 0; k <= N / 2; ++k) {
            current_error += residual[k][0] * residual[k][0] + residual[k][1] * residual[k][1];
        }
        current_error = sqrt(current_error);

        // 清理临时内存
        delete[] u_sq;
        fftw_free(u_sq_hat);

        // 每100次迭代输出进度
        if (iter % 100 == 0) {
            std::cout << "Iteration " << iter << ": Error = " << current_error << std::endl;
        }

        iter++;
    } while (current_error > tol && iter < max_iter);

    // 输出最终结果
    std::cout << "\nConverged after " << iter << " iterations\n";
    std::cout << "Final error: " << current_error << "\n\n";

    // 计算并输出最大误差 (与精确解u(x)=sin(x)比较)
    double max_error = 0.0;
    for (int j = 0; j < N; ++j) {
        double x = j * dx;
        double exact = sin(x);
        double error = fabs(u_real[j] - exact);
        if (error > max_error) max_error = error;

        // 输出部分点位的解
        if (j % (N / 10) == 0) {
            std::cout << "x = " << x << "\tNumerical: " << u_real[j]
                << "\tExact: " << exact << "\tError: " << error << std::endl;
        }
    }
    std::cout << "\nMaximum absolute error: " << max_error << std::endl;

    // 清理资源
    delete[] u_real;
    delete[] f_real;
    delete[] k2;
    fftw_free(u_hat);
    fftw_free(f_hat);
    fftw_free(residual);
    fftw_destroy_plan(forward_u);
    fftw_destroy_plan(forward_f);
    fftw_destroy_plan(backward);

    return 0;
}
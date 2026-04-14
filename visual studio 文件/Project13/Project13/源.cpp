#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <fftw3.h>
#include <chrono>

using namespace std;
using namespace std::chrono;

int main() {
    // 设置离散参数
    const double M_PI = 3.1415926535897932;
    const int N = 4;        // 网格点数 (推荐为 2 的幂)
    const double L = 2.0;    // 区域长度 [0, L)^2
    const double h = L / N; // 网格步长

    // 分配内存 (使用 FFTW 的特殊分配函数)
    fftw_complex* f = fftw_alloc_complex(N * N);
    fftw_complex* f_hat = fftw_alloc_complex(N * N);
    fftw_complex* u_hat = fftw_alloc_complex(N * N);
    fftw_complex* u = fftw_alloc_complex(N * N);

    // 创建 FFTW 计划
    fftw_plan plan_forward = fftw_plan_dft_2d(N, N, f, f_hat, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_backward = fftw_plan_dft_2d(N, N, u_hat, u, FFTW_BACKWARD, FFTW_ESTIMATE);

    auto start = high_resolution_clock::now(); // 开始计时

    // 1. 初始化右端项 f(x,y)
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            double x = i * h;
            double y = j * h;
            double fx = 2.0 * M_PI * M_PI * sin(M_PI * x) * sin(M_PI * y);

            // 存储在行优先顺序中
            int idx = j * N + i;
            f[idx][0] = fx; // 实部
            f[idx][1] = 0.0; // 虚部
        }
    }

    // 2. 执行正向 FFT
    fftw_execute(plan_forward);

    // 3. 计算波数网格
    vector<double> kx(N), ky(N);
    for (int i = 0; i < N; ++i) {
        kx[i] = (i <= N / 2) ? i : i - N;
    }
    ky = kx; // y 方向与 x 方向相同

    // 4. 计算谱系数 (跳过零频)
    complex<double> sum_nonzero(0.0, 0.0); // 用于零频约束的求和
    const double pi_sq = M_PI * M_PI;

    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            int idx = j * N + i;
            double k2 = kx[i] * kx[i] + ky[j] * ky[j];

            if (k2 > 1e-10) { // 避免除零错误
                double factor = 1.0 / (pi_sq * k2);
                u_hat[idx][0] = f_hat[idx][0] * factor; // 实部
                u_hat[idx][1] = f_hat[idx][1] * factor; // 虚部
                sum_nonzero += complex<double>(u_hat[idx][0], u_hat[idx][1]);
            }
            else {
                // 零频位置初始化为 0 (稍后更新)
                u_hat[idx][0] = 0.0;
                u_hat[idx][1] = 0.0;
            }
        }
    }

    // 5. 零频约束 (满足边界条件)
    int zero_idx = 0; // 零频位置 (0,0)
    u_hat[zero_idx][0] = -real(sum_nonzero);
    u_hat[zero_idx][1] = -imag(sum_nonzero);

    // 6. 执行反向 FFT
    fftw_execute(plan_backward);

    // 7. 归一化并提取实部解
    vector<vector<double>> u_numerical(N, vector<double>(N));
    const double norm_factor = 1.0 / (N * N);

    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            int idx = j * N + i;
            // 归一化并取实部
            u_numerical[i][j] = u[idx][0] * norm_factor;
        }
    }

    auto stop = high_resolution_clock::now(); // 结束计时
    auto duration = duration_cast<microseconds>(stop - start);

    // 计算误差 (与精确解比较)
    double max_error = 0.0;
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            double x = i * h;
            double y = j * h;
            double u_exact = sin(M_PI * x) * sin(M_PI * y);
            double error = abs(u_numerical[i][j] - u_exact);

            if (error > max_error) {
                max_error = error;
            }
        }
    }

    // 输出结果
    cout << "拟谱法求解结果 (N = " << N << ")" << endl;
    cout << "计算时间: " << duration.count() / 1000.0 << " ms" << endl;
    cout << "最大误差: " << max_error << endl;
    cout << "中心点值: " << u_numerical[N / 2][N / 2] << endl;

    // 清理资源
    fftw_destroy_plan(plan_forward);
    fftw_destroy_plan(plan_backward);
    fftw_free(f);
    fftw_free(f_hat);
    fftw_free(u_hat);
    fftw_free(u);

    return 0;
}
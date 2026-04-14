#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <fftw3.h>

int main() {
    // 参数设置
    int N = 128;  // 空间离散点数
    double L = 2.0 * M_PI;  // 空间定义域长度 [0, 2pi]
    double dx = L / N;  // 空间步长
    double dt = 0.01;  // 时间步长
    double T = 1.0;  // 总时间
    int nt = (int)(T / dt);  // 时间步数

    // 分配数组
    double* x = (double*)malloc(N * sizeof(double));  // 空间网格
    double* u = (double*)malloc(N * sizeof(double));  // 当前解
    double* k = (double*)malloc(N * sizeof(double));  // 波数
    double* k2 = (double*)malloc(N * sizeof(double));  // 波数的平方
    double* u_xx = (double*)malloc(N * sizeof(double));  // u_xx

    // FFTW 相关数组
    fftw_complex* u_hat = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));  // 傅里叶系数
    fftw_complex* u_xx_hat = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));  // u_xx 的傅里叶系数

    // FFTW 计划
    fftw_plan fft_plan = fftw_plan_dft_1d(N, u_hat, u_hat, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan ifft_plan = fftw_plan_dft_1d(N, u_xx_hat, u_xx_hat, FFTW_BACKWARD, FFTW_ESTIMATE);

    // 初始化空间网格和初始条件
    for (int j = 0; j < N; j++) {
        x[j] = j * dx;  // x_j = j * (2pi / N)
        u[j] = sin(x[j]);  // u(x, 0) = sin(x)
    }

    // 初始化波数 k
    for (int j = 0; j < N; j++) {
        int k_idx = (j <= N / 2) ? j : j - N;  // 波数范围 [-N/2, N/2-1]
        k[j] = k_idx * (2.0 * M_PI / L);  // 物理波数
        k2[j] = k[j] * k[j];  // 波数的平方
    }

    // 时间推进
    for (int n = 0; n < nt; n++) {
        // 1. 将当前解 u 复制到 FFTW 输入数组
        for (int j = 0; j < N; j++) {
            u_hat[j][0] = u[j];  // 实部
            u_hat[j][1] = 0.0;   // 虚部
        }

        // 2. 傅里叶变换：u -> u_hat
        fftw_execute(fft_plan);

        // 3. 计算 u_xx 的傅里叶系数：u_xx_hat = -k^2 * u_hat
        for (int j = 0; j < N; j++) {
            u_xx_hat[j][0] = -k2[j] * u_hat[j][0];  // 实部
            u_xx_hat[j][1] = -k2[j] * u_hat[j][1];  // 虚部
        }

        // 4. 逆傅里叶变换：u_xx_hat -> u_xx
        fftw_execute(ifft_plan);

        // 5. 提取 u_xx 并归一化（FFTW 的逆变换需要除以 N）
        for (int j = 0; j < N; j++) {
            u_xx[j] = u_xx_hat[j][0] / N;  // 只取实部（虚部应接近 0）
        }

        // 6. 时间推进：u = u + dt * u_xx
        for (int j = 0; j < N; j++) {
            u[j] += dt * u_xx[j];
        }
    }

    // 计算精确解并输出结果
    FILE* fp = fopen("result.txt", "w");
    for (int j = 0; j < N; j++) {
        double u_exact = sin(x[j]) * exp(-T);
        fprintf(fp, "%f %f %f\n", x[j], u[j], u_exact);
    }
    fclose(fp);

    // 计算最大误差
    double max_error = 0.0;
    for (int j = 0; j < N; j++) {
        double u_exact = sin(x[j]) * exp(-T);
        double error = fabs(u[j] - u_exact);
        if (error > max_error) max_error = error;
    }
    printf("Maximum error at t = %f: %f\n", T, max_error);

    // 释放内存
    free(x);
    free(u);
    free(k);
    free(k2);
    free(u_xx);
    fftw_free(u_hat);
    fftw_free(u_xx_hat);
    fftw_destroy_plan(fft_plan);
    fftw_destroy_plan(ifft_plan);

    return 0;
}
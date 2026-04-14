#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include <fftw3.h>

#define PI 3.14159265358979323846

// 计算 f(x) = sin(x) + sin^2(x)
double f_function(double x) {
    double sin_x = sin(x);
    return sin_x + sin_x * sin_x;
}

// 精确解 u(x) = sin(x)
double u_exact(double x) {
    return sin(x);
}

// 计算 L_inf 范数误差
double compute_linf_error(double* u, double* u_star, int N) {
    double max_error = 0.0;
    for (int i = 0; i < N; i++) {
        double error = fabs(u[i] - u_star[i]);
        if (error > max_error) max_error = error;
    }
    return max_error;
}

int main() {
    // 参数设置
    int N = 64;                     // 网格点数
    double beta = 0.001;            // 梯度下降步长（满足 beta < 8/N^2）
    int max_iter = 100000;          // 最大迭代次数
    double epsilon = 1e-9;          // 容许误差
    double L = 2.0 * PI;            // 区间长度 [0, 2π)

    // 分配内存
    double* x = (double*)malloc(N * sizeof(double));           // 网格点 x_j
    double* f = (double*)malloc(N * sizeof(double));           // f(x_j)
    double* u = (double*)malloc(N * sizeof(double));           // 数值解 u_j
    double* u_sq = (double*)malloc(N * sizeof(double));        // u_j^2
    double* u_star = (double*)malloc(N * sizeof(double));      // 精确解 u^*(x_j)
    double* k = (double*)malloc(N * sizeof(double));           // 频率编号 k

    fftw_complex* u_hat = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));  // 频域 u_hat
    fftw_complex* f_hat = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));  // 频域 f_hat
    fftw_complex* u_sq_hat = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex)); // 频域 u_sq_hat
    fftw_complex* grad = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));   // 梯度 grad

    // FFTW 计划
    fftw_plan plan_forward = fftw_plan_dft_r2c_1d(N, u, u_hat, FFTW_ESTIMATE);
    fftw_plan plan_backward = fftw_plan_dft_c2r_1d(N, u_hat, u, FFTW_ESTIMATE);
    fftw_plan plan_f_forward = fftw_plan_dft_r2c_1d(N, f, f_hat, FFTW_ESTIMATE);
    fftw_plan plan_usq_forward = fftw_plan_dft_r2c_1d(N, u_sq, u_sq_hat, FFTW_ESTIMATE);

    // 初始化网格点 x_j 和频率 k
    for (int i = 0; i < N; i++) {
        x[i] = L * i / N;  // x_j = 2πj/N
        if (i < N / 2) {
            k[i] = (double)i;  // 前半部分 k = 0, 1, ..., N/2-1
        }
        else {
            k[i] = (double)(i - N);  // 后半部分 k = -N/2, ..., -1
        }
    }

    // 初始化 f(x_j) 和精确解 u^*(x_j)
    for (int i = 0; i < N; i++) {
        f[i] = f_function(x[i]);
        u_star[i] = u_exact(x[i]);
    }

    // 计算 f_hat
    fftw_execute(plan_f_forward);

    // 初始化 u 和 u_hat 为 0
    for (int i = 0; i < N; i++) {
        u[i] = 0.0;
        u_hat[i] = 0.0 + 0.0 * I;
    }

    // 梯度下降迭代
    int iter = 0;
    double error = 1.0;
    while (iter < max_iter && error > epsilon) {
        // 计算 u_j^2
        for (int i = 0; i < N; i++) {
            u_sq[i] = u[i] * u[i];
        }

        // 计算 u_hat 和 u_sq_hat
        fftw_execute(plan_forward);      // u -> u_hat
        fftw_execute(plan_usq_forward);  // u_sq -> u_sq_hat

        // 计算梯度 grad = k^2 * u_hat + u_sq_hat - f_hat
        for (int i = 0; i < N; i++) {
            grad[i] = k[i] * k[i] * u_hat[i] + u_sq_hat[i] - f_hat[i];
            u_hat[i] = u_hat[i] - beta * grad[i];  // 更新 u_hat
        }

        // 修正 u_hat[0] 以满足边界条件 u(0) = u(2π) = 0
        fftw_complex sum = 0.0 + 0.0 * I;
        for (int i = 1; i < N; i++) {
            sum += u_hat[i];
        }
        u_hat[0] = -sum;

        // 逆变换回物理空间
        fftw_execute(plan_backward);
        for (int i = 0; i < N; i++) {
            u[i] /= N;  // FFTW 逆变换需要除以 N
        }

        // 计算误差
        error = compute_linf_error(u, u_star, N);
        iter++;

        // 每 10000 次迭代输出一次误差
        if (iter % 10000 == 0) {
            printf("Iteration %d, L_inf error = %e\n", iter, error);
        }
    }

    // 输出最终结果
    printf("Final result after %d iterations:\n", iter);
    printf("L_inf error = %e\n", error);

    // 释放内存和 FFTW 计划
    free(x);
    free(f);
    free(u);
    free(u_sq);
    free(u_star);
    free(k);
    fftw_free(u_hat);
    fftw_free(f_hat);
    fftw_free(u_sq_hat);
    fftw_free(grad);
    fftw_destroy_plan(plan_forward);
    fftw_destroy_plan(plan_backward);
    fftw_destroy_plan(plan_f_forward);
    fftw_destroy_plan(plan_usq_forward);
    fftw_cleanup();

    return 0;
}
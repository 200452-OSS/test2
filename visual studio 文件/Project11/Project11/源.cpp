#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <complex.h>
#include <fftw3.h>

#define PI 3.141592653589793
#define N 64                    // 空间离散点数
#define L 2.0                   // 区间长度 [0, 2)
#define T_FINAL 1.0             // 最终时间
#define ALPHA (1.0 / (PI * PI)) // 方程系数

// 精确解 u(x,t) = sin(πx) * exp(-t)
double exact_solution(double x, double t) {
    return sin(PI * x) * exp(-t);
}

// 初始化初始条件 u(x,0) = sin(πx)
void init_initial_condition(double* u) {
    for (int j = 0; j < N; j++) {
        double x = L * j / N;
        u[j] = sin(PI * x);
    }
}

// 一阶向前差分 (FDF1)
void time_step_fdf1(fftw_complex* u_hat, double tau, fftw_plan plan_forward, fftw_plan plan_backward) {
    double* u = (double*)fftw_malloc(sizeof(double) * N);
    fftw_execute_dft_c2r(plan_backward, u_hat, u); // 频域 -> 物理空间

    // 计算空间导数 (频域)
    for (int k = 0; k < N; k++) {
        int mode = (k <= N / 2) ? k : k - N;
        double k_squared = mode * mode;
        u_hat[k] *= (1.0 - tau * ALPHA * k_squared); // 更新频域解
    }

    fftw_free(u);
}

// 四阶龙格-库塔 (RK4)
void time_step_rk4(fftw_complex* u_hat, double tau, fftw_plan plan_forward, fftw_plan plan_backward) {
    fftw_complex* k1 = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex* k2 = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex* k3 = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex* k4 = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex* temp = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * N);

    // k1 = -ALPHA * k^2 * u_hat
    for (int k = 0; k < N; k++) {
        int mode = (k <= N / 2) ? k : k - N;
        double k_squared = mode * mode;
        k1[k] = -ALPHA * k_squared * u_hat[k];
    }

    // k2 = -ALPHA * k^2 * (u_hat + tau/2 * k1)
    for (int k = 0; k < N; k++) {
        temp[k] = u_hat[k] + 0.5 * tau * k1[k];
    }
    for (int k = 0; k < N; k++) {
        int mode = (k <= N / 2) ? k : k - N;
        double k_squared = mode * mode;
        k2[k] = -ALPHA * k_squared * temp[k];
    }

    // k3 = -ALPHA * k^2 * (u_hat + tau/2 * k2)
    for (int k = 0; k < N; k++) {
        temp[k] = u_hat[k] + 0.5 * tau * k2[k];
    }
    for (int k = 0; k < N; k++) {
        int mode = (k <= N / 2) ? k : k - N;
        double k_squared = mode * mode;
        k3[k] = -ALPHA * k_squared * temp[k];
    }

    // k4 = -ALPHA * k^2 * (u_hat + tau * k3)
    for (int k = 0; k < N; k++) {
        temp[k] = u_hat[k] + tau * k3[k];
    }
    for (int k = 0; k < N; k++) {
        int mode = (k <= N / 2) ? k : k - N;
        double k_squared = mode * mode;
        k4[k] = -ALPHA * k_squared * temp[k];
    }

    // 更新 u_hat
    for (int k = 0; k < N; k++) {
        u_hat[k] += tau * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]) / 6.0;
    }

    fftw_free(k1); fftw_free(k2); fftw_free(k3); fftw_free(k4); fftw_free(temp);
}

// 四阶向后差分 (BDF4)
void time_step_bdf4(fftw_complex** u_hat_history, double tau, int step, fftw_plan plan_forward, fftw_plan plan_backward) {
    if (step < 4) {
        // 前4步用RK4初始化
        time_step_rk4(u_hat_history[step], tau, plan_forward, plan_backward);
        return;
    }

    // BDF4系数
    double alpha[5] = { 25.0 / 12.0, -4.0, 3.0, -4.0 / 3.0, 1.0 / 4.0 };

    // 计算右端项: tau * (-ALPHA * k^2 * u_hat^{n+1})
    for (int k = 0; k < N; k++) {
        int mode = (k <= N / 2) ? k : k - N;
        double k_squared = mode * mode;
        fftw_complex rhs = 0;
        for (int i = 1; i <= 4; i++) {
            rhs += alpha[i] * u_hat_history[step - i][k];
        }
        u_hat_history[step][k] = rhs / (alpha[0] + tau * ALPHA * k_squared);
    }
}

// 计算无穷范数误差
double compute_error(double* u, double t) {
    double error = 0.0;
    for (int j = 0; j < N; j++) {
        double x = L * j / N;
        double exact = exact_solution(x, t);
        error = fmax(error, fabs(u[j] - exact));
    }
    return error;
}

int main() {
    // 分配内存
    double* u = (double*)fftw_malloc(sizeof(double) * N);
    fftw_complex* u_hat = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex* u_hat_history[5]; // BDF4需要历史数据

    // 创建FFTW计划
    fftw_plan plan_forward = fftw_plan_dft_r2c_1d(N, u, u_hat, FFTW_ESTIMATE);
    fftw_plan plan_backward = fftw_plan_dft_c2r_1d(N, u_hat, u, FFTW_ESTIMATE);

    // 初始化
    init_initial_condition(u);
    fftw_execute(plan_forward);

    // 选择时间离散方法 (FDF1, RK4, BDF4)
    int method = 2; // 0:FDF1, 1:RK4, 2:BDF4
    double tau = 0.001;
    int steps = (int)(T_FINAL / tau);

    // BDF4初始化历史数据
    if (method == 2) {
        for (int i = 0; i < 5; i++) {
            u_hat_history[i] = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * N);
            if (i == 0) {
                for (int k = 0; k < N; k++) u_hat_history[0][k] = u_hat[k];
            }
        }
    }

    // 时间步进
    for (int n = 0; n < steps; n++) {
        double t = n * tau;

        switch (method) {
        case 0: // FDF1
            time_step_fdf1(u_hat, tau, plan_forward, plan_backward);
            break;
        case 1: // RK4
            time_step_rk4(u_hat, tau, plan_forward, plan_backward);
            break;
        case 2: // BDF4
            for (int k = 0; k < N; k++) u_hat_history[4][k] = u_hat[k];
            time_step_bdf4(u_hat_history, tau, n, plan_forward, plan_backward);
            for (int k = 0; k < N; k++) u_hat[k] = u_hat_history[4][k];
            break;
        }
    }

    // 计算最终误差
    fftw_execute(plan_backward);
    for (int j = 0; j < N; j++) u[j] /= N; // FFTW归一化
    double error = compute_error(u, T_FINAL);
    printf("Final error (L∞ norm): %.6e\n", error);

    // 释放内存
    fftw_destroy_plan(plan_forward);
    fftw_destroy_plan(plan_backward);
    fftw_free(u); fftw_free(u_hat);
    if (method == 2) {
        for (int i = 0; i < 5; i++) fftw_free(u_hat_history[i]);
    }

    return 0;
}
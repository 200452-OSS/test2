#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <fftw3.h>

#define PI 3.14159265358979323846
#define N 64                  // 空间点数
#define L 2.0                 // 空间范围 [0, L)
#define T 1.0                 // 总时间
#define DT 0.01               // 时间步长
#define NSTEPS (int)(T/DT)    // 时间步数

// 精确解
double exact_solution(double x, double t) {
    return sin(PI * x) * exp(-t);
}

int main() {
    int i, j;
    double x, t = 0.0;
    double* u, * u_hat, * k, * u_exact;
    double dx = L / N;

    // 分配内存
    u = (double*)fftw_malloc(sizeof(double) * N);
    u_hat = (double*)fftw_malloc(sizeof(double) * N);
    u_exact = (double*)fftw_malloc(sizeof(double) * N);
    k = (double*)malloc(sizeof(double) * N);

    // 创建FFT计划
    fftw_plan forward, backward;
    forward = fftw_plan_r2r_1d(N, u, u_hat, FFTW_R2HC, FFTW_ESTIMATE);
    backward = fftw_plan_r2r_1d(N, u_hat, u, FFTW_HC2R, FFTW_ESTIMATE);

    // 初始化波数k
    for (i = 0; i < N; i++) {
        if (i <= N / 2) {
            k[i] = 2.0 * PI * i / L;
        }
        else {
            k[i] = 2.0 * PI * (i - N) / L;
        }
    }

    // 初始条件
    for (i = 0; i < N; i++) {
        x = i * dx;
        u[i] = sin(PI * x);
        u_exact[i] = exact_solution(x, t);
    }

    // 保存初始误差
    double max_error = 0.0;
    for (i = 0; i < N; i++) {
        double err = fabs(u[i] - u_exact[i]);
        if (err > max_error) max_error = err;
    }
    printf("Initial max error: %e\n", max_error);

    // 时间推进 - 使用RK4方法
    for (j = 0; j < NSTEPS; j++) {
        t += DT;

        // RK4步骤
        double* k1, * k2, * k3, * k4, * temp;
        k1 = (double*)fftw_malloc(sizeof(double) * N);
        k2 = (double*)fftw_malloc(sizeof(double) * N);
        k3 = (double*)fftw_malloc(sizeof(double) * N);
        k4 = (double*)fftw_malloc(sizeof(double) * N);
        temp = (double*)fftw_malloc(sizeof(double) * N);

        // k1 = rhs(u)
        for (i = 0; i < N; i++) temp[i] = u[i];
        fftw_execute(forward);
        for (i = 0; i < N; i++) u_hat[i] *= -k[i] * k[i] / (PI * PI);
        fftw_execute(backward);
        for (i = 0; i < N; i++) k1[i] = u[i] / N;

        // k2 = rhs(u + dt*k1/2)
        for (i = 0; i < N; i++) temp[i] = u[i] + DT * k1[i] / 2;
        fftw_execute(forward);
        for (i = 0; i < N; i++) u_hat[i] *= -k[i] * k[i] / (PI * PI);
        fftw_execute(backward);
        for (i = 0; i < N; i++) k2[i] = u[i] / N;

        // k3 = rhs(u + dt*k2/2)
        for (i = 0; i < N; i++) temp[i] = u[i] + DT * k2[i] / 2;
        fftw_execute(forward);
        for (i = 0; i < N; i++) u_hat[i] *= -k[i] * k[i] / (PI * PI);
        fftw_execute(backward);
        for (i = 0; i < N; i++) k3[i] = u[i] / N;

        // k4 = rhs(u + dt*k3)
        for (i = 0; i < N; i++) temp[i] = u[i] + DT * k3[i];
        fftw_execute(forward);
        for (i = 0; i < N; i++) u_hat[i] *= -k[i] * k[i] / (PI * PI);
        fftw_execute(backward);
        for (i = 0; i < N; i++) k4[i] = u[i] / N;

        // 更新u
        for (i = 0; i < N; i++) {
            u[i] += DT * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6;
        }

        fftw_free(k1); fftw_free(k2); fftw_free(k3); fftw_free(k4); fftw_free(temp);
    }

    // 计算最终误差
    max_error = 0.0;
    for (i = 0; i < N; i++) {
        x = i * dx;
        u_exact[i] = exact_solution(x, t);
        double err = fabs(u[i] - u_exact[i]);
        if (err > max_error) max_error = err;
    }
    printf("Final max error (RK4): %e\n", max_error);

    // 清理
    fftw_destroy_plan(forward);
    fftw_destroy_plan(backward);
    fftw_free(u);
    fftw_free(u_hat);
    fftw_free(u_exact);
    free(k);

    return 0;
}
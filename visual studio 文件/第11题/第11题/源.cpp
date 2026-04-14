#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <fftw3.h>
#include <time.h>

void numerical_solution(int M);  // M 是网格大小

//int main() {
//    int N0[3] = { 8, 16, 32 };  
//    for (int i = 0; i < 3; i++) {
//        int M = 30 * N0[i];  // 网格大小 = 30 * N
//        numerical_solution(M);
//    }
//    return 0;
//}
int main() {
        int M = 30 * 8;  // 网格大小 = 30 * N
        numerical_solution(M);
        return 0;
}

void numerical_solution(int M) {
    double tau, gamma, *kx, *ky, dt, error, E;
    int N_max, n;
    double M_PI = 3.141592653589793;
    double q = 2 * cos(M_PI / 12.0);
    fftw_complex* phi, * phi_fft, * phiold, * phiold_fft, * phi_q, * phi_q_fft, * phi_h, * phi_h_fft;
    fftw_complex* A_phi, * A_phi_fft,  *phi_4, *phi_4_fft;
    clock_t start, end;
    double cpu_time_used;
    double L_value = 30.0;
    tau = -0.01;        // 修正参数 τ
    gamma = 1.0;        // 修正参数 γ
    N_max = 2000;
    dt = 0.1;

    kx = (double*)malloc(M * sizeof(double));
    ky = (double*)malloc(M * sizeof(double));
    phi = fftw_alloc_complex(M * M);
    phi_fft = fftw_alloc_complex(M * M);
    phiold = fftw_alloc_complex(M * M);
    phiold_fft = fftw_alloc_complex(M * M);
    phi_q = fftw_alloc_complex(M * M);
    phi_q_fft = fftw_alloc_complex(M * M);
    phi_h = fftw_alloc_complex(M * M);
    phi_h_fft = fftw_alloc_complex(M * M);
    A_phi = fftw_alloc_complex(M * M);
    A_phi_fft = fftw_alloc_complex(M * M);
    phi_4 = fftw_alloc_complex(M * M);
    phi_4_fft = fftw_alloc_complex(M * M);
    // 初始化傅里叶系数为0
    for (int i = 0; i < M * M; i++) {
        phi_fft[i][0] = 0.0;
        phi_fft[i][1] = 0.0;
    }

    // 设置晶体近似法初值（24个模式）
    phi_fft[30 * M + 0][0] = 0.03;
    phi_fft[(M - 30) * M + 0][0] = 0.03;
    phi_fft[0 * M + 30][0] = 0.03;
    phi_fft[0 * M + (M - 30)][0] = 0.03;

    phi_fft[26 * M + 15][0] = 0.03;
    phi_fft[(M - 26) * M + (M - 15)][0] = 0.03;
    phi_fft[15 * M + 26][0] = 0.03;
    phi_fft[(M - 15) * M + (M - 26)][0] = 0.03;

    phi_fft[(M - 15) * M + 26][0] = 0.03;
    phi_fft[15 * M + (M - 26)][0] = 0.03;
    phi_fft[(M - 26) * M + 15][0] = 0.03;
    phi_fft[26 * M + (M - 15)][0] = 0.03;

    phi_fft[41 * M + 41][0] = 0.03;
    phi_fft[(M - 41) * M + (M - 41)][0] = 0.03;
    phi_fft[(M - 41) * M + 41][0] = 0.03;
    phi_fft[41 * M + (M - 41)][0] = 0.03;

    phi_fft[56 * M + 15][0] = 0.03;
    phi_fft[(M - 56) * M + (M - 15)][0] = 0.03;
    phi_fft[15 * M + 56][0] = 0.03;
    phi_fft[(M - 15) * M + (M - 56)][0] = 0.03;

    phi_fft[(M - 15) * M + 56][0] = 0.03;
    phi_fft[15 * M + (M - 56)][0] = 0.03;
    phi_fft[(M - 56) * M + 15][0] = 0.03;
    phi_fft[56 * M + (M - 15)][0] = 0.03;

    // 定义k数组（波数索引）
    for (int i = 0;i < M;i++)
    {
        if (i < M / 2)
        {
            kx[i] = i / 30.0;
            ky[i] = i / 30.0;
        }
        else {
            kx[i] = (i - M) / 30.0;
            ky[i] = (i - M) / 30.0;
        }
    }

    start = clock();
    fftw_plan plan_phi_q_forward = fftw_plan_dft_2d(M, M, phi_q, phi_q_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_phi_h_forward = fftw_plan_dft_2d(M, M, phi_h, phi_h_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_phi_4_forward = fftw_plan_dft_2d(M, M, phi_4, phi_4_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_phi_backward = fftw_plan_dft_2d(M, M, phi_fft, phi, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_plan plan_phiold_backward = fftw_plan_dft_2d(M, M, phiold_fft, phiold, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_plan plan_A_phi_forward = fftw_plan_dft_2d(M, M, A_phi, A_phi_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_A_phi_backward = fftw_plan_dft_2d(M, M, A_phi_fft, A_phi, FFTW_BACKWARD, FFTW_ESTIMATE);
    n = 0;
    for (int iter = 0; iter < N_max; iter++) {
        n++;
        // 保存上一步的phi_fft
        for (int i = 0; i < M * M; i++) {
            phiold_fft[i][0] = phi_fft[i][0];
            phiold_fft[i][1] = phi_fft[i][1];
        }

        fftw_execute(plan_phiold_backward);

        for (int j = 0;j < M * M;j++)
        {
            phi_q[j][0] = phiold[j][0] * phiold[j][0] - phiold[j][1] * phiold[j][1];
            phi_q[j][1] = 2 * phiold[j][0] * phiold[j][1];
            phi_h[j][0] = phiold[j][0] * phiold[j][0] * phiold[j][0] - 3 * phiold[j][0] * phiold[j][1] * phiold[j][1];
            phi_h[j][1] = 3 * phiold[j][0] * phiold[j][0] * phiold[j][1] - phiold[j][1] * phiold[j][1] * phiold[j][1];
        }

        // 转换到傅里叶空间
        fftw_execute(plan_phi_q_forward);
        fftw_execute(plan_phi_h_forward);

        for (int j = 0;j < M * M;j++)
        {
            phi_q_fft[j][0] = phi_q_fft[j][0] / (M * M);
            phi_q_fft[j][1] = phi_q_fft[j][1] / (M * M);
            phi_h_fft[j][0] = phi_h_fft[j][0] / (M * M);
            phi_h_fft[j][1] = phi_h_fft[j][1] / (M * M);
        }

        // 更新傅里叶系数
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < M; j++) {
                int idx = i * M + j;
                double kx_phys = kx[i];
                double ky_phys = ky[j];
                double k2 = kx_phys * kx_phys + ky_phys * ky_phys;

                double linear_factor = (k2 - 1.0) * (k2 - 1.0) * (k2 - q * q) * (k2 - q * q);

                // 更新公式（直接使用傅里叶系数）
                double denom = 1.0 + dt * linear_factor;
                phi_fft[idx][0] = (phiold_fft[idx][0] + dt * tau * phiold_fft[idx][0] + dt * gamma * phi_q_fft[idx][0] - dt * phi_h_fft[idx][0]) / denom;
                phi_fft[idx][1] = (phiold_fft[idx][1] + dt * tau * phiold_fft[idx][1] + dt * gamma * phi_q_fft[idx][1] - dt * phi_h_fft[idx][1]) / denom;
            }
        }

        // 零均值约束
        phi_fft[0][0] = 0.0;
        phi_fft[0][1] = 0.0;

     
        error = 0;
        for (int j = 0;j < M * M;j++)
        {
            if (error < (fabs((phi_fft[j][0] - phiold_fft[j][0])) / dt))
            {
                error = fabs((phi_fft[j][0] - phiold_fft[j][0])) / dt;
            }
        }
        if (error < 1e-6)
        {
            break;
        }
    }
    printf("误差为：%.6e", error);
    end = clock();
    cpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;

    for (int j = 0;j < M * M;j++)
    {
        phi_q[j][0] = phiold[j][0] * phiold[j][0] - phiold[j][1] * phiold[j][1];
        phi_q[j][1] = 2 * phiold[j][0] * phiold[j][1];
        phi_h[j][0] = phiold[j][0] * phiold[j][0] * phiold[j][0] - 3 * phiold[j][0] * phiold[j][1] * phiold[j][1];
        phi_h[j][1] = 3 * phiold[j][0] * phiold[j][0] * phiold[j][1] - phiold[j][1] * phiold[j][1] * phiold[j][1];
        phi_4[j][0] = phiold[j][0] * phiold[j][0] * phiold[j][0] * phiold[j][0] - 6 * phiold[j][0] * phiold[j][0] * phiold[j][1] * phiold[j][1] + phiold[j][1] * phiold[j][1] * phiold[j][1] * phiold[j][1];
        phi_4[j][1] = 4 * phiold[j][0] * phiold[j][0] * phiold[j][0] * phiold[j][1] - 4 * phiold[j][0] * phiold[j][1] * phiold[j][1] * phiold[j][1];
    }


    for (int i = 0; i < M; i++) {
        for (int j = 0; j < M; j++) {
            int idx = i * M + j;
            double kx_phys =kx[i];
            double ky_phys = ky[j];
            double k2 = kx_phys * kx_phys + ky_phys * ky_phys;
            double factor = (k2 - 1.0) * (k2 - q * q);
            A_phi_fft[idx][0] = factor * phi_fft[idx][0];
            A_phi_fft[idx][1] = factor * phi_fft[idx][1];
        }
    }

    fftw_execute(plan_A_phi_backward);

    for (int i = 0;i < M *M;i++)
    {
        A_phi[i][0] = A_phi[i][0] * A_phi[i][0] - A_phi[i][1] * A_phi[i][1];
        A_phi[i][1] = 2 * A_phi[i][0] * A_phi[i][1];
    }

    fftw_execute(plan_A_phi_forward);
    fftw_execute(plan_phi_h_forward);
    fftw_execute(plan_phi_q_forward);
    fftw_execute(plan_phi_4_forward);

    E = (1.0 / (M * M)) * ( 0.5 * A_phi_fft[0][0] -(tau / 2.0) * phi_q_fft[0][0] -(gamma / 3.0) * phi_h_fft[0][0] +(1.0 / 4.0) * phi_4_fft[0][0] );
    printf("M: %d, 迭代次数: %d, 运行时间: %.3f s, 误差：%.3e, 能量: %.6e\n",
        M, n, cpu_time_used, error, E);


    //FILE *fp = fopen("晶体近似.txt", "w");

    //if (fp == NULL) {
    //    perror("Cannot open file");
    //    exit(1);
    //}

    //for(int i=0;i<M;i++)
    //{
    //    for(int j=0;j<M;j++)
    //    {
    //        fprintf(fp,"%lf\t\n",phi[i*M+j][0]);
    //    }
    //}

    //fclose(fp);

    fftw_destroy_plan(plan_phi_q_forward);
    fftw_destroy_plan(plan_phi_h_forward);
    fftw_destroy_plan(plan_A_phi_forward);
    fftw_destroy_plan(plan_phi_backward);
    fftw_destroy_plan(plan_phiold_backward);
    fftw_destroy_plan(plan_A_phi_backward);
    fftw_destroy_plan(plan_phi_4_forward);

    fftw_free(phi);
    fftw_free(phi_fft);
    fftw_free(phiold);
    fftw_free(phiold_fft);
    fftw_free(phi_q);
    fftw_free(phi_q_fft);
    fftw_free(phi_h);
    fftw_free(phi_h_fft);
    fftw_free(A_phi);
    fftw_free(A_phi_fft);
    fftw_free(phi_4);
    fftw_free(phi_4_fft);

    free(kx);
    free(ky);
}
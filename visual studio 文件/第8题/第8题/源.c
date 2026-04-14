#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<fftw3.h>
#include<time.h>

void numerical_solution(int N);

int main()
{
    int N, n;
    N = 5;

    for (int i = 0; i < N; i++)
    {
        n = pow(2, i + 2);
        numerical_solution(n);
    }

    return 0;
}

void numerical_solution(int N)
{
    double L, h, tau, gamma, * kx, * ky, dt, error, E;
    double M_PI = 3.141592653589793;
    int N_max, n;
    fftw_complex* phi, * phi_fft, * phiold, * phiold_fft, * phi_q, * phi_q_fft, * phi_h, * phi_h_fft, * phi_4, * phi_4_fft, * A_phi, * A_phi_fft;
    clock_t start, end;
    double cpu_time_used;
    L = 2.0 * M_PI;
    h = L / N;
    tau = -0.2;
    gamma = 1.0;
    N_max = 2000;
    dt = 0.1;

    double B11 = 1.0, B12 = 0.5, B21 = 0.0, B22 = sqrt(3) / 2.0;

    kx = (double*)malloc(N * N * sizeof(double));
    ky = (double*)malloc(N * N * sizeof(double));
    phi = fftw_alloc_complex(N * N);
    phi_fft = fftw_alloc_complex(N * N);
    phiold = fftw_alloc_complex(N * N);
    phiold_fft = fftw_alloc_complex(N * N);
    phi_q = fftw_alloc_complex(N * N);
    phi_q_fft = fftw_alloc_complex(N * N);
    phi_h = fftw_alloc_complex(N * N);
    phi_h_fft = fftw_alloc_complex(N * N);
    phi_4 = fftw_alloc_complex(N * N);
    phi_4_fft = fftw_alloc_complex(N * N);
    A_phi = fftw_alloc_complex(N * N);
    A_phi_fft = fftw_alloc_complex(N * N);

    for (int i = 0; i < N * N; i++)
    {
        phi_fft[i][0] = 0.0;
        phi_fft[i][1] = 0.0;
    }
    phi_fft[1][0] = 0.3;            
    phi_fft[N - 1][0] = 0.3;         
    phi_fft[N][0] = 0.3;            
    phi_fft[N * (N - 1)][0] = 0.3;   
    phi_fft[(N - 1) * N + 1][0] = 0.3; 
    phi_fft[2 * N - 1][0] = 0.3;     


    for (int i = 0; i < N; i++) {
        double orig_kx = (i < N / 2) ? i : i - N;
        for (int j = 0; j < N; j++) {
            double orig_ky = (j < N / 2) ? j : j - N;
            int idx = i * N + j;
            kx[idx] = B11 * orig_kx + B12 * orig_ky;
            ky[idx] = B21 * orig_kx + B22 * orig_ky;
        }
    }

    start = clock();

    fftw_plan plan_phi_q_forward = fftw_plan_dft_2d(N, N, phi_q, phi_q_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_phi_h_forward = fftw_plan_dft_2d(N, N, phi_h, phi_h_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_phi_4_forward = fftw_plan_dft_2d(N, N, phi_4, phi_4_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_A_phi_forward = fftw_plan_dft_2d(N, N, A_phi, A_phi_fft, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_phi_backword = fftw_plan_dft_2d(N, N, phi_fft, phi, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_plan plan_phiold_backword = fftw_plan_dft_2d(N, N, phiold_fft, phiold, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_plan plan_A_phi_backword = fftw_plan_dft_2d(N, N, A_phi_fft, A_phi, FFTW_BACKWARD, FFTW_ESTIMATE);

    n = 0;
    for (int iter = 0; iter < N_max; iter++)
    {
        n++;
        for (int j = 0; j < N * N; j++)
        {
            phiold_fft[j][0] = phi_fft[j][0];
            phiold_fft[j][1] = phi_fft[j][1];
        }

        fftw_execute(plan_phiold_backword);

        for (int j = 0; j < N * N; j++)
        {
            phi_q[j][0] = phiold[j][0] * phiold[j][0];
            phi_h[j][0] = phiold[j][0] * phiold[j][0] * phiold[j][0];
            phi_q[j][1] = 0.0; 
            phi_h[j][1] = 0.0;
        }

        fftw_execute(plan_phi_q_forward);
        fftw_execute(plan_phi_h_forward);

        for (int j = 0; j < N * N; j++)
        {
            phi_q_fft[j][0] /= (N * N);
            phi_q_fft[j][1] /= (N * N);
            phi_h_fft[j][0] /= (N * N);
            phi_h_fft[j][1] /= (N * N);
        }

        for (int j = 0; j < N; j++)
        {
            for (int l = 0; l < N; l++)
            {
                int idx = j * N + l;
                double r1 = kx[idx];
                double r2 = ky[idx];
                double k_term = (1.0 - r1 * r1 - r2 * r2);
                double denominator = 1.0 + dt * (k_term * k_term);

                phi_fft[idx][0] = ((1 - dt * tau) * phiold_fft[idx][0] + dt * (gamma / 2.0 * phi_q_fft[idx][0] - 1.0 / 6.0 * phi_h_fft[idx][0])) / denominator;
                phi_fft[idx][1] = ((1 - dt * tau) * phiold_fft[idx][1] + dt * (gamma / 2.0 * phi_q_fft[idx][1] - 1.0 / 6.0 * phi_h_fft[idx][1])) / denominator;
            }
        }

        phi_fft[0][0] = 0.0;
        phi_fft[0][1] = 0.0;

        fftw_execute(plan_phi_backword);

        error = 0.0;
        for (int j = 0; j < N * N; j++)
        {
            double diff = fabs(phi[j][0] - phiold[j][0]) / dt;
            if (diff > error) error = diff;
        }

        if (error < 1e-6) break;
    }

    end = clock();
    cpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;

    for (int j = 0; j < N * N; j++)
    {
        phi_q[j][0] = phi[j][0] * phi[j][0];
        phi_q[j][1] = phi[j][1] * phi[j][1];
        phi_h[j][0] = phi[j][0] * phi[j][0] * phi[j][0];
        phi_h[j][1] = phi[j][1] * phi[j][1] * phi[j][1];
        phi_4[j][0] = phi[j][0] * phi[j][0] * phi[j][0] * phi[j][0];
        phi_4[j][1] = phi[j][1] * phi[j][1] * phi[j][1] * phi[j][1];
    }

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            int idx = i * N + j;
            double r1 = kx[idx];
            double r2 = ky[idx];
            double factor = (1.0 - r1 * r1 - r2 * r2);
            A_phi_fft[idx][0] = factor * phi_fft[idx][0];
            A_phi_fft[idx][1] = factor * phi_fft[idx][1];
        }
    }

    fftw_execute(plan_A_phi_backword);
    for (int i = 0; i < N * N; i++) {
        A_phi[i][0] = A_phi[i][0] * A_phi[i][0]; 
    }
    fftw_execute(plan_A_phi_forward);
    fftw_execute(plan_phi_h_forward);
    fftw_execute(plan_phi_q_forward);
    fftw_execute(plan_phi_4_forward);

    E = (1.0 / (N * N)) * (0.5 * A_phi_fft[0][0] + (tau / 2.0) * phi_q_fft[0][0] - (gamma / 6.0) * phi_h_fft[0][0] + (1.0 / 24.0) * phi_4_fft[0][0]);

    printf("N: %d, 迭代次数: %d, 运行时间: %.6f s, 误差: %.6e, 能量: %.6e\n",
        N, n, cpu_time_used, error, E);
    FILE* fp = fopen("层状c2c.txt", "w");

    if (fp == NULL) {
        perror("Cannot open file");
        return 1;
    }

    for (int i = 0;i < N;i++)
    {
        for (int j = 0;j < N;j++)
        {
            fprintf(fp, "%lf\t%lf\t%lf\n", i * h, j * h, phi[i * N + j][0]);
        }
    }

    fclose(fp);

    fftw_destroy_plan(plan_phi_q_forward);
    fftw_destroy_plan(plan_phi_h_forward);
    fftw_destroy_plan(plan_phi_4_forward);
    fftw_destroy_plan(plan_A_phi_forward);
    fftw_destroy_plan(plan_phi_backword);
    fftw_destroy_plan(plan_phiold_backword);
    fftw_destroy_plan(plan_A_phi_backword);

    fftw_free(phi);
    fftw_free(phi_fft);
    fftw_free(phiold);
    fftw_free(phiold_fft);
    fftw_free(phi_q);
    fftw_free(phi_q_fft);
    fftw_free(phi_h);
    fftw_free(phi_h_fft);
    fftw_free(phi_4);
    fftw_free(phi_4_fft);
    fftw_free(A_phi);
    fftw_free(A_phi_fft);

    free(kx);
    free(ky);
}
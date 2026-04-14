#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<fftw3.h>
#include<time.h>

void numerical_solution(int N);

int main()
{
    int N, n;
    N = 7;

    for (int i = 0;i < N;i++)
    {
        n = pow(2, i + 2);
        numerical_solution(n);
    }

    return 0;
}

void numerical_solution(int N)
{
    double L, h, tau, gamma, * kx, * ky, dt, error, E, * phi, * phiold, * phi_q, * phi_h, * phi_4, * A_phi, * phi_new;
    double M_PI = 3.141592653589793;
    int N_max, N_complex, n;
    fftw_complex* phi_fft, * phiold_fft, * phi_q_fft, * phi_h_fft, * phi_4_fft, * A_phi_fft, * phi_old_fft, * phi_new_fft;
    clock_t start, end;
    double cpu_time_used;
    N_complex = N / 2 + 1;
    L = 2.0 * M_PI;
    h = L / N;
    tau = -0.2;
    gamma = 1.0; 
    N_max = 20000;
    dt = 0.1;

    kx = (double*)malloc(N * sizeof(double));
    ky = (double*)malloc(N_complex * sizeof(double));
    phi = (double*)malloc(N * N * sizeof(double));
    phiold = (double*)malloc(N * N * sizeof(double));
    phi_q = (double*)malloc(N * N * sizeof(double));
    phi_h = (double*)malloc(N * N * sizeof(double));
    phi_4 = (double*)malloc(N * N * sizeof(double));
    A_phi = (double*)malloc(N * N * sizeof(double));
    phi_new = (double*)malloc(N * N * sizeof(double));
    phi_fft = fftw_alloc_complex(N * N_complex);
    phiold_fft = fftw_alloc_complex(N * N_complex);
    phi_q_fft = fftw_alloc_complex(N * N_complex);
    phi_h_fft = fftw_alloc_complex(N * N_complex);
    phi_4_fft = fftw_alloc_complex(N * N_complex);
    A_phi_fft = fftw_alloc_complex(N * N_complex);
    phi_old_fft = fftw_alloc_complex(N * N_complex);
    phi_new_fft = fftw_alloc_complex(N * N_complex);

    for (int i = 0;i < N * N_complex;i++)
    {
        phi_fft[i][0] = 0.0;
        phi_fft[i][1] = 0.0;
    }

    int idx_10 = 1 * N_complex + 0;        
    int idx_0m1 = 0 * N_complex + (N - 1);
    int idx_01 = 0 * N_complex + 1;        
    int idx_1m1 = 1 * N_complex + (N - 1); 
    int idx_m11 = (N - 1) * N_complex + 1; 
    int idx_m10 = (N - 1) * N_complex + 0; 

    phi_fft[idx_10][0] = 0.3;   
    phi_fft[idx_01][0] = 0.3;   
    phi_fft[idx_m11][0] = 0.3;  
    phi_fft[idx_m10][0] = 0.3;  

    for (int i = 0;i < N;i++)
    {
        kx[i] = (i < N / 2) ? i : i - N; 
    }
    for (int i = 0;i < N_complex;i++)
    {
        ky[i] = (i <= N / 2) ? i : i - N; 
    }

    start = clock();

    fftw_plan plan_phi_q_forward = fftw_plan_dft_r2c_2d(N, N, phi_q, phi_q_fft, FFTW_ESTIMATE);
    fftw_plan plan_phi_h_forward = fftw_plan_dft_r2c_2d(N, N, phi_h, phi_h_fft, FFTW_ESTIMATE);
    fftw_plan plan_phi_4_forward = fftw_plan_dft_r2c_2d(N, N, phi_4, phi_4_fft, FFTW_ESTIMATE);
    fftw_plan plan_A_phi_forward = fftw_plan_dft_r2c_2d(N, N, A_phi, A_phi_fft, FFTW_ESTIMATE);

    fftw_plan plan_phi_backword = fftw_plan_dft_c2r_2d(N, N, phi_fft, phi, FFTW_ESTIMATE);
    fftw_plan plan_phiold_backword = fftw_plan_dft_c2r_2d(N, N, phiold_fft, phiold, FFTW_ESTIMATE);
    fftw_plan plan_A_phi_backword = fftw_plan_dft_c2r_2d(N, N, A_phi_fft, A_phi, FFTW_ESTIMATE);
    fftw_plan plan_phi_new_backword = fftw_plan_dft_c2r_2d(N, N, phi_new_fft, phi_new, FFTW_ESTIMATE);

    n = 0;
    for (int i = 0;i < N_max;i++)
    {
        n = n + 1;
        for (int j = 0;j < N * N_complex;j++)
        {
            phiold_fft[j][0] = phi_fft[j][0];
            phiold_fft[j][1] = phi_fft[j][1];
            phi_old_fft[j][0] = phi_fft[j][0];
            phi_old_fft[j][1] = phi_fft[j][1];
        }

        fftw_execute(plan_phiold_backword);

        for (int j = 0;j < N * N;j++)
        {
            phi_q[j] = phiold[j] * phiold[j];        
            phi_h[j] = phiold[j] * phiold[j] * phiold[j]; 
        }

        fftw_execute(plan_phi_q_forward);
        fftw_execute(plan_phi_h_forward);

        for (int j = 0;j < N * (N / 2 + 1);j++)
        {
            phi_q_fft[j][0] = phi_q_fft[j][0] / (N * N);
            phi_q_fft[j][1] = phi_q_fft[j][1] / (N * N);
            phi_h_fft[j][0] = phi_h_fft[j][0] / (N * N);
            phi_h_fft[j][1] = phi_h_fft[j][1] / (N * N);
        }

        for (int j = 0;j < N;j++)
        {
            for (int l = 0;l < N_complex;l++)
            {

                double k1 = kx[j];
                double k2 = ky[l];

                double kx_eff = k1 + 0.5 * k2;
                double ky_eff = (sqrt(3.0) / 2.0) * k2;

                double k_sq = kx_eff * kx_eff + ky_eff * ky_eff;

                double denom_factor = (1.0 - k_sq) * (1.0 - k_sq);

                phi_fft[j * N_complex + l][0] =
                    ((1 - dt * tau) * phi_old_fft[j * N_complex + l][0] +
                        dt * ((gamma / 2.0) * phi_q_fft[j * N_complex + l][0] -
                            (1.0 / 6.0) * phi_h_fft[j * N_complex + l][0])) /
                    (1.0 + dt * denom_factor);

                phi_fft[j * N_complex + l][1] =((1 - dt * tau) * phi_old_fft[j * N_complex + l][1] +dt * ((gamma / 2.0) * phi_q_fft[j * N_complex + l][1] - (1.0 / 6.0) * phi_h_fft[j * N_complex + l][1])) /
                    (1.0 + dt * denom_factor);
            }
        }

        phi_fft[0][0] = 0.0;
        phi_fft[0][1] = 0.0;

        for (int j = 0;j < N * N_complex;j++)
        {
            phi_new_fft[j][0] = phi_fft[j][0];
            phi_new_fft[j][1] = phi_fft[j][1];
        }

        fftw_execute(plan_phi_new_backword);

        error = 0;
        for (int j = 0;j < N * N;j++)
        {
            double current_error = fabs(phi_new[j] - phiold[j]) / dt;
            if (error < current_error)
            {
                error = current_error;
            }
        }

        if (error < 1e-6)
        {
            break;
        }
    }

    end = clock();
    cpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;

    for (int i = 0;i < N * N_complex;i++)
    {
        phi_new_fft[i][0] = phi_fft[i][0];
        phi_new_fft[i][1] = phi_fft[i][1];
    }

    fftw_execute(plan_phi_backword);

    for (int j = 0;j < N * N;j++)
    {
        phi_q[j] = phi[j] * phi[j];                 
        phi_h[j] = phi[j] * phi[j] * phi[j];         
        phi_4[j] = phi[j] * phi[j] * phi[j] * phi[j]; 
    }

    for (int i = 0;i < N;i++)
    {
        for (int j = 0;j < N_complex;j++)
        {
            double k1 = kx[i];
            double k2 = ky[j];
            double kx_eff = k1 + 0.5 * k2;
            double ky_eff = (sqrt(3.0) / 2.0) * k2;
            double k_sq = kx_eff * kx_eff + ky_eff * ky_eff;

            A_phi_fft[i * N_complex + j][0] = (1 - k_sq) * phi_new_fft[i * N_complex + j][0];
            A_phi_fft[i * N_complex + j][1] = (1 - k_sq) * phi_new_fft[i * N_complex + j][1];
        }
    }

    fftw_execute(plan_A_phi_backword);

    for (int i = 0;i < N * N;i++)
    {
        A_phi[i] = A_phi[i] * A_phi[i];
    }

    fftw_execute(plan_A_phi_forward);  
    fftw_execute(plan_phi_h_forward); 
    fftw_execute(plan_phi_q_forward);  
    fftw_execute(plan_phi_4_forward); 

    E = (1.0 / (N * N)) * (
        0.5 * A_phi_fft[0][0] +
        (tau / 2.0) * phi_q_fft[0][0] -
        (gamma / 6.0) * phi_h_fft[0][0] +
        (1.0 / 24.0) * phi_4_fft[0][0]
        );

    printf("N: %d, 迭代次数: %d, 运行时间: %.4f s, 误差: %.6e, 能量: %.15e\n",
        N, n, cpu_time_used, error, E);

    fftw_destroy_plan(plan_phi_q_forward);
    fftw_destroy_plan(plan_phi_h_forward);
    fftw_destroy_plan(plan_phi_4_forward);
    fftw_destroy_plan(plan_A_phi_forward);
    fftw_destroy_plan(plan_phi_backword);
    fftw_destroy_plan(plan_phiold_backword);
    fftw_destroy_plan(plan_A_phi_backword);
    fftw_destroy_plan(plan_phi_new_backword);

    fftw_free(phi_fft);
    fftw_free(phiold_fft);
    fftw_free(phi_q_fft);
    fftw_free(phi_h_fft);
    fftw_free(phi_4_fft);
    fftw_free(A_phi_fft);

    free(kx);
    free(ky);
    free(phi);
    free(phiold);
    free(phi_q);
    free(phi_h);
    free(phi_4);
    free(A_phi);
    free(phi_new);
}
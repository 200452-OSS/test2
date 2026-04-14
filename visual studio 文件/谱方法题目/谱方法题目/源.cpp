#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define M_PI 3.1415926535897932

void compute_fourier_coeffs(int N, int M, double* x, double* c_real, double* c_imag,double (*func)(double)) {
	for (int m = -M; m <= M; m++) {
		c_real[m + M] = 0.0;
		c_imag[m + M] = 0.0;
	}
	for (int m = -M; m <=M; m++)
	{
		for (int n = 0; n < N; n++) {
			double xn = x[n];
			double theta = -m * xn;
			double f_val = func(xn);
			c_real[m + M] += f_val*cos(theta);
			c_imag[m + M] += f_val*sin(theta);
		}
		c_real[m + M] /= N;
		c_imag[m + M] /= N;
	}
}

void compute_u_and_udd(int N, int M, double* x, double* c_real, double* c_imag, double* u, double* u_dd) {
	for (int j = 0; j < N; j++)
	{
		double xj = x[j];
		u[j] = 0.0;
		u_dd[j] = 0.0;
		for (int k = -M; k <= M ; k++)
		{
			int idx = k + M;
			double theta = k * xj;
			double real_part = c_real[idx] * cos(theta) - c_imag[idx] * sin(theta);
			u[j] +=  real_part;
			u_dd[j] += -k * k * real_part;
		}
	}
}

void compute_convolution(int M, double* u_hat_real, double* u_hat_imag,
	double* u2_hat_real, double* u2_hat_imag) {
	// 初始化卷积结果
	for (int k = -M; k <= M; k++) {
		int idx_k = k + M;
		u2_hat_real[idx_k] = 0.0;
		u2_hat_imag[idx_k] = 0.0;
	}
	// 卷积计算：u2_hat[k] = sum_{m=-M}^M u_hat[m] * u_hat[k-m]
	for (int k = -M; k <= M; k++) {
		int idx_k = k + M;
		for (int m = -M; m <= M; m++) {
			int idx_m = m + M;
			int n = k - m;  // 波数守恒：k = m + n
			if (n < -M || n > M) continue;  // 超出波数范围则跳过
			int idx_n = n + M;
			// 复数乘法：(a+ib)(c+id) = (ac-bd) + i(ad+bc)
			double real_part = u_hat_real[idx_m] * u_hat_real[idx_n]
				- u_hat_imag[idx_m] * u_hat_imag[idx_n];
				double imag_part = u_hat_real[idx_m] * u_hat_imag[idx_n]
					+ u_hat_imag[idx_m] * u_hat_real[idx_n];
					u2_hat_real[idx_k] += real_part;
					u2_hat_imag[idx_k] += imag_part;
		}
	}
}

void gauss_solve(int m, double** A, double* b, double* x)
{
	for (int i = 0;i < m;i++)
	{
		x[i] = 0.0;
	}

	for (int i = 0;i < m - 1;i++)
	{
		for (int k = i + 1;k < m;k++)
		{
			double temp = A[k][i] / A[i][i];
			b[k] = b[k] - temp * b[i];
			for (int j = i;j < m;j++)
			{
				A[k][j] = A[k][j] - temp * A[i][j];
			}
		}
	}

	x[m - 1] = b[m - 1] / A[m - 1][m - 1];
	for (int i = m - 2;i >= 0;i--)
	{
		for (int j = i + 1;j < m;j++)
		{
			x[i] = x[i] + A[i][j] * x[j];
		}
		x[i] = b[i] - x[i];
		x[i] = x[i] / A[i][i];
	}
}

double	f_func(double x) {
	double sinx = sin(x);
	double cosx = cos(x);
	return exp(sinx) * (sinx - cosx * cosx + exp(sinx));
}

double exact_solution(double x) {
	return exp(sin(x));
}

int global_N;
double* global_x;
double* global_u;
//这是辅助函数，就是根据x值查找对应的u值
double get_u_value_adapter(double x_val) {
	double h = 2.0 * M_PI / global_N;
	int j = (int)(x_val / h + 0.5) % global_N;
	return global_u[j];  // 通过索引直接访问
}

int main() {
	int j,idx;
	double xj, uj,theta,du_dck,du_dd_dck,exact;
	int grid_size[] = { 5, 9, 17, 33, 65 };
	int num_size = 5;
	int max_iter= 1000;
	double tol = 1e-10;
	double L = 2.0 * M_PI;

	double max_error[5] = { 0 };
	double computer_time[5] = { 0 };
	double convergence_orders[5] = { 0 };

	printf("开始计算\n");
	printf("============================================\n");
	printf(" 网格尺寸 |  最大误差    |  计算时间(s)\n");
	printf("============================================\n");

	for (int i = 0; i < num_size; i++)
	{
		int N = grid_size[i];
		double h = L / N ;
		int M = (N-1) / 2;
		int num_coeffs = 2 * M + 1;

		double* x = (double*)malloc(N * sizeof(double));
		double* c_real = (double*)malloc(num_coeffs * sizeof(double));
		double* c_imag = (double*)malloc(num_coeffs * sizeof(double));
		double* u = (double*)malloc(N * sizeof(double));
		double* u_dd = (double*)malloc(N * sizeof(double));
		double** J = (double**)malloc(N * sizeof(double*));
		for (int i = 0; i < N; i++) J[i] = (double*)malloc(num_coeffs * sizeof(double));
		double* rhs = (double*)malloc(N * sizeof(double));
		double* F = (double*)malloc(N * sizeof(double));
		double* delta = (double*)malloc(num_coeffs * sizeof(double));
		double* u_final = (double*)malloc(N * sizeof(double));
		double* u_hat_real = (double*)malloc(num_coeffs * sizeof(double));
		double* u_hat_imag = (double*)malloc(num_coeffs * sizeof(double));
		double* u2_hat_real = (double*)malloc(num_coeffs * sizeof(double));
		double* u2_hat_imag = (double*)malloc(num_coeffs * sizeof(double));
		double* u2 = (double*)malloc(N * sizeof(double));

		for ( j = 0; j < N; j++)
		{
			x[j] = j * h;
		}

		compute_fourier_coeffs(N, M, x, c_real, c_imag, exact_solution);
		compute_u_and_udd(N, M, x, c_real, c_imag, u, u_dd);
		global_N = N;
		global_x = x;
		global_u = u;
		compute_fourier_coeffs(N, M, x, u_hat_real, u_hat_imag, get_u_value_adapter);
		compute_convolution(M, u_hat_real, u_hat_imag, u2_hat_real, u2_hat_imag);
		compute_u_and_udd(N, M, x, u2_hat_real, u2_hat_imag, u2, NULL);

		clock_t start = clock();
        double max_residual = 1e10;

		for (int iter = 0; iter < max_iter; iter++)
		{
			compute_u_and_udd(N, M, x, c_real, c_imag, u, u_dd);

			max_residual = 0.0;
			for (int j = 0; j < N; j++)
			{
				F[j] = -u_dd[j] + u2[j] - f_func(x[j]);
				max_residual = fmax(max_residual, fabs(F[j]));
			}
			if (max_residual < tol) {
				break;
			}

			for (int j = 0; j < N; j++)
			{
				rhs[j] = -F[j];
				xj = x[j];
				uj = u[j];
				for (int k = -M; k <= M; k++)
				{
					idx = k + M;
					theta = k * xj;
					du_dck = cos(theta);
					du_dd_dck = -k * k * cos(theta);
					J[j][idx] = 2.0 * uj * du_dck - du_dd_dck;
				}
			}

			gauss_solve(N, J, rhs, delta);

			for (int i = 0; i < num_coeffs; i++)
			{
				c_real[i] += delta[i];
			}
			iter++;
		}
			clock_t end = clock();
			computer_time[i] = (double)(end - start) / CLOCKS_PER_SEC;

		compute_u_and_udd(N, M, x, c_real, c_imag, u_final, u_dd);
		max_error[i] = 0.0;
		for (int j = 0; j < N; j++)
		{
			exact=exact_solution(x[j]);
			max_error[i] = fmax(max_error[i], fabs(u_final[j] - exact));
		}

		printf("N为：%6d,误差为：%.6e,时间为：%.6f\n", N, max_error[i], computer_time[i]);
		for (int j = 0; j < N; j++) {
			free(J[j]);
		}
		free(J);
		free(u);
		free(u_dd);
		free(F);
		free(rhs);
		free(delta);
		free(x);
		free(c_real);
		free(c_imag);
		free(u_final);
		free(u_hat_real);
		free(u_hat_imag);
		free(u2_hat_real);
		free(u2_hat_imag);
		free(u2);
	}
	return 0;
}
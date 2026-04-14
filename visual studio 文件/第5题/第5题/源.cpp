#include<stdio.h>
#include<fftw3.h>
#include<math.h>
#include<stdlib.h>
#include<time.h>

#define M_PI 3.14159265358979323846
#define N 32
#define MAX_ITER 1000
#define TOL 1e-15
//#define f(x) sin(x)*sin(x)+sin(x)
#define f(x) exp(sin(x)) * (sin(x) - cos(x) * cos(x) + exp(sin(x)))
#define exf(x) exp(sin(x))

//void numerical_solution(int N);
//
//int main() {
//	int N, n;
//	for (int i = 0; i < N; i++)
//	{
//		n = pow(2, i+2);
//		numerical_solution(n);
//	}
//	return 0;
//}

int main() {
	int i, j, k, n;
	double dx = 2.0 * M_PI / N;
	double h;
	double a = 0.1; // 步长
	int iter = 0;

	fftw_complex* u = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));
	fftw_complex* f = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));
	fftw_complex* f_hat = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));
	fftw_complex* u_hat_new = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));
	fftw_complex* u_hat = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));
	fftw_complex* u_phys = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));
	fftw_complex* v_hat = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));
	fftw_complex* v_phys = (fftw_complex*)fftw_malloc(N * sizeof(fftw_complex));

	double error = 0.0;

	for (i = 0; i < N; i++)
	{
		u[i][0] = 0.0;
		u[i][1] = 0.0;
	}

	for (i = 0; i < N; i++)
	{
		f[i][0] = f(i * dx);
		f[i][1] = 0.0; // 初始化f的虚部为0
	}

	clock_t start_time = clock();

	fftw_plan forward_plan_u = fftw_plan_dft_1d(N, u, u_hat, FFTW_FORWARD, FFTW_ESTIMATE);
	fftw_plan forward_plan_f = fftw_plan_dft_1d(N, f, f_hat, FFTW_FORWARD, FFTW_ESTIMATE);
	fftw_plan forward_plan_v = fftw_plan_dft_1d(N, v_phys, v_hat, FFTW_FORWARD, FFTW_ESTIMATE);
	fftw_plan backward_plan_u = fftw_plan_dft_1d(N, u_hat_new, u_phys, FFTW_BACKWARD, FFTW_ESTIMATE);
	//fftw_plan backward_plan_f = fftw_plan_dft_1d(N, f_hat, f, FFTW_BACKWARD, FFTW_ESTIMATE);

	for (n = 0;n < MAX_ITER; n++)
	{
		iter++;
		for (i = 0; i < N; i++)
		{
			v_phys[i][0] = u[i][0] * u[i][0] - u[i][1] * u[i][1];
			v_phys[i][1] = 2.0 * u[i][0] * u[i][1];
		}

		fftw_execute(forward_plan_v);
		for (i = 0; i < N; i++)
		{
			v_hat[i][0] = v_hat[i][0] / N;
			v_hat[i][1] = v_hat[i][1] / N;
		}

		fftw_execute(forward_plan_u);
		for (j = 0; j < N; j++)
		{
			u_hat[j][0] /= N;
			u_hat[j][1] /= N;
		}

		fftw_execute(forward_plan_f);
		for (i = 0; i < N; i++)
		{
			f_hat[i][0] /= N;
			f_hat[i][1] /= N;
		}

		for (i = 0; i < N; i++)//迭代格式
		{
			double k = (i < N / 2) ? i : i - N;
			double xishu = 1.0 + k * k * a;
			u_hat_new[i][0] = (u_hat[i][0] -( a*v_hat[i][0] - a*f_hat[i][0])) / xishu;
			u_hat_new[i][1] = (u_hat[i][1] - (a*v_hat[i][1] - a*f_hat[i][1])) / xishu;
		}
		 double sum[2];
		 sum[0]=u_hat_new[0][0],sum[1]=u_hat_new[0][1];
		 for (i = 0; i < N; i++)
		 {
		     sum[0]-=u_hat_new[i][0],sum[1]-=u_hat_new[i][1];
		 }
		  u_hat_new[0][0]=1+sum[0],u_hat_new[0][1]=0.0;
		fftw_execute(backward_plan_u);

		error = 0.0;
		for (i = 0; i < N; i++)
		{
			if (error < fabs(u_phys[i][0] - u[i][0]))
			error= fabs(u_phys[i][0] - u[i][0]);
			
		}
		printf("误差： % .6e\n",error);
		if (error < TOL) break;

		for (i = 0; i < N; i++)
		{
			u[i][0] = u_phys[i][0];
			u[i][1] = u_phys[i][1];
		}
	}
	double norm = 0.0;
	for (i = 0; i < N; i++) 
	{
		if (norm < fabs(exf(i * dx) - u[i][0]))
			norm = fabs(exf(i * dx) - u[i][0]);
	}
	clock_t end_time = clock();
	double elapsed_time = (double)(end_time - start_time) / CLOCKS_PER_SEC;
	printf("迭代次数：%d,执行时间：%.6e秒,误差：%.6e,范数：%.6e\n", iter,elapsed_time,error,norm);
	
	fftw_destroy_plan(forward_plan_f);
	fftw_destroy_plan(forward_plan_u);
	fftw_destroy_plan(forward_plan_v);
	fftw_destroy_plan(backward_plan_u);
	//fftw_destroy_plan(backward_plan_f);
	fftw_free(u);	
	fftw_free(u_hat);
	fftw_free(u_hat_new);
	fftw_free(f);
	fftw_free(f_hat);
	fftw_free(v_hat);
	fftw_free(v_phys);
	fftw_free(u_phys);
	return 0;
}
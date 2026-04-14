#include<stdio.h>
#include<stdlib.h>
#include<math.h>

#define N 100
#define MAX_ITER 200000
#define TOL 1e-6

void jacobi_iteration(
	int n,
	double A[N][N],
	double b[N],
	double x[N],
	double tol,
	int max_iter
) {
	double x_old[N];
	int iter = 0;
	double error=0.0;
	double omega = 1.9;

	//for (iter = 0; iter < max_iter; iter++) {
	//	error = 0.0; // 每次迭代前重置误差

	//	for (int i = 0;i < n;i++) {   //遍历每个方程
	//		double sum = 0.0;

	//		for (int j = 0;j < n;j++) {
	//			if (j != i) {
	//				sum = sum + A[i][j] * x[j];
	//			}
	//		}

	//		x_new[i] = (b[i] - sum) / A[i][i];

	//		error = fmax(error, fabs(x_new[i] - x[i]));
	//	}

	//	for (int i = 0;i < n;i++) {
	//		x[i] = x_new[i];
	//	}

	///*for(iter = 0;iter<max_iter;iter++){
	//	error = 0.0;

	//	for (int i = 0;i < n;i++) {
	//		double sum = 0.0;

	//		for (int j = 0;j < i;j++) {
	//			sum = sum + A[i][j] * x[j];
	//		}

	//		for (int j = i+1;j < n;j++) {
	//			sum = sum + A[i][j] * x[j];
	//		}

	//		x_old[i] = x[i];

	//		x[i] = (b[i] - sum) / A[i][i];
	//		error = fmax(error, fabs(x[i] - x_old[i]));

	//	}*/

	for(iter = 0;iter<max_iter;iter++){
			error = 0.0;

			for (int i = 0; i < N; i++) {
				x_old[i] = x[i];
			}

		for (int i = 0;i < n;i++) {
				double sum = 0.0;

			for (int j = 0;j < i;j++) {
					sum = sum + A[i][j] * x[j];
			}

			for (int j = i+1;j < n;j++) {
					sum = sum + A[i][j] * x[j];
			}

			x[i] = (1.0 - omega) * x_old[i] +
				omega * (b[i] - sum) / A[i][i];

			error = fmax(error, fabs(x[i] - x_old[i]));
		}
	
		if (error < tol) {
			printf("收敛于 %d 次迭代，误差: %.6e\n", iter + 1, error);
			return;
		}
	}
	printf("未收敛，达到最大迭代次数 %d，最终误差: %f\n", max_iter, error);
}

int main() {
	double A[N][N] = {0};
	double b[N] = { 0 };
	double x[N] = { 0 };

	for (int i = 0;i < N;i++) {
		A[i][i] = 2.0;
		if (i > 0)A[i][i - 1] = -1.0;
		if (i < N - 1)A[i][i + 1] = -1.0;
	}
	b[0] = 1.0;
	b[N - 1] = 1.0;

	jacobi_iteration(N, A, b, x, TOL, MAX_ITER);
	return 0;
}

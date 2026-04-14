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
    double error = 0.0;

    for(iter = 0;iter<max_iter;iter++){
     	error = 0.0;

     	for (int i = 0;i < n;i++) {
     		double sum = 0.0;

     		for (int j = 0;j < i;j++) {
     			sum = sum + A[i][j] * x[j];
     		}

     		for (int j = i+1;j < n;j++) {
     			sum = sum + A[i][j] * x[j];
     		}

     		x_old[i] = x[i];

     		x[i] = (b[i] - sum) / A[i][i];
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
    double A[N][N] = { 0 };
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

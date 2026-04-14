#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<time.h>

#define TOL 1e-12
#define N 1000
#define MAX_ITER 10
#define MAX_RESTART 1000

double A[N][N];
double V[MAX_ITER + 1][N];
double H[MAX_ITER + 1][MAX_ITER];
double x[N];
double y[MAX_ITER];
double r[N], w[N], b[N], beta, error;
double HT[MAX_ITER][MAX_ITER + 1];
double B[MAX_ITER][MAX_ITER];
double c[MAX_ITER];
clock_t start, end;
int outer_iterations;
double elapsed_time;

int main() {
	int i, j, k, l;
	double norm, dot;

	for (i = 0; i < N; i++)
	{
		for (j = 0; j < N; j++)
		{
			A[i][j] = 0;
		}
	}

	for (i = 0; i < N; i++)
	{
		x[i] = 0.0;
	}

	for (i = 0; i < N; i++)
	{
		b[i] = i+1 ;
	}

	for (i = 0; i < MAX_ITER + 1; i++)
	{
		for (j = 0; j < N; j++)
		{
			V[i][j] = 0;
		}
	}

	for (i = 0; i < MAX_ITER + 1; i++)
	{
		for (j = 0; j < MAX_ITER; j++)
		{
			H[i][j] = 0;
		}
	}

	for (i = 0; i < N; i++)
	{
		if (i > 0)A[i][i - 1] = 1.0;
		A[i][i] = i + 1;
		if (i < N - 1)A[i][i + 1] = -1.0;
	}
	A[N - 1][0] = -1000;
	A[0][N - 1] = 1000;

	//// GMRES 算法
    //start = clock();
    //outer_iterations = 0;
    //int converged = 0;

    //for (l = 0; l < MAX_RESTART; l++) {
    //    outer_iterations++;

    //    for (j = 0; j < N; j++) {
    //        r[j] = b[j];
    //        for (k = 0; k < N; k++) {
    //            r[j] -= A[j][k] * x[k];
    //        }
    //    }

    //    beta = 0.0;
    //    for (i = 0; i < N; i++) {
    //        beta += r[i] * r[i];
    //    }
    //    beta = sqrt(beta);

    //    if (beta < TOL) {
    //        converged = 1;
    //        break;
    //    }

    //    for (i = 0; i < N; i++) {
    //        V[0][i] = r[i] / beta;
    //    }

    //    int inner_iter = 0;
    //    for (j = 0; j < MAX_ITER; j++) {  // j: 0~m-1（m=MAX_ITER）
    //        // 计算 w = A * V[j]
    //        for (i = 0; i < N; i++) {
    //            w[i] = 0.0;
    //            for (k = 0; k < N; k++) {
    //                w[i] += A[i][k] * V[j][k];
    //            }
    //        }

    //        for (i = 0; i <= j; i++) {
    //            double dot = 0.0;
    //            for (k = 0; k < N; k++) {
    //                dot += w[k] * V[i][k];
    //            }
    //            H[i][j] = dot;

    //            for (k = 0; k < N; k++) {
    //                w[k] -= H[i][j] * V[i][k];
    //            }
    //        }

    //        double norm = 0.0;
    //        for (k = 0; k < N; k++) {
    //            norm += w[k] * w[k];
    //        }
    //        norm = sqrt(norm);
    //        H[j + 1][j] = norm;

    //        if (norm < TOL) {
    //            break;  // 提前终止 Arnoldi
    //        }

    //        for (i = 0; i < N; i++) {
    //            V[j + 1][i] = w[i] / norm;
    //        }

    //        inner_iter = j + 1;  // 记录实际迭代次数
    //    }
//        // 5. QR 分解求解最小二乘问题（替换原正规方程）
//        double g[MAX_ITER + 1] = { 0.0 };
//        g[0] = beta;
//
//        for (int j = 0; j < inner_iter - 1; j++) {  // 处理前 inner_iter-1 列（生成上三角）
//            double a = H[j][j];
//            double b_val = H[j + 1][j];
//            double r_norm = sqrt(a * a + b_val * b_val);
//
//            if (r_norm < TOL) continue;
//
//            double c = a / r_norm;
//            double s = b_val / r_norm;
//       
//            for (int k = j; k < inner_iter - 1; k++) {
//                double temp = c * H[j][k] + s * H[j + 1][k];
//                H[j + 1][k] = -s * H[j][k] + c * H[j + 1][k];
//                H[j][k] = temp;
//            }
//
//            double temp_g = c * g[j] + s * g[j + 1];
//            g[j + 1] = -s * g[j] + c * g[j + 1];
//            g[j] = temp_g;
//        }
//
//        // 解上三角方程组
//        for (int i = inner_iter - 1; i >= 0; i--) {
//            y[i] = g[i];
//            for (int j = i + 1; j < inner_iter; j++) {
//                y[i] -= H[i][j] * y[j];
//            }
//            y[i] /= H[i][i];
//        }
//
//        // 6. 更新解 x = x + V[0..m-1] * y
//        for (int i = 0; i < N; i++) {
//            double update = 0.0;
//            for (int j = 0; j < inner_iter; j++) {
//                update += V[j][i] * y[j];
//            }
//            x[i] += update;
//        }
//
//        // 7. 计算新残差
//        double new_residual = 0.0;
//        for (int i = 0; i < N; i++) {
//            double r_i = b[i];
//            for (int j = 0; j < N; j++) {
//                r_i -= A[i][j] * x[j];
//            }
//            new_residual += r_i * r_i;
//        }
//        new_residual = sqrt(new_residual);
//
//        if (new_residual < TOL) {
//            error = new_residual;
//            break;
//        }
//        else {
//            error = new_residual;
//        }
//
//        printf("Restart %d, Iteration %d, Residual Norm: %.6e\n", l + 1, inner_iter, error);
//    }
//
//    // 输出结果（修正 m 为 MAX_ITER）
//    end = clock();
//    elapsed_time = ((double)(end - start)) / CLOCKS_PER_SEC;
//    printf("m\tRestarts\tTime(s)\t\tResidual\n");
//    printf("%d\t%d\t\t%.5f\t%.6e\n", MAX_ITER, outer_iterations, elapsed_time, error);
//
//    return 0;
//}
// 
	//  ARNOLDI 算法
	start = clock();
	outer_iterations = 0;
	int converged = 0;  // 收敛标志
	error = 0.0;

	for (l = 0; l < MAX_RESTART; l++)
	{
		outer_iterations++;
		for (j = 0; j < N; j++)
		{
			r[j] = b[j];  // 初始化残差
			for (k = 0; k < N; k++)
			{
				r[j] = r[j] - A[j][k] * x[k];
			}
		}

		beta = 0.0;
		for (i = 0; i < N; i++)
		{
			beta = beta + r[i] * r[i];
		}
		beta = sqrt(beta);

		if (beta < TOL) {
			converged = 1;
			break; // 已收敛，跳出重启循环
		}

		for (i = 0; i < N; i++)
		{
			V[0][i] = r[i] / beta;
		}

		//arnoldi
      int inner_iter = 0;
		for (j = 0; j < MAX_ITER; j++)
		{
			for (i = 0; i < N; i++)
			{
              w[i] = 0.0;  // 初始化 w 
				for (k = 0; k < N; k++)
				{
					w[i] = w[i] + A[i][k] * V[j][k];  //AVj
				}
			}

			for (i = 0; i <= j; i++)
			{
				dot = 0.0;
				for (k = 0; k < N; k++)
				{
					dot = dot + w[k] * V[i][k]; //(Avj,vi)
				}
				H[i][j] = dot;  //hij

				for (k = 0; k < N; k++)
				{
					w[k] = w[k] - H[i][j] * V[i][k];
				}
			}

			norm = 0.0;
			for (k = 0; k < N; k++)
			{
				norm = norm + w[k] * w[k];
			}
			norm = sqrt(norm);
			H[j + 1][j] = norm;

			if (norm < TOL) {
				break;
			}

			for (i = 0; i < N; i++)
			{
				V[j + 1][i] = w[i] / norm;
			}
 		inner_iter = j + 1;  // 记录实际迭代次数
		}

		//常数项取前m行
		double c[MAX_ITER + 1] = { 0.0 };
		        c[0] = beta;

		// 4. 使用高斯消元法求解 B * y = c 
		// 消元过程
		for (int pivot = 0; pivot < inner_iter; pivot++) {
			int max_row = pivot;
			for (i = pivot + 1; i < inner_iter; i++) {
				if (fabs(H[i][pivot]) > fabs(H[max_row][pivot])) {
					max_row = i;
				}
			}

			if (max_row != pivot) {
				for (j = pivot; j < inner_iter; j++) {
					double temp = H[pivot][j];
					H[pivot][j] = H[max_row][j];
					H[max_row][j] = temp;
				}
				double temp_c = c[pivot];
				c[pivot] = c[max_row];
				c[max_row] = temp_c;
			}

			for (i = pivot + 1; i < inner_iter; i++) {
				double factor = H[i][pivot] / H[pivot][pivot];
				for (j = pivot; j < inner_iter; j++) {
					H[i][j] -= factor * H[pivot][j];
				}
				c[i] -= factor * c[pivot];
			}
		}

		for (i = inner_iter - 1; i >= 0; i--) {
			y[i] = c[i];
			for (j = i + 1; j < inner_iter; j++) {
				y[i] -= H[i][j] * y[j];
			}
			y[i] /= H[i][i];
		}

		// 17. 更新解: x = x + V_{0:m} * y
		for (int i = 0; i < N; i++) {
			double update = 0.0;
			for (int j = 0; j < inner_iter; j++) {
				update += V[j][i] * y[j];
			}
			x[i] += update;
		}

		// 8. 计算最终残差（在循环外）
		double new_residual_norm = 0.0;
		for (i = 0; i < N; i++) {
			double temp_r = b[i];
			for (j = 0; j < N; j++) {
				temp_r -= A[i][j] * x[j];
			}
			new_residual_norm += temp_r * temp_r;
		}
		new_residual_norm = sqrt(new_residual_norm);

		if (new_residual_norm < TOL) {
			error = new_residual_norm;
			break;
		}
 	     else {
 		error = new_residual_norm;
	     }
	     printf("Restart %d, Iteration %d, Residual Norm: %.6e\n", l + 1, inner_iter, error);
    }

    // 输出结果（修正 m 为 MAX_ITER）
    end = clock();
    elapsed_time = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("m\tRestarts\tTime(s)\t\tResidual\n");
    printf("%d\t%d\t\t%.5f\t%.6e\n", MAX_ITER, outer_iterations, elapsed_time, error);

    return 0;
}

	
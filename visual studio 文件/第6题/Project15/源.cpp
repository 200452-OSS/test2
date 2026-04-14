#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define M_PI 3.1415926535897932

int main() {
    // 定义常量和参数
    int grid_sizes[] = { 4, 8, 16, 32, 64 };
    int num_sizes = 5;
    double tolerance = 1e-10;
    int max_iter = 30000;
    double omega = 1.0;
    double L = 2.0;

    // 存储结果的变量
    double max_errors[5] = { 0 };
    double computation_times[5] = { 0 };
    double convergence_orders[5] = { 0 };

    // 输出表头
    printf("开始计算...\n");
    printf("======================================================\n");
    printf(" 网格尺寸 |  最大误差    |  计算时间(ms) | 收敛阶\n");
    printf("======================================================\n");

    // 循环计算不同网格尺寸
    for (int s = 0; s < num_sizes; s++) {
        int grid_size = grid_sizes[s];
        double h = L / grid_size;
        double h2 = h * h;
        double factor = omega / 4.0;

        // 分配内存
        double** u = (double**)malloc((grid_size + 1) * sizeof(double*));
        double** f = (double**)malloc((grid_size + 1) * sizeof(double*));
        for (int i = 0; i <= grid_size; i++) {
            u[i] = (double*)malloc((grid_size + 1) * sizeof(double));
            f[i] = (double*)malloc((grid_size + 1) * sizeof(double));
        }

        // 初始化网格和右端项
        int i, j;
        for (i = 0; i <= grid_size; i++) {
            for (j = 0; j <= grid_size; j++) {
                u[i][j] = 0.0;
                double x = i * h;
                double y = j * h;
                // 直接计算右端项（原source_term函数内容）
                f[i][j] = 2.0 * M_PI * M_PI * sin(M_PI * x) * sin(M_PI * y);
            }
        }

        // 设置边界条件
        for (i = 0; i <= grid_size; i++) {
            double x = i * h;
            double y = i * h;
            // 直接计算精确解（原exact_solution函数内容）
            u[i][0] = sin(M_PI * x) * sin(M_PI * 0.0);
            u[i][grid_size] = sin(M_PI * x) * sin(M_PI * L);
            u[0][i] = sin(M_PI * 0.0) * sin(M_PI * y);
            u[grid_size][i] = sin(M_PI * L) * sin(M_PI * y);
        }

        // 计时开始
        clock_t start = clock();

        // 迭代求解
        int iter;
        double max_diff;
        iter = 0;
        max_diff = 0.0;

        do {
            max_diff = 0.0;
            iter++;

            // 更新内部点
            for (i = 1; i < grid_size; i++) {
                for (j = 1; j < grid_size; j++) {
                    double old_val = u[i][j];
                    // 五点差分公式
                    double residual = (u[i - 1][j] + u[i + 1][j] +
                        u[i][j - 1] + u[i][j + 1] +
                        h2 * f[i][j] - 4.0 * old_val);
                    // SOR更新
                    u[i][j] = old_val + factor * residual;
                    // 计算变化量
                    double diff = fabs(u[i][j] - old_val);
                    if (diff > max_diff) {
                        max_diff = diff;
                    }
                }
            }
        } while (max_diff > tolerance && iter < max_iter);

        // 计时结束
        clock_t end = clock();
        computation_times[s] = (double)(end - start) * 1000.0 / CLOCKS_PER_SEC;

        // 计算最大误差
        max_errors[s] = 0.0;
        for (i = 1; i < grid_size; i++) {
            for (j = 1; j < grid_size; j++) {
                double x = i * h;
                double y = j * h;
                double exact = sin(M_PI * x) * sin(M_PI * y);
                double error = fabs(u[i][j] - exact);
                if (error > max_errors[s]) {
                    max_errors[s] = error;
                }
            }
        }

        // 释放内存
        for (i = 0; i <= grid_size; i++) {
            free(u[i]);
            free(f[i]);
        }
        free(u);
        free(f);

        // 计算收敛阶
        if (s > 0) {
            int prev_size = grid_sizes[s - 1];
            convergence_orders[s] = log(max_errors[s - 1] / max_errors[s]) /
                log((double)grid_size / prev_size);
        }

        // 输出当前结果
        printf("%6d   | %10.4e | %11.1f     | ", grid_size, max_errors[s], computation_times[s]);
        if (s > 0) {
            printf("%.3f\n", convergence_orders[s]);
        }
        else {
            printf("-\n");
        }
    }

    // 输出收敛阶总结
    printf("\n收敛阶总结:\n");
    printf("------------------------------------------\n");
    for (int s = 1; s < num_sizes; s++) {
        printf("从 %d 到 %d 的收敛阶: %.3f\n",
            grid_sizes[s - 1], grid_sizes[s], convergence_orders[s]);
    }

    return 0;
}

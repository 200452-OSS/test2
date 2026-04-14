#include <fftw3.h>
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>

#define N 8
#define n (N * N * N * N)  // 4维网格总点数
#define pi 3.141592653589793

// 求数组最大值函数声明
double Max(double* x);

int main() {
    int i, j, k, iter;
    int* j1;                  // 辅助索引数组
    int NCpt[4];              // FFTW维度参数（4维）
    int max_iter = 5000;      // 最大迭代次数
    double* x, * y;           // 坐标数组
    double* gradient;         // 梯度数组
    double* c1, * c2;         // 系数数组
    double t, gamma, tau;     // 模型参数
    double res, E, h, q;      // 残差、能量、步长等
    double cpu_time_used, cpu_time_used1;
    clock_t start, end, start1, end1;
    // 复数变量声明
    fftw_complex* u_hat, * u_hat1;  // 傅里叶域变量
    fftw_complex* u, * uu;          // 物理域变量
    fftw_complex* f, * f_hat;       // 中间变量及其实频域
    fftw_complex* g, * g_hat;       // 能量相关变量及其实频域
    fftw_complex* u_2, * u_3, * u_4; // u的幂次
    fftw_complex* delta_u, * delta_u_2; // 导数相关变量
    fftw_complex* delta_u_hat, * delta_u_2_hat; // 导数相关频域变量

    // FFTW计划（持久化）
    fftw_plan p_forward, p_backward, p_forward2, p_backward2;

    // 初始化模型参数
    t = 0.1;
    gamma = 1.0;
    tau = -0.01;
    q = 2 * cos(pi / 12);
    NCpt[0] = N;  // 4维FFT的各维度大小
    NCpt[1] = N;
    NCpt[2] = N;
    NCpt[3] = N;

    // 分配内存
    gradient = (double*)malloc(sizeof(double) * n);
    j1 = (int*)malloc(sizeof(int) * N);
    u = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    u_2 = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    u_3 = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    u_4 = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    u_hat = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    u_hat1 = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    f = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    f_hat = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    g = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    g_hat = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    delta_u = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    delta_u_2 = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    delta_u_hat = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);
    delta_u_2_hat = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * n);

    // 预计算系数数组
    double* factors = (double*)malloc(sizeof(double) * n);
    double* factor1 = (double*)malloc(sizeof(double) * n); // 用于能量计算

    // 初始化傅里叶域变量u_hat为0
    for (i = 0; i < n; i++) {
        u_hat[i][0] = 0.0;
        u_hat[i][1] = 0.0;
    }

    // 设置u_hat特定位置的初始值（非零初始条件）
    u_hat[0 * N * N * N + 0 * N * N + 0 * N + 1][0] = 0.03;
    u_hat[0 * N * N * N + 0 * N * N + 0 * N + (N - 1)][0] = 0.03;
    u_hat[0 * N * N * N + 0 * N * N + 1 * N + 0][0] = 0.03;
    u_hat[0 * N * N * N + 0 * N * N + 1 * N + 1][0] = 0.03;
    u_hat[0 * N * N * N + 0 * N * N + (N - 1) * N + 0][0] = 0.03;
    u_hat[0 * N * N * N + 0 * N * N + (N - 1) * N + (N - 1)][0] = 0.03;
    u_hat[0 * N * N * N + 1 * N * N + 0 * N + 0][0] = 0.03;
    u_hat[0 * N * N * N + 1 * N * N + 0 * N + (N - 1)][0] = 0.03;
    u_hat[0 * N * N * N + 1 * N * N + 1 * N + 0][0] = 0.03;
    u_hat[0 * N * N * N + (N - 1) * N * N + 0 * N + 0][0] = 0.03;
    u_hat[0 * N * N * N + (N - 1) * N * N + 0 * N + 1][0] = 0.03;
    u_hat[0 * N * N * N + (N - 1) * N * N + (N - 1) * N + 0][0] = 0.03;
    u_hat[1 * N * N * N + 0 * N * N + 0 * N + 0][0] = 0.03;
    u_hat[1 * N * N * N + 0 * N * N + (N - 1) * N + 0][0] = 0.03;
    u_hat[1 * N * N * N + 0 * N * N + (N - 1) * N + (N - 1)][0] = 0.03;
    u_hat[1 * N * N * N + 1 * N * N + 0 * N + 0][0] = 0.03;
    u_hat[1 * N * N * N + 1 * N * N + 0 * N + (N - 1)][0] = 0.03;
    u_hat[1 * N * N * N + 1 * N * N + (N - 1) * N + (N - 1)][0] = 0.03;
    u_hat[(N - 1) * N * N * N + 0 * N * N + 0 * N + 0][0] = 0.03;
    u_hat[(N - 1) * N * N * N + 0 * N * N + 1 * N + 0][0] = 0.03;
    u_hat[(N - 1) * N * N * N + 0 * N * N + 1 * N + 1][0] = 0.03;
    u_hat[(N - 1) * N * N * N + (N - 1) * N * N + 0 * N + 0][0] = 0.03;
    u_hat[(N - 1) * N * N * N + (N - 1) * N * N + 0 * N + 1][0] = 0.03;
    u_hat[(N - 1) * N * N * N + (N - 1) * N * N + 1 * N + 1][0] = 0.03;

    // 初始化辅助索引数组j1（对称索引）
    for (i = 0; i < N; i++) {
        j1[i] = (i < N / 2) ? i : (i - N);
    }

    // 初始化系数c1、c2和预计算系数factors
    for (int k1 = 0; k1 < N; k1++) {
        for (int k2 = 0; k2 < N; k2++) {
            for (int k3 = 0; k3 < N; k3++) {
                for (int k4 = 0; k4 < N; k4++) {
                    int idx = k1 * N * N * N + k2 * N * N + k3 * N + k4;
                    double c1_val = j1[k1] + sqrt(3) * j1[k2] / 2.0 + j1[k3] / 2.0;
                    double c2_val = j1[k2] / 2.0 + sqrt(3) * j1[k3] / 2.0 + j1[k4];

                    // 预计算迭代系数
                    double term1 = 1 - c1_val * c1_val - c2_val * c2_val;
                    double term2 = q * q - c1_val * c1_val - c2_val * c2_val;
                    factors[idx] = term1 * term1 * term2 * term2;

                    // 预计算能量系数
                    factor1[idx] = term1 * term2;
                }
            }
        }
    }



    start = clock();

    // 创建持久化的FFTW计划 (关键优化)
    p_forward = fftw_plan_dft(4, NCpt, u_hat, u, FFTW_FORWARD, FFTW_ESTIMATE);
    p_backward = fftw_plan_dft(4, NCpt, f, f_hat, FFTW_BACKWARD, FFTW_ESTIMATE);
    p_forward2 = fftw_plan_dft(4, NCpt, delta_u_2, delta_u_2_hat, FFTW_FORWARD, FFTW_ESTIMATE);
    p_backward2 = fftw_plan_dft(4, NCpt, g, g_hat, FFTW_BACKWARD, FFTW_ESTIMATE);

    // 执行4维前向FFT：u_hat -> u（频域到物理域）
    fftw_execute(p_forward);

    // 迭代初始化
    res = 1.0;       // 残差初始值
    iter = 0;        // 迭代计数

    while (res > 1e-6 && iter < max_iter) {
        // 计算u的平方u_2和三次方u_3（优化后的复数乘法）
        for (i = 0; i < n; i++) {
            double re = u[i][0], im = u[i][1];

            // 计算u²: (a+bi)^2 = (a²-b²) + 2abi
            double re2 = re * re - im * im;
            double im2 = 2.0 * re * im;
            u_2[i][0] = re2;
            u_2[i][1] = im2;

            // 计算u³ = u² * u
            u_3[i][0] = re2 * re - im2 * im;
            u_3[i][1] = re2 * im + im2 * re;

            // 构造函数f（模型方程相关）
            f[i][0] = tau * re + gamma * re2 - u_3[i][0];
            f[i][1] = tau * im + gamma * im2 - u_3[i][1];
        }

        // 对f执行逆向FFT（物理域到频域）
        fftw_execute(p_backward);

        // 缩放傅里叶系数（FFT逆变换的归一化）并更新u_hat1
        for (i = 0; i < n; i++) {
            double inv_n = 1.0 / n;
            f_hat[i][0] *= inv_n;
            f_hat[i][1] *= inv_n;

            double denom = 1.0 + t * factors[i];  // 使用预计算系数
            u_hat1[i][0] = (t * f_hat[i][0] + u_hat[i][0]) / denom;
            u_hat1[i][1] = (t * f_hat[i][1] + u_hat[i][1]) / denom;
        }
        // 特殊点置零
        u_hat1[0][0] = 0.0;
        u_hat1[0][1] = 0.0;

        // 计算梯度（残差度量）
        double max_grad = 0.0;
        for (i = 0; i < n; i++) {
            double diff_re = u_hat1[i][0] - u_hat[i][0];
            double diff_im = u_hat1[i][1] - u_hat[i][1];
            double grad_val = sqrt(diff_re * diff_re + diff_im * diff_im) / t;
            if (grad_val > max_grad) max_grad = grad_val;
        }
        res = max_grad;  // 最大梯度作为残差

        // 更新u_hat为新迭代值
        for (i = 0; i < n; i++) {
            u_hat[i][0] = u_hat1[i][0];
            u_hat[i][1] = u_hat1[i][1];
        }

        // 前向FFT更新物理域变量u
        fftw_execute(p_forward);

        iter++;  // 迭代计数加1
    }

    end = clock();
    cpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;

    // 输出迭代结果
    printf("迭代步数为: %d\n", iter);
    printf("最大梯度为: %.4e\n", res);
    printf("迭代时间为: %.4e\n", cpu_time_used);

    //// 生成坐标网格（用于结果可视化）
    //int N1 = 200;          // 输出网格点数
    //double b = 40.0 * pi;  // 坐标范围
    //x = (double*)malloc(sizeof(double) * N1);
    //y = (double*)malloc(sizeof(double) * N1);
    //uu = (fftw_complex*)fftw_malloc(sizeof(fftw_complex) * N1 * N1);
    //h = b / N1;  // 坐标步长

    //// 初始化坐标
    //for (i = 0; i < N1; i++) {
    //    x[i] = i * h;
    //    y[i] = i * h;
    //}

    start1 = clock();

    //// 从傅里叶系数重构物理域数据uu（2D网格）
    //for (i = 0; i < N1; i++) {
    //    for (int i1 = 0; i1 < N1; i1++) {
    //        double re = 0.0;
    //        double im = 0.0;
    //        for (j = 0; j < n; j++) {
    //            double angle = c1[j] * x[i] + c2[j] * y[i1];
    //            double cos_val = cos(angle);
    //            double sin_val = sin(angle);
    //            re += u_hat[j][0] * cos_val - u_hat[j][1] * sin_val;
    //            im += u_hat[j][0] * sin_val + u_hat[j][1] * cos_val;
    //        }
    //        uu[i * N1 + i1][0] = re;
    //        uu[i * N1 + i1][1] = im;
    //    }
    //}

    // 计算delta_u_hat（导数相关的频域变量）
    for (k = 0; k < n; k++) {
        delta_u_hat[k][0] = factor1[k] * u_hat[k][0];
        delta_u_hat[k][1] = factor1[k] * u_hat[k][1];
    }

    // 逆向FFT计算delta_u（物理域）
    fftw_plan p_temp = fftw_plan_dft(4, NCpt, delta_u_hat, delta_u, FFTW_BACKWARD, FFTW_ESTIMATE);
    fftw_execute(p_temp);
    fftw_destroy_plan(p_temp);

    for (i = 0; i < n; i++) {
        double re = delta_u[i][0], im = delta_u[i][1];
        delta_u_2[i][0] = re * re - im * im;
        delta_u_2[i][1] = 2.0 * re * im;
    }

    // 前向FFT计算delta_u_2_hat（频域）
    fftw_execute(p_forward2);

    double inv_n = 1.0 / n;
    for (i = 0; i < n; i++) {
        delta_u_2_hat[i][0] *= inv_n;
        delta_u_2_hat[i][1] *= inv_n;
    }

    for (i = 0; i < n; i++) {
        double re = u[i][0], im = u[i][1];

        double re2 = re * re - im * im;
        double im2 = 2.0 * re * im;

        double re3 = re2 * re - im2 * im;
        double im3 = re2 * im + im2 * re;

        u_4[i][0] = re3 * re - im3 * im;
        u_4[i][1] = re3 * im + im3 * re;

        g[i][0] = -tau / 2.0 * re2 - gamma / 3.0 * re3 + u_4[i][0] / 4.0;
        g[i][1] = -tau / 2.0 * im2 - gamma / 3.0 * im3 + u_4[i][1] / 4.0;
    }

    fftw_execute(p_backward2);

    for (i = 0; i < n; i++) {
        g_hat[i][0] *= inv_n;//归一化
        g_hat[i][1] *= inv_n;
    }

    end1 = clock();
    cpu_time_used1 = ((double)(end1 - start1)) / CLOCKS_PER_SEC;

    E = 0.5 * delta_u_2_hat[0][0] + g_hat[0][0];
    printf("能量为: %.12e\n", E);
    printf("总计算时间为: %.4e\n", cpu_time_used + cpu_time_used1);

    //// 写入坐标数据到文件
    //FILE* fp = fopen("坐标数据.txt", "w");
    //for (i = 0; i < N1; i++) {
    //    fprintf(fp, "%e ", x[i]);
    //}
    //fclose(fp);

    //// 写入傅里叶级数重构数据到文件
    //fp = fopen("傅里叶级数数据.txt", "w");
    //for (j = 0; j < N1; j++) {
    //    for (k = 0; k < N1; k++) {
    //        fprintf(fp, "%e ", uu[j * N1 + k][0]);
    //    }
    //    fprintf(fp, "\n");
    //}
    //fclose(fp);

    fftw_destroy_plan(p_forward);
    fftw_destroy_plan(p_backward);
    fftw_destroy_plan(p_forward2);
    fftw_destroy_plan(p_backward2);

    fftw_free(u);
    fftw_free(u_hat);
    fftw_free(u_hat1);
    fftw_free(u_2);
    fftw_free(u_3);
    fftw_free(u_4);
    fftw_free(f);
    fftw_free(f_hat);
    fftw_free(g);
    fftw_free(g_hat);
    fftw_free(delta_u);
    fftw_free(delta_u_2);
    fftw_free(delta_u_hat);
    fftw_free(delta_u_2_hat);

 
    free(j1);
    free(gradient);
    free(factors);
    free(factor1);

    return 0;
}

// 求数组最大值的实现
double Max(double* x) {
    double m = 0.0;
    for (int i = 0; i < n; i++) {
        if (m < fabs(x[i])) {
            m = fabs(x[i]);
        }
    }
    return m;
}
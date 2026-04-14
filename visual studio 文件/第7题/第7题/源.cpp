#include <stdio.h>
#include <stdlib.h>  
#include <fftw3.h>
#include <math.h>
#include <time.h>

void test_fft_performance(int flag) {
    double N = pow(128, 3);
    double num_tests = 100;  // 测试次数
    double total_create_time = 0.0;
    double total_execute_time = 0.0;

    for (int test = 0; test < num_tests; test++) {
        fftw_complex* in = fftw_alloc_complex(N);
        fftw_complex* out = fftw_alloc_complex(N);

        // 生成新的随机输入数据（每次测试不同）
        for (int i = 0; i < N; i++) {
            in[i][0] = rand() / (double)RAND_MAX;
            in[i][1] = rand() / (double)RAND_MAX;
        }

        // 测量创建计划时间
        clock_t start = clock();
        fftw_plan plan = fftw_plan_dft_1d(N, in, out, FFTW_BACKWARD, flag);
        double create_time = (double)(clock() - start) / CLOCKS_PER_SEC;
        total_create_time += create_time;

        // 测量执行计划时间
        start = clock();
        fftw_execute(plan);
        double execute_time = (double)(clock() - start) / CLOCKS_PER_SEC;
        total_execute_time += execute_time;

        // 清理资源
        fftw_destroy_plan(plan);
        fftw_free(in);
        fftw_free(out);
    }

    // 计算平均时间
    double avg_create = total_create_time / num_tests;
    double avg_execute = total_execute_time / num_tests;

    printf("模式: %d | 平均创建: %.6f 秒 | 平均执行: %.6f 秒 (共%d次测试)\n",
        flag, avg_create, avg_execute, num_tests);
}

int main() {
    srand((unsigned int)time(NULL)); // 初始化随机种子

    test_fft_performance(FFTW_ESTIMATE);
    test_fft_performance(FFTW_MEASURE);
    test_fft_performance(FFTW_PATIENT);

    return 0;
}
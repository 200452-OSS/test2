#include <iostream>
#include <vector>
#include <cmath>
#include <complex>
#include <iomanip>

using namespace std;

const double PI = 3.14159265358979323846;

struct Complex {
    double real;
    double imag;
};

// More accurate exact solution calculation
vector<double> exactSolution(int N, double t) {
    vector<double> u_exact(N);
    for (int i = 0; i < N; ++i) {
        double x = 2.0 * PI * i / N;
        u_exact[i] = exp(-t) * sin(x);
    }
    return u_exact;
}

double computeError(const vector<double>& u, const vector<double>& u_exact) {
    double error = 0.0;
    for (size_t i = 0; i < u.size(); ++i) {
        error = max(error, abs(u[i] - u_exact[i]));
    }
    return error;
}

void DFT(const vector<double>& u, vector<Complex>& complex_matrix) {
    int N = u.size();
    complex_matrix.resize(N);

    for (int k = 0; k < N; ++k) {
        complex_matrix[k].real = 0.0;
        complex_matrix[k].imag = 0.0;
        for (int j = 0; j < N; ++j) {
            double theta = -2.0 * PI * k * j / N;
            complex_matrix[k].real += u[j] * cos(theta);
            complex_matrix[k].imag += u[j] * sin(theta);
        }
    }
}

void IDFT(const vector<Complex>& complex_matrix, vector<double>& u) {
    int N = complex_matrix.size();
    u.resize(N);

    for (int i = 0; i < N; ++i) {
        u[i] = 0.0;
        for (int k = 0; k < N; ++k) {
            double theta = 2.0 * PI * k * i / N;
            u[i] += complex_matrix[k].real * cos(theta) - complex_matrix[k].imag * sin(theta);
        }
        u[i] /= N;
    }
}

// Modified FDF1 solver with exact time stepping
void FourierPseudospectralFDF1(int N, double dt, double total_time,
    const vector<double>& u0, vector<double>& u) {
    vector<int> k(N);
    for (int i = 0; i < N; ++i) {
        k[i] = (i < N / 2) ? i : i - N;
    }

    u = u0;
    double t = 0.0;
    vector<Complex> complex_matrix;

    // Ensure we reach exactly T=1.0
    while (t < total_time - 1e-10) { // Small tolerance for floating point
        double step = min(dt, total_time - t); // Handle final step precisely

        DFT(u, complex_matrix);

        for (int m = 0; m < N; ++m) {
            double a = pow(k[m], 2) * step;
            // Stability check
            if (a > 2.0) {
                cerr << "Warning: Unstable time step for mode " << m << endl;
            }
            complex_matrix[m].real *= (1.0 - a);
            complex_matrix[m].imag *= (1.0 - a);
        }

        IDFT(complex_matrix, u);
        t += step;
    }
}

void runFDF1TimeStepExperiment() {
    int N = 64;
    double T = 1.0;
    vector<double> time_steps = { 0.001, 0.0005, 0.00025, 0.000125, 0.0000625 };

    cout << "FDF1 Time Step Experiment (N = 64, T = 1.0)" << endl;
    cout << "¦Ó\t\tError\t\t\tConvergence Order (p)" << endl;

    vector<double> errors;
    for (double dt : time_steps) {
        vector<double> u0(N);
        for (int i = 0; i < N; ++i) {
            double x = 2.0 * PI * i / N;
            u0[i] = sin(x);
        }

        vector<double> u;
        FourierPseudospectralFDF1(N, dt, T, u0, u);

        auto u_exact = exactSolution(N, T);
        double error = computeError(u, u_exact);
        errors.push_back(error);

        cout << scientific << setprecision(8) << dt << "\t" << error << "\t";

        if (errors.size() > 1) {
            double p = log(errors[errors.size() - 2] / error) / log(2.0);
            cout << fixed << setprecision(8) << p;
        }
        cout << endl;
    }
}

int main() {
    cout << fixed << setprecision(8);
    runFDF1TimeStepExperiment();
    return 0;
}
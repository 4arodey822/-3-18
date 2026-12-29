#include <iostream>
#include <cmath>
#include <algorithm>
#include <pthread.h>
#include "Solve.h"

struct HessenbergData
{
	double* A;
	double* u;
	int n;
	int thread_id;
	int total_threads;
	int* current_step;
	bool* skip_step;
	pthread_barrier_t* barrier;
};

void HessenbergWorkerTask(HessenbergData* data)
{
	double* A = data->A;
	double* u = data->u;
	int n = data->n;
	int thread_id = data->thread_id;
	int total_threads = data->total_threads;
	pthread_barrier_t* barrier = data->barrier;

	for (int i = 0; i < n - 2; i++)
	{
		if (thread_id == total_threads - 1)
		{
			double tail_sq = 0.0;
			for (int k = i + 2; k < n; k++)
			{
				tail_sq += A[k * n + i] * A[k * n + i];
			}

			double norm_x = std::sqrt(A[(i + 1) * n + i] * A[(i + 1) * n + i] + tail_sq);
			if (norm_x < 1e-30)
			{
				*(data->skip_step) = true;
			}
			else
			{
				*(data->skip_step) = false;
				double alpha = A[(i + 1) * n + i];
				double sign = (alpha >= 0.0) ? 1.0 : -1.0;

				u[i + 1] = alpha + sign * norm_x;
				for (int k = i + 2; k < n; k++)
				{
					u[k] = A[k * n + i];
				}

				double u_norm_sq = 0.0;
				u_norm_sq = u[i + 1] * u[i + 1] + tail_sq;
				double u_norm = std::sqrt(u_norm_sq);

				for (int k = i + 1; k < n; k++)
				{
					u[k] /= u_norm;
				}
			}
		}

		pthread_barrier_wait(barrier);

		if (*(data->skip_step))
		{
			continue;
		}

		for (int j = i + thread_id; j < n; j += total_threads)
		{
			double dot = 0.0;
			for (int k = i + 1; k < n; k++)
			{
				dot += u[k] * A[k * n + j];
			}
			dot *= 2.0;

			for (int k = i + 1; k < n; k++)
			{
				A[k * n + j] -= dot * u[k];
			}
		}

		pthread_barrier_wait(barrier);

		for (int r = thread_id; r < n; r += total_threads)
		{
			double dot = 0.0;
			for (int k = i + 1; k < n; k++)
			{
				dot += A[r * n + k] * u[k];
			}
			dot *= 2.0;

			for (int k = i + 1; k < n; k++)
			{
				A[r * n + k] -= dot * u[k];
			}
		}

		pthread_barrier_wait(barrier);
	}
}

void* HessenbergThreadEntry(void* arg)
{
	HessenbergData* data = static_cast<HessenbergData*>(arg);
	HessenbergWorkerTask(data);
	return nullptr;
}

double ComputeWilkinsonShift(const double* A, int n, int m)
{
	double a11 = A[(m - 2) * n + (m - 2)];
	double a12 = A[(m - 2) * n + (m - 1)];
	double a21 = A[(m - 1) * n + (m - 2)];
	double a22 = A[(m - 1) * n + (m - 1)];

	double trace = a11 + a22;
	double det = a11 * a22 - a12 * a21;
	double disc = trace * trace - 4.0 * det;

	if (disc >= 0.0)
	{
		double sqrt_disc = std::sqrt(disc);
		double l1 = 0.5 * (trace + sqrt_disc);
		double l2 = 0.5 * (trace - sqrt_disc);
		return (std::fabs(l1 - a22) < std::fabs(l2 - a22)) ? l1 : l2;
	}

	return a22;
}

int Solve(double* A, const int n, const double w, double* x, const int num_threads)
{
	if (n <= 0 || num_threads < 0 || w <= 0.0)
	{
		return 1;
	}

	if (n == 1)
	{
		x[0] = A[0];
		return 0;
	}

	int total_threads = num_threads + 1;
	pthread_barrier_t barrier;
	pthread_barrier_init(&barrier, nullptr, total_threads);

	double* u = new double[n];
	int current_step = 0;
	bool skip_step = false;

	pthread_t* threads = new pthread_t[num_threads];
	HessenbergData* arg = new HessenbergData[total_threads];

	for (int k = 0; k < total_threads; k++)
	{
		arg[k].A = A;
		arg[k].u = u;
		arg[k].n = n;
		arg[k].thread_id = k;
		arg[k].total_threads = total_threads;
		arg[k].current_step = &current_step;
		arg[k].skip_step = &skip_step;
		arg[k].barrier = &barrier;
	}

	for (int t = 0; t < num_threads; t++)
	{
		pthread_create(&threads[t], nullptr, HessenbergThreadEntry, &arg[t]);
	}

	HessenbergWorkerTask(&arg[num_threads]);

	for (int t = 0; t < num_threads; t++)
	{
		pthread_join(threads[t], nullptr);
	}

	pthread_barrier_destroy(&barrier);
	delete[] threads;
	delete[] arg;
	delete[] u;

	for (int i = 2; i < n; i++)
	{
		for (int j = 0; j < i - 1; j++)
		{
			A[i * n + j] = 0.0;
		}
	}

	double matrix_norm = 0.0;
	for (int i = 0; i < n; i++)
	{
		double row_sum = 0.0;
		for (int j = 0; j < n; j++)
		{
			row_sum += std::fabs(A[i * n + j]);
		}
		if (row_sum > matrix_norm)
		{
			matrix_norm = row_sum;
		}
	}
	double eps = w * (matrix_norm > 0.0 ? matrix_norm : 1.0);

	double* multipliers = new double[n];
	int m = n;
	int max_iters = 10000;
	int iter = 0;

	while (m > 2 && iter < max_iters)
	{
		if (std::fabs(A[(m - 1) * n + (m - 2)]) <= eps)
		{
			x[m - 1] = A[(m - 1) * n + (m - 1)];
			m--;
			continue;
		}

		double sigma = ComputeWilkinsonShift(A, n, m);

		if (std::fabs(A[0] - sigma) < 1e-30 * (matrix_norm + 1.0))
		{
			sigma += 1e-30 * (matrix_norm + 1.0);
		}

		for (int i = 0; i < m; i++)
		{
			A[i * n + i] -= sigma;
		}

		bool breakdown = false;
		for (int j = 0; j < m - 1; j++)
		{
			double diag = A[j * n + j];
			if (std::fabs(diag) < 1e-30 * (matrix_norm + 1.0))
			{
				breakdown = true;
				break;
			}

			double l_ji = fabs(A[(j + 1) * n + j] / diag) < 1e-30 ? 0.0 : A[(j + 1) * n + j] / diag;
			multipliers[j] = l_ji;
			A[(j + 1) * n + j] = 0.0;

			for (int k = j + 1; k < m; k++)
			{
				A[(j + 1) * n + k] -= l_ji * A[j * n + k];
			}
		}

		if (breakdown)
		{
			for (int i = 0; i < m; i++)
			{
				A[i * n + i] += sigma;
			}
			A[(m - 1) * n + (m - 1)] += eps * 0.1;
			iter++;
			continue;
		}

		for (int j = 0; j < m - 1; j++)
		{
			double l_ji = multipliers[j];
			for (int i = 0; i <= j + 1; i++)
			{
				A[i * n + j] += A[i * n + (j + 1)] * l_ji;
			}
		}

		for (int i = 0; i < m; i++)
		{
			A[i * n + i] += sigma;
		}

		iter++;
	}

	if(m == 2)
	{
		double a11 = A[0];
		double a12 = A[1];
		double a21 = A[n];
		double a22 = A[n+1];

		double trace = a11 + a22;
		double det = a11 * a22 - a12 * a21;
		double disc = trace * trace - 4.0 * det;

		if (disc >= 0.0)
		{
			double sqrt_disc = std::sqrt(disc);
			double l1 = 0.5 * (trace + sqrt_disc);
			double l2 = 0.5 * (trace - sqrt_disc);
			
			if(std::fabs(l1) < std::fabs(l2))
			{
				x[0] = l2;
				x[1] = l1;
			}
			else
			{
				x[0] = l1;
				x[1] = l2;
			}
		}
		else
		{
			return 1;
		}
	}

	delete[] multipliers;

	if (iter >= max_iters)
	{
        for(int i = 0; i < m + 1; i++)
        {
            x[i] = A[i * n + i];
        }
		return 2;
	}

	return 0;
}

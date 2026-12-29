#include <cmath>
#include <pthread.h>
#include "Norms.h"

struct Data1
{
	double* A;
	double* x;
	double* trace;
	double* eigen_sum;
	int n;
	int thread_id;
	int num_threads;
	pthread_mutex_t* crit_sect;
};

struct Data2
{
	double* A;
	double* x;
	double* length_sq;
	double* eigen_sq_sum;
	int n;
	int thread_id;
	int num_threads;
	pthread_mutex_t* crit_sect;
};

void* Worker1(void* arg)
{
	Data1* data = static_cast<Data1*>(arg);
	double* A = data->A;
	double* x = data->x;
	int n = data->n;
	int thread_id = data->thread_id;
	int total_threads = data->num_threads + 1;

	double local_trace = 0.0;
	double local_eigen_sum = 0.0;

	for (int i = thread_id; i < n; i += total_threads)
	{
		local_trace += A[i * n + i];
		local_eigen_sum += x[i];
	}

	pthread_mutex_lock(data->crit_sect);
	*(data->trace) += local_trace;
	*(data->eigen_sum) += local_eigen_sum;
	pthread_mutex_unlock(data->crit_sect);

	return nullptr;
}

void* Worker2(void* arg)
{
	Data2* data = static_cast<Data2*>(arg);
	double* A = data->A;
	double* x = data->x;
	int n = data->n;
	int thread_id = data->thread_id;
	int total_threads = data->num_threads + 1;

	double local_length_sq = 0.0;
	double local_eigen_sq_sum = 0.0;

	for (int i = thread_id; i < n; i += total_threads)
	{
		local_eigen_sq_sum += x[i] * x[i];
		for(int j = 0; j < n; j++)
		{
			local_length_sq += A[i * n + j] * A[j * n + i];
		}
	}

	pthread_mutex_lock(data->crit_sect);
	*(data->length_sq) += local_length_sq;
	*(data->eigen_sq_sum) += local_eigen_sq_sum;
	pthread_mutex_unlock(data->crit_sect);

	return nullptr;
}

double Calc1(double* A, double* x, int n, int num_threads)
{
	double trace = 0.0;
	double eigen_sum = 0.0;
	int total_threads = num_threads + 1;

	pthread_t* threads = new pthread_t[total_threads];
	pthread_mutex_t crit_sect;
	pthread_mutex_init(&crit_sect, nullptr);

	Data1* arg = new Data1[total_threads];
	for (int k = 0; k < total_threads; k++)
	{
		arg[k].A = A;
		arg[k].x = x;
		arg[k].n = n;
		arg[k].trace = &trace;
		arg[k].eigen_sum = &eigen_sum;
		arg[k].thread_id = k;
		arg[k].num_threads = num_threads;
		arg[k].crit_sect = &crit_sect;
		pthread_create(&threads[k], nullptr, Worker1, &arg[k]);
	}

	for (int t = 0; t < total_threads; t++)
	{
		pthread_join(threads[t], nullptr);
	}

	pthread_mutex_destroy(&crit_sect);
	delete[] threads;
	delete[] arg;

	return fabs(trace - eigen_sum);
}

double Calc2(double* A, double* x, int n, int num_threads)
{
	double length_sq = 0.0;
	double eigen_sq_sum = 0.0;
	int total_threads = num_threads + 1;

	pthread_t* threads = new pthread_t[total_threads];
	pthread_mutex_t crit_sect;
	pthread_mutex_init(&crit_sect, nullptr);

	Data2* arg = new Data2[total_threads];
	for (int k = 0; k < total_threads; k++)
	{
		arg[k].A = A;
		arg[k].x = x;
		arg[k].n = n;
		arg[k].length_sq = &length_sq;
		arg[k].eigen_sq_sum = &eigen_sq_sum;
		arg[k].thread_id = k;
		arg[k].num_threads = num_threads;
		arg[k].crit_sect = &crit_sect;
		pthread_create(&threads[k], nullptr, Worker2, &arg[k]);
	}

	for (int t = 0; t < total_threads; t++)
	{
		pthread_join(threads[t], nullptr);
	}

	pthread_mutex_destroy(&crit_sect);
	delete[] threads;
	delete[] arg;

	return fabs(length_sq - eigen_sq_sum);
}
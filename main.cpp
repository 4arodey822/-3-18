#include <iostream>
#include <fstream>
#include <algorithm>
#include <iomanip>
#include <cmath>
#include <string>
#include <chrono>
#include "Norms.h"
#include "PrintMatrix.h"
#include "MatrixInitializer.h"
#include "Solve.h"
#include "f.h"


int main(int argc, char* argv[])
{
	int k, n, m, num_threads;
	double w;

	if (argc < 5)
	{
		std::cout << "There are not enough arguments" << '\n';
		return 1;
	}

	try
	{
		n = std::stoi(argv[1]);
		m = std::stoi(argv[2]);
		w = std::stod(argv[3]);
		k = std::stoi(argv[4]);
		num_threads = std::stoi(argv[5]) - 1;
	}
	catch (...)
	{
		std::cout << "Invalid parameter format" << '\n';
		return 1;
	}

	if ((n <= 0) || (m <= 0) || (k < 0) || (k > 4) || (num_threads < 0) || !(w > 0.0))
	{
		std::cout << "Invalid parameter format" << '\n';
		return 1;
	}

	std::string filename = "";

	if (k == 0)
	{
		if (argc < 7)
		{
			std::cout << "There are not enough arguments" << '\n';
			return 1;
		}
		filename = argv[6];
	}
	else
	{
		if (argc >= 7)
		{
			std::cout << "An excess amount of arguments" << '\n';
			return 1;
		}
	}

	double* A = new double[n*n];
	double* x = new double[n];
	int q;
	q = Init(A, k, n, m, filename);
	if (q == 0)
	{
		std::cout << "Matrix: " << '\n';
		printMatrix(A, n, n, m);

		auto start_time = std::chrono::high_resolution_clock::now();
		q = Solve(A, n, w, x, num_threads);
		auto end_time = std::chrono::high_resolution_clock::now();

		if (q != 1)
		{
			std::chrono::duration<double> duration = end_time - start_time;
			std::cout << std::defaultfloat;
			std::cout << "Solution time: " << (duration.count()) * 100.0 << " hundredths of a second" << '\n';

			std::cout << "Eigen Values: " << '\n';
			printMatrix(x, 1, n, m);

                        Init(A, k, n, m, filename);
                        std::cout << "Residual in the first invariant: " << std::scientific << std::setprecision(3) << Calc1(A, x, n, num_threads) << '\n';

                        std::cout << "Residual in the second invariant: " << std::scientific << std::setprecision(3) << Calc2(A, x, n, num_threads) << '\n';
		}
		if(q == 2)
		{
			 std::cout << "Reached allowed limit of iterations before converging" << std::endl;
		}
	}

	delete[] A;
	delete[] x;

	return 0;
}

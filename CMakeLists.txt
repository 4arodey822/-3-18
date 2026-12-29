cmake_minimum_required(VERSION 3.14)
project( CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(THREADS_PREFER_PTHREAD_FLAG ON)

add_compile_options(-O3)

find_package(Threads REQUIRED)

add_executable(solution
	main.cpp
	Norms.cpp
	PrintMatrix.cpp
	MatrixInitializer.cpp
	Solve.cpp
	f.cpp
	)
	
target_link_libraries(solution PRIVATE Threads::Threads)

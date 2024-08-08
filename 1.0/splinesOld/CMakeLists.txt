cmake_minimum_required(VERSION 3.5)
project(risk_calculator)
add_subdirectory(pybind)
pybind11_add_module(calculate_splines calculate_splines.cpp)

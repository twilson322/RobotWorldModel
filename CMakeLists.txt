cmake_minimum_required(VERSION 3.20)
project(robot_world_model CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(play SHARED src/api.cpp)
target_compile_options(play PRIVATE -O3 -march=native -ffast-math -Wall -Wextra)

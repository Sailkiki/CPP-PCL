cmake_minimum_required(VERSION 3.10)
project(pcl_beginner_project)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找PCL库
find_package(PCL 1.10 REQUIRED)

# 包含PCL头文件
include_directories(${PCL_INCLUDE_DIRS})

# 链接PCL库
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

# 添加可执行文件
add_executable(pcl_hello_world src/hello_world.cpp)
add_executable(filter src/Filter.cpp)
add_executable(features src/Features.cpp)
add_executable(stream_demo src/stream_demo.cpp)
add_executable(cloud_structure_demo src/cloud_structure_demo.cpp)

# 链接PCL库到可执行文件
target_link_libraries(pcl_hello_world ${PCL_LIBRARIES})
target_link_libraries(filter ${PCL_LIBRARIES})
target_link_libraries(features ${PCL_LIBRARIES})
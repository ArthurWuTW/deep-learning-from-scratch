cmake_minimum_required(VERSION 3.16)

add_executable(test_hello_world test_hello_world.cpp)
target_include_directories(test_hello_world PRIVATE ${CMAKE_SOURCE_DIR}/include)

add_test(NAME test_hello_world COMMAND test_hello_world)

# Author: Codex (IIC)
cmake_minimum_required(VERSION 3.16)
project(g1_sim_dds LANGUAGES CXX)
find_package(unitree_sdk2 REQUIRED)

add_executable(g1-sim-dds loco_service.cpp)
target_compile_features(g1-sim-dds PRIVATE cxx_std_17)
target_link_libraries(g1-sim-dds PRIVATE unitree_sdk2)
# ROS Foxy and the Unitree SDK can ship different libddsc versions.
get_target_property(sdk_ddsc ddsc IMPORTED_LOCATION)
get_filename_component(sdk_lib_dir "${sdk_ddsc}" DIRECTORY)
target_link_options(g1-sim-dds PRIVATE "LINKER:--disable-new-dtags")
set_target_properties(g1-sim-dds PROPERTIES INSTALL_RPATH "${sdk_lib_dir}")
install(TARGETS g1-sim-dds RUNTIME DESTINATION bin)

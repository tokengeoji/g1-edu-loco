# Author: Codex (IIC)
cmake_minimum_required(VERSION 3.16)
project(g1_loco_binding LANGUAGES CXX)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(unitree_sdk2 REQUIRED)

Python3_add_library(_g1_loco MODULE loco_client.cpp)
Python3_add_library(_g1_observe MODULE observe.cpp)
set(bindings _g1_loco _g1_observe)
option(G1_USERCTRL "Build the GPU teleop UserCtrl transport" OFF)
if(G1_USERCTRL)
    Python3_add_library(_g1_userctrl MODULE observe.cpp userctrl.cpp)
    target_compile_definitions(_g1_userctrl PRIVATE G1_USERCTRL)
    list(APPEND bindings _g1_userctrl)
endif()
# The ROS overlay also provides libddsc.so.0. Load the matching SDK libraries
# for both extensions, including the transitive dependencies of libddscxx.
get_target_property(sdk_ddsc ddsc IMPORTED_LOCATION)
get_filename_component(sdk_lib_dir "${sdk_ddsc}" DIRECTORY)
foreach(binding IN LISTS bindings)
    target_compile_features(${binding} PRIVATE cxx_std_17)
    target_link_libraries(${binding} PRIVATE unitree_sdk2)
    target_link_options(${binding} PRIVATE "LINKER:--disable-new-dtags")
    set_target_properties(${binding} PROPERTIES BUILD_RPATH "${sdk_lib_dir}" INSTALL_RPATH "${sdk_lib_dir}")
endforeach()

install(TARGETS ${bindings} LIBRARY DESTINATION .)

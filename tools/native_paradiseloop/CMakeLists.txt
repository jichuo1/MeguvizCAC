cmake_minimum_required(VERSION 3.20)
project(paradiseloop_native LANGUAGES CXX)

add_library(pl_sequence_core STATIC sequence.cpp)
target_compile_features(pl_sequence_core PUBLIC cxx_std_20)
add_executable(pl_sequence sequence_main.cpp)
target_link_libraries(pl_sequence PRIVATE pl_sequence_core)

# Reuse the solver from the project's existing scikit-learn installation. No Python runtime is linked.
file(GLOB _installed_liblinear "${CMAKE_CURRENT_SOURCE_DIR}/../../.venv/[Ll]ib/*/site-packages/sklearn/svm/src/liblinear"
                              "${CMAKE_CURRENT_SOURCE_DIR}/../../.venv/Lib/site-packages/sklearn/svm/src/liblinear")
if(_installed_liblinear)
  list(GET _installed_liblinear 0 _liblinear_default)
  set(_trainer_default ON)
else()
  set(_trainer_default OFF)
endif()
set(PL_LIBLINEAR_DIR "${_liblinear_default}" CACHE PATH "scikit-learn svm/src/liblinear source directory")
option(PL_BUILD_TRAINER "Build the whole source trainer using the existing LIBLINEAR sources" ${_trainer_default})
if(PL_BUILD_TRAINER)
  if(NOT EXISTS "${PL_LIBLINEAR_DIR}/linear.cpp" OR NOT EXISTS "${PL_LIBLINEAR_DIR}/../newrand/newrand.h")
    message(FATAL_ERROR "Set PL_LIBLINEAR_DIR to the installed sklearn/svm/src/liblinear directory")
  endif()
  add_executable(pl_train trainer.cpp source_model.cpp forest.cpp linear.cpp lexical.cpp promo.cpp score.cpp
                 "${PL_LIBLINEAR_DIR}/linear.cpp" "${PL_LIBLINEAR_DIR}/tron.cpp")
  target_include_directories(pl_train PRIVATE "${PL_LIBLINEAR_DIR}")
  target_link_libraries(pl_train PRIVATE pl_sequence_core)
  add_custom_command(TARGET pl_train POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
      "${PL_LIBLINEAR_DIR}/COPYRIGHT" "$<TARGET_FILE_DIR:pl_train>/LIBLINEAR-COPYRIGHT.txt")
  file(GLOB _sklearn_notices "${PL_LIBLINEAR_DIR}/../../../../scikit_learn-*.dist-info/licenses/COPYING")
  if(_sklearn_notices)
    list(GET _sklearn_notices 0 _sklearn_notice)
    add_custom_command(TARGET pl_train POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${_sklearn_notice}" "$<TARGET_FILE_DIR:pl_train>/SCIKIT-LEARN-COPYING.txt")
  endif()
endif()

option(PL_BUILD_PILOT "Build the LibTorch neural training experiment" OFF)
if(PL_BUILD_PILOT)
  add_executable(pl_pilot pilot.cpp)
  target_compile_features(pl_pilot PRIVATE cxx_std_20)
  set(TORCH_ROOT "" CACHE PATH "Windows prebuilt torch directory containing include/ and lib/")
  if(MSVC AND TORCH_ROOT)
    # Only precompiled tensor operators are used. This path needs no CUDA compiler.
    target_include_directories(pl_pilot SYSTEM PRIVATE
      "${TORCH_ROOT}/include" "${TORCH_ROOT}/include/torch/csrc/api/include")
    target_link_libraries(pl_pilot PRIVATE
      "${TORCH_ROOT}/lib/c10.lib" "${TORCH_ROOT}/lib/torch_cpu.lib" "${TORCH_ROOT}/lib/torch.lib")
    if(EXISTS "${TORCH_ROOT}/lib/torch_cuda.lib")
      target_link_libraries(pl_pilot PRIVATE "${TORCH_ROOT}/lib/torch_cuda.lib")
      target_link_options(pl_pilot PRIVATE "/INCLUDE:?warp_size@cuda@at@@YAHXZ")
    endif()
    target_compile_options(pl_pilot PRIVATE /bigobj /utf-8 /Zc:__cplusplus)
  else()
    find_package(Torch REQUIRED)
    target_link_libraries(pl_pilot PRIVATE ${TORCH_LIBRARIES})
  endif()
endif()

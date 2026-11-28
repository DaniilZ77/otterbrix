cmake_minimum_required(VERSION 3.22)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(otterbrix_diskann_fork LANGUAGES CXX)
    enable_testing()
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The pinned C++ IP-DiskANN fork requires Linux (libaio).")
endif()
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    message(FATAL_ERROR "The pinned C++ IP-DiskANN fork requires x86-64 with AVX2/FMA.")
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)
find_package(Boost REQUIRED)
find_path(DISKANN_MKL_INCLUDE_DIR NAMES mkl.h PATH_SUFFIXES mkl REQUIRED)
find_library(DISKANN_MKL_RUNTIME_LIBRARY NAMES mkl_rt REQUIRED)
find_path(DISKANN_AIO_INCLUDE_DIR NAMES libaio.h REQUIRED)
find_library(DISKANN_AIO_LIBRARY NAMES aio REQUIRED)

add_library(otterbrix_diskann STATIC
    src/abstract_data_store.cpp
    src/abstract_index.cpp
    src/ann_exception.cpp
    src/disk_utils.cpp
    src/distance.cpp
    src/filter_utils.cpp
    src/in_mem_data_store.cpp
    src/in_mem_graph_store.cpp
    src/index.cpp
    src/index_factory.cpp
    src/linux_aligned_file_reader.cpp
    src/logger.cpp
    src/math_utils.cpp
    src/memory_mapper.cpp
    src/natural_number_map.cpp
    src/natural_number_set.cpp
    src/partition.cpp
    src/pq.cpp
    src/pq_data_store.cpp
    src/pq_flash_index.cpp
    src/pq_l2_distance.cpp
    src/scratch.cpp
    src/utils.cpp
)
add_library(otterbrix::diskann ALIAS otterbrix_diskann)

set_target_properties(otterbrix_diskann PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(otterbrix_diskann SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${DISKANN_MKL_INCLUDE_DIR}
    ${DISKANN_AIO_INCLUDE_DIR}
)
target_compile_definitions(otterbrix_diskann PRIVATE MKL_ILP64 USE_AVX2)
# Upstream code predates Otterbrix's warning policy; keep its warnings local.
target_compile_options(otterbrix_diskann PRIVATE -w -mavx2 -mfma -msse2)
target_link_libraries(otterbrix_diskann PUBLIC
    Boost::boost
    OpenMP::OpenMP_CXX
    Threads::Threads
    ${DISKANN_MKL_RUNTIME_LIBRARY}
    ${DISKANN_AIO_LIBRARY}
    ${CMAKE_DL_LIBS}
)

if(DEV_MODE)
    add_executable(otterbrix_diskann_fork_smoke tests/fork_smoke.cpp)
    target_link_libraries(otterbrix_diskann_fork_smoke PRIVATE otterbrix_diskann)
    add_test(NAME diskann_fork_smoke COMMAND otterbrix_diskann_fork_smoke)
endif()

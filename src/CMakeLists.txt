# Collect source files
file(GLOB_RECURSE CPP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/cpp/*.cpp)
file(GLOB_RECURSE CUDA_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/cuda/*.cu)
file(GLOB_RECURSE HEADERS ${CMAKE_CURRENT_SOURCE_DIR}/include/*.h ${CMAKE_CURRENT_SOURCE_DIR}/include/*.cuh)

# Create executable
add_executable(${PROJECT_NAME} 
    ${CPP_SOURCES}
    ${CUDA_SOURCES}
)

# Set properties for CUDA compilation
set_target_properties(${PROJECT_NAME} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# Link libraries
target_link_libraries(${PROJECT_NAME}
    ${CUDA_LIBRARIES}
    cudart
)

# Optionally create a library version
add_library(${PROJECT_NAME}_lib STATIC
    ${CPP_SOURCES}
    ${CUDA_SOURCES}
)

set_target_properties(${PROJECT_NAME}_lib PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

target_link_libraries(${PROJECT_NAME}_lib
    ${CUDA_LIBRARIES}
    cudart
)
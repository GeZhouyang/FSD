CMAKE_MINIMUM_REQUIRED(VERSION 3.9 FATAL_ERROR)

project(PSEv3)

find_package(HOOMD CONFIG REQUIRED)
message(STATUS "Found HOOMD: ${HOOMD_DIR}")
message(STATUS "HOOMD LONGREAL SIZE: ${HOOMD_LONGREAL_SIZE}")
message(STATUS "HOOMD SINGLE PRECISION: ${HOOMD_SINGLE_PRECISION}")

# plugins must be built as shared libraries
if (ENABLE_STATIC)
    message(SEND_ERROR "Plugins cannot be built against a statically compiled hoomd")
endif (ENABLE_STATIC)

set(BUILD_SHARED_LIBS on)

set(PYTHON_MODULE_BASE_DIR ${CMAKE_INSTALL_PREFIX})
message(STATUS "Install plugin to: " ${PYTHON_MODULE_BASE_DIR})

# add subdirectories
add_subdirectory(source)

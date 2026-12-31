cmake_minimum_required(VERSION 3.21)
project(ApiAudit LANGUAGES CXX)

# Standalone client of the Windows CPU DLLs. The parent CMake project builds the same source against the static SDK.
get_filename_component(physx "${CMAKE_CURRENT_LIST_DIR}/../../../physx" ABSOLUTE)
set(AVBD_SDK_CONFIG "checked" CACHE STRING "Windows CPU SDK configuration (checked or release)")
if(NOT AVBD_SDK_CONFIG MATCHES "^(checked|release)$")
    message(FATAL_ERROR "Expected checked or release")
endif()
set(AVBD_SDK_BIN_DIR "" CACHE PATH "Override SDK DLLs and import libraries")
set(sdkBin "${AVBD_SDK_BIN_DIR}")
if(NOT sdkBin AND AVBD_SDK_CONFIG STREQUAL "checked" AND DEFINED checked)
    set(sdkBin "${checked}") # Compatibility with the original Checked-only client.
endif()
if(NOT sdkBin)
    set(sdkBin "${physx}/bin/win.x86_64.vc143.md/${AVBD_SDK_CONFIG}")
endif()
if(NOT EXISTS "${sdkBin}/PhysX_64.dll")
    message(FATAL_ERROR "Build the requested x64 dynamic SDK first or set -DAVBD_SDK_BIN_DIR=...")
endif()
add_executable(ApiAudit ApiAudit.cpp)
target_compile_definitions(ApiAudit PRIVATE NOMINMAX $<$<STREQUAL:${AVBD_SDK_CONFIG},checked>:PX_CHECKED=1>)
target_include_directories(ApiAudit PRIVATE .. "${physx}/include" "${physx}/snippets/snippetdeformablevolumeavbd")
target_link_directories(ApiAudit PRIVATE "${sdkBin}")
target_link_libraries(ApiAudit PRIVATE PhysXExtensions_static_64 PhysX_64 PhysXCooking_64
    PhysXCommon_64 PhysXFoundation_64 PhysXPvdSDK_static_64)
set_property(TARGET ApiAudit PROPERTY VS_DEBUGGER_WORKING_DIRECTORY "${sdkBin}")

enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME sdk.public.ApiAudit COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/../check_api.py" "$<TARGET_FILE:ApiAudit>" --sdk-bin "${sdkBin}")
set_tests_properties(sdk.public.ApiAudit PROPERTIES TIMEOUT 120)

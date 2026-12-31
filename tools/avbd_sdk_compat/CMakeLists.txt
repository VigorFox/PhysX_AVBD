cmake_minimum_required(VERSION 3.21)
project(AvbdSdkCompat LANGUAGES CXX)

# Standalone headless SDK compatibility suite isolated from upstream physx/snippets/.
# Links against an already-built Windows x64 dynamic PhysX SDK (checked or release)
# and stages the SDK runtime DLLs next to the compatibility binaries.

get_filename_component(physx "${CMAKE_CURRENT_LIST_DIR}/../../physx" ABSOLUTE)
get_filename_component(toolsDir "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)

set(AVBD_SDK_CONFIG "checked" CACHE STRING "Windows x64 dynamic SDK configuration (checked or release)")
if(NOT AVBD_SDK_CONFIG MATCHES "^(checked|release)$")
    message(FATAL_ERROR "AVBD_SDK_CONFIG must be checked or release")
endif()

set(AVBD_SDK_BIN_DIR "" CACHE PATH "Directory containing PhysX_64.dll and SDK import/static libraries")
set(sdkBin "${AVBD_SDK_BIN_DIR}")
if(NOT sdkBin)
    set(sdkBin "${physx}/bin/win.x86_64.vc143.md/${AVBD_SDK_CONFIG}")
endif()
if(NOT EXISTS "${sdkBin}/PhysX_64.dll")
    message(FATAL_ERROR "Build the x64 dynamic SDK first or pass -DAVBD_SDK_BIN_DIR=<dir> containing PhysX_64.dll")
endif()

set(AVBD_RAPIDJSON_INCLUDE_DIR "" CACHE PATH "Optional rapidjson include directory for vehicle serialization snippets")
set(rapidjsonInclude "${AVBD_RAPIDJSON_INCLUDE_DIR}")
if(NOT rapidjsonInclude AND DEFINED ENV{PM_rapidjson_PATH} AND EXISTS "$ENV{PM_rapidjson_PATH}/include/rapidjson/document.h")
    set(rapidjsonInclude "$ENV{PM_rapidjson_PATH}/include")
endif()
if(NOT rapidjsonInclude AND DEFINED ENV{PM_PACKAGES_ROOT})
    file(GLOB rapidjsonCandidates "$ENV{PM_PACKAGES_ROOT}/chk/rapidjson/*/include")
    foreach(cand ${rapidjsonCandidates})
        if(EXISTS "${cand}/rapidjson/document.h")
            set(rapidjsonInclude "${cand}")
            break()
        endif()
    endforeach()
endif()
if(NOT rapidjsonInclude)
    file(GLOB rapidjsonCandidates "D:/packman-repo/chk/rapidjson/*/include" "$ENV{USERPROFILE}/.packman/chk/rapidjson/*/include")
    foreach(cand ${rapidjsonCandidates})
        if(EXISTS "${cand}/rapidjson/document.h")
            set(rapidjsonInclude "${cand}")
            break()
        endif()
    endforeach()
endif()

if(MSVC)
    add_compile_options(/fp:fast)
endif()

set(compatOutDir "${CMAKE_BINARY_DIR}/bin/${AVBD_SDK_CONFIG}")

set(commonDefs
    WIN32 WIN64
    _CRT_SECURE_NO_DEPRECATE _CRT_NONSTDC_NO_DEPRECATE _WINSOCK_DEPRECATED_NO_WARNINGS
    PX_PUBLIC_RELEASE=1 PX_NVTX=0
)
if(AVBD_SDK_CONFIG STREQUAL "checked")
    list(APPEND commonDefs PX_CHECKED=1 PX_SUPPORT_PVD=1 PX_SUPPORT_OMNI_PVD=1)
else()
    list(APPEND commonDefs PX_SUPPORT_PVD=0 PX_SUPPORT_OMNI_PVD=0)
endif()

add_library(AvbdCompatSnippetUtils STATIC "${physx}/snippets/snippetutils/SnippetUtils.cpp")
target_compile_definitions(AvbdCompatSnippetUtils PRIVATE ${commonDefs})
target_include_directories(AvbdCompatSnippetUtils PUBLIC "${physx}/include" "${physx}/snippets")

set(vehicleCommonBuilt OFF)
if(rapidjsonInclude AND EXISTS "${rapidjsonInclude}/rapidjson/document.h")
    file(GLOB vehicleCommonSources
        "${physx}/snippets/snippetvehiclecommon/SnippetVehicleHelpers.cpp"
        "${physx}/snippets/snippetvehiclecommon/base/*.cpp"
        "${physx}/snippets/snippetvehiclecommon/directdrivetrain/*.cpp"
        "${physx}/snippets/snippetvehiclecommon/enginedrivetrain/*.cpp"
        "${physx}/snippets/snippetvehiclecommon/physxintegration/*.cpp"
        "${physx}/snippets/snippetvehiclecommon/serialization/*.cpp"
    )
    add_library(AvbdCompatVehicleCommon STATIC ${vehicleCommonSources})
    target_compile_definitions(AvbdCompatVehicleCommon PRIVATE ${commonDefs})
    target_include_directories(AvbdCompatVehicleCommon PUBLIC
        "${physx}/include"
        "${physx}/snippets"
        "${rapidjsonInclude}"
    )
    set(vehicleCommonBuilt ON)
else()
    message(WARNING "rapidjson not found; vehicle compatibility targets will be skipped. Pass -DAVBD_RAPIDJSON_INCLUDE_DIR=...")
endif()

set(sdkLibs
    PhysXExtensions_static_64
    PhysXPvdSDK_static_64
    PhysX_64
    PhysXVehicle_static_64
    PhysXCharacterKinematic_static_64
    PhysXCooking_64
    PhysXCommon_64
    PhysXFoundation_64
    SceneQuery_static_64
    PhysXTask_static_64
)

set(runtimeDlls
    PhysX_64.dll
    PhysXCommon_64.dll
    PhysXFoundation_64.dll
    PhysXCooking_64.dll
)
if(EXISTS "${sdkBin}/PhysXGpu_64.dll")
    list(APPEND runtimeDlls PhysXGpu_64.dll)
endif()
if(AVBD_SDK_CONFIG STREQUAL "checked" AND EXISTS "${sdkBin}/PVDRuntime_64.dll")
    list(APPEND runtimeDlls PVDRuntime_64.dll)
endif()

set(copyCommands COMMAND "${CMAKE_COMMAND}" -E make_directory "${compatOutDir}")
foreach(dll ${runtimeDlls})
    list(APPEND copyCommands COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${sdkBin}/${dll}" "${compatOutDir}/${dll}")
endforeach()
add_custom_target(AvbdCompatSyncDlls ALL ${copyCommands} COMMENT "Staging SDK runtime DLLs into ${compatOutDir}")

function(avbd_compat_snippet name isVehicle)
    string(TOLOWER "${name}" lowerName)
    set(compatDir "${CMAKE_CURRENT_LIST_DIR}/snippets/snippet${lowerName}")
    set(upstreamDir "${physx}/snippets/snippet${lowerName}")

    file(GLOB compatCpp "${compatDir}/*.cpp")
    file(GLOB upstreamCpp "${upstreamDir}/*.cpp")
    set(sources "${physx}/snippets/snippetcommon/ClassicMain.cpp" ${compatCpp})
    foreach(src ${upstreamCpp})
        get_filename_component(base "${src}" NAME)
        if(base MATCHES "Render\\.cpp$")
            continue()
        endif()
        if(NOT EXISTS "${compatDir}/${base}")
            list(APPEND sources "${src}")
        endif()
    endforeach()

    set(target "Snippet${name}")
    add_executable(${target} ${sources})
    add_dependencies(${target} AvbdCompatSyncDlls)
    target_compile_definitions(${target} PRIVATE ${commonDefs})
    target_include_directories(${target} PRIVATE
        "${compatDir}"
        "${upstreamDir}"
        "${physx}/snippets"
        "${physx}/include"
        "${physx}/pvdruntime/include"
        "${physx}/source/physxextensions/src"
    )
    target_link_directories(${target} PRIVATE "${sdkBin}")
    target_link_libraries(${target} PRIVATE ${sdkLibs} AvbdCompatSnippetUtils)
    if(isVehicle)
        target_include_directories(${target} PRIVATE "${rapidjsonInclude}")
        target_link_libraries(${target} PRIVATE AvbdCompatVehicleCommon)
    endif()
    if(name STREQUAL "OmniPvd" AND EXISTS "${sdkBin}/PVDRuntime_64.lib")
        target_link_libraries(${target} PRIVATE PVDRuntime_64)
    endif()
    set_target_properties(${target} PROPERTIES
        OUTPUT_NAME "Snippet${name}_64"
        RUNTIME_OUTPUT_DIRECTORY "${compatOutDir}"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${compatOutDir}"
        RUNTIME_OUTPUT_DIRECTORY_CHECKED "${compatOutDir}"
        RUNTIME_OUTPUT_DIRECTORY_PROFILE "${compatOutDir}"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${compatOutDir}"
    )
endfunction()

set(coreSnippets
    BVHStructure CCD ContactModification ContactReport ContactReportCCD
    CustomConvex CustomGeometry CustomGeometryCollision CustomGeometryQueries
    CustomJoint CustomProfiler DelayLoadHook FixedTendon Gyroscopic
    LoadCollection MassProperties MBP MimicJoint MultiPruners MultiThreading
    PrunerSerialization RackJoint SpatialTendon SplitFetchResults SplitSim
    ToleranceScale Triggers
)
if(AVBD_SDK_CONFIG STREQUAL "checked" AND EXISTS "${sdkBin}/PVDRuntime_64.lib")
    list(APPEND coreSnippets OmniPvd)
endif()

foreach(s ${coreSnippets})
    avbd_compat_snippet(${s} OFF)
endforeach()

set(vehicleSnippets
    VehicleCustomSuspension VehicleCustomTire VehicleDirectDrive
    VehicleFourWheelDrive VehicleMultithreading VehicleTankDrive VehicleTruck
)
if(vehicleCommonBuilt)
    foreach(s ${vehicleSnippets})
        avbd_compat_snippet(${s} ON)
    endforeach()
endif()

enable_testing()
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(compatRunners
    run_snippet_bvh_structure run_snippet_ccd
    run_snippet_contact_modification run_snippet_contact_report
    run_snippet_contact_report_ccd run_snippet_custom_convex
    run_snippet_custom_geometry run_snippet_custom_geometry_collision
    run_snippet_custom_geometry_queries run_snippet_custom_joint
    run_snippet_custom_joint_modes run_snippet_custom_profiler
    run_snippet_delay_load_hook run_snippet_fixed_tendon
    run_snippet_fixed_tendon_modes run_snippet_gyroscopic
    run_snippet_load_collection run_snippet_mass_properties
    run_snippet_mbp run_snippet_mimic_joint
    run_snippet_mimic_joint_modes run_snippet_multi_pruners
    run_snippet_multithreading run_snippet_omni_pvd
    run_snippet_pruner_serialization run_snippet_rack_joint
    run_avbd_rigid_deep_overlap run_avbd_rigid_finite_impulse_offcenter
    run_avbd_rigid_restitution_spatial run_snippet_spatial_tendon
    run_snippet_spatial_tendon_modes run_snippet_split_fetch_results
    run_snippet_splitsim run_snippet_tolerance_scale
    run_snippet_triggers
)
if(vehicleCommonBuilt)
    list(APPEND compatRunners
        run_snippet_vehicle_custom_suspension
        run_snippet_vehicle_custom_tire run_snippet_vehicle_direct_drive
        run_snippet_vehicle_four_wheel_drive run_snippet_vehicle_multithreading
        run_snippet_vehicle_tank_drive run_snippet_vehicle_truck
    )
endif()

foreach(runner ${compatRunners})
    add_test(NAME "sdk.${runner}" COMMAND "${Python3_EXECUTABLE}" -B
        "${toolsDir}/${runner}_headless.py"
        --bin-dir "${compatOutDir}" --mode acceptance)
    set_tests_properties("sdk.${runner}" PROPERTIES LABELS sdk TIMEOUT 300 RUN_SERIAL TRUE)
    if(runner MATCHES "^run_snippet_(custom_profiler|omni_pvd)$")
        set_property(TEST "sdk.${runner}" APPEND PROPERTY LABELS sdk_instrumentation)
    endif()
endforeach()

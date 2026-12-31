cmake_minimum_required(VERSION 3.21)
project(AvbdHeadless LANGUAGES C CXX)

# Build the same SDK and headless translation units as the interactive examples.
# No OpenGL, CUDA, PVD connection or private build cache is required.
get_filename_component(sdk "${CMAKE_CURRENT_LIST_DIR}/../../physx" ABSOLUTE)
set(PX_GENERATE_GPU_PROJECTS OFF CACHE BOOL "" FORCE)
set(PX_GENERATE_STATIC_LIBRARIES ON CACHE BOOL "" FORCE)
set(NV_USE_STATIC_WINCRT OFF CACHE BOOL "" FORCE)
add_subdirectory("${sdk}" sdk EXCLUDE_FROM_ALL)
# Only the private static fixture SDK understands the strict-step opt-in.
target_compile_definitions(LowLevelDynamics PRIVATE PX_AVBD_TEST_FIXTURES=1)

option(AVBD_HEADLESS_WSL1 "Use non-PI mutexes in static test clients on WSL 1" OFF)
set(headless_main "${sdk}/snippets/snippetcommon/ClassicMain.cpp")
if(AVBD_HEADLESS_WSL1)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "AVBD_HEADLESS_WSL1 requires a Linux target")
    endif()
    set(headless_main "${CMAKE_CURRENT_LIST_DIR}/Wsl1Main.cpp")
endif()

add_library(HeadlessUtils STATIC "${sdk}/snippets/snippetutils/SnippetUtils.cpp")
target_link_libraries(HeadlessUtils PUBLIC physx_lib)
target_compile_features(HeadlessUtils PUBLIC cxx_std_17)
target_compile_definitions(HeadlessUtils PUBLIC PX_PHYSX_STATIC_LIB
    $<$<CONFIG:checked>:PX_CHECKED=1> $<$<CONFIG:checked>:NDEBUG>)

function(avbd_example name entry)
    string(TOLOWER "${name}" folder)
    set(dir "${sdk}/snippets/snippet${folder}")
    add_executable(Snippet${name} "${headless_main}"
        "${dir}/Snippet${entry}.cpp" "${dir}/Snippet${entry}Headless.cpp" ${ARGN})
    target_link_libraries(Snippet${name} PRIVATE HeadlessUtils)
    set_target_properties(Snippet${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>")
endfunction()

avbd_example(HelloWorld HelloWorld)
avbd_example(Joint Joint)
avbd_example(GearJoint GearJoint)
avbd_example(JointDrive JointDrive)
avbd_example(ArticulationRC Articulation)
avbd_example(Chainmail Chainmail)
avbd_example(DeformableSurfaceAVBD DeformableSurfaceAVBD)
target_include_directories(SnippetDeformableSurfaceAVBD PRIVATE "${sdk}/source/geomutils/include")
avbd_example(DeformableVolumeAVBD DeformableVolumeAVBD)
target_include_directories(SnippetDeformableVolumeAVBD PRIVATE
    "${sdk}/source/geomutils/include" "${sdk}/source/physxextensions/src")

enable_testing()
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
function(avbd_test test runner)
    add_test(NAME "${test}" COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_LIST_DIR}/../run_snippet_${runner}.py"
        --bin-dir "$<TARGET_FILE_DIR:SnippetHelloWorld>" ${ARGN})
    set_tests_properties("${test}" PROPERTIES TIMEOUT 600)
endfunction()

foreach(solver avbd pgs tgs)
    foreach(example hello_world joint articulation_rc)
        avbd_test("${solver}.${example}" "${example}_headless" --solver "${solver}" --cases gated)
    endforeach()
endforeach()
foreach(case passive drive)
    add_test(NAME avbd.gear.${case} COMMAND SnippetGearJoint --headless --solver=avbd
        --case=${case} --frames=360 --dispatcher-threads=2)
    set_tests_properties(avbd.gear.${case} PROPERTIES LABELS "retained;gear" TIMEOUT 60)
endforeach()
foreach(suite avbd_headless avbd_reference_gate_policy)
    add_test(NAME harness.${suite} COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_LIST_DIR}/../test_${suite}.py")
    set_tests_properties(harness.${suite} PROPERTIES LABELS harness TIMEOUT 60)
endforeach()
avbd_test(avbd.drive joint_drive_headless --solver avbd)
avbd_test(avbd.chainmail avbd_migrations --snippet chainmail --solver avbd)
# No command-line case selects the same CPU setup as the interactive demo.
add_test(NAME avbd.surface.demo COMMAND SnippetDeformableSurfaceAVBD)
set_tests_properties(avbd.surface.demo PROPERTIES TIMEOUT 120 LABELS "sheet;retained"
    ENVIRONMENT "PHYSX_SNIPPET_HEADLESS=0")
avbd_test(avbd.surface avbd_migrations --snippet surface --solver avbd)
# Exercise translated replicas, dense self contact and a higher iteration
# count independently of the timing probe. Keep the snippet's physical gates.
function(avbd_drape_test name scene iterations)
    add_test(NAME avbd.surface.${name} COMMAND SnippetDeformableSurfaceAVBD --headless
        --solver=avbd --case=${scene} --frames=180 --dispatcher-threads=4 --iterations=${iterations})
    set_tests_properties(avbd.surface.${name} PROPERTIES LABELS "retained;sheet;stress" TIMEOUT 300)
endfunction()
avbd_drape_test(replicas static-box-four-sheets 4)
avbd_drape_test(dense static-box-99 4)
avbd_drape_test(twelve_iterations static-box-50 12)
avbd_drape_test(replicas_avx static-box-four-sheets 4)
avbd_drape_test(dense_avx static-box-99 4)
set_tests_properties(avbd.surface.replicas_avx avbd.surface.dense_avx PROPERTIES
    ENVIRONMENT "PHYSX_AVBD_CPU_ISA=avx")

# The full matrix also contains stress cases. See docs/AVBD_API_BEHAVIOR_AUDIT.md.
avbd_test(avbd.volume avbd_migrations --snippet volume --solver avbd --cases
    ground,rolling-sphere,static-box,dynamic-box,rigid-on-soft-separated,soft-soft,soft-soft-unloaded,embedded-sync,embedded-same-count,buffer-mutation)
# Keep the original 360-step floor impact as an independent, required check.
avbd_test(avbd.volume.secondary_impact avbd_migrations --snippet volume --solver avbd --cases soft-soft-recovery)
foreach(case free-fall-triplet rigid-on-soft rigid-squeeze visual-showcase)
    avbd_test(avbd.volume.${case} avbd_migrations --snippet volume --solver avbd --cases ${case})
    set_tests_properties(avbd.volume.${case} PROPERTIES LABELS "volume;extended")
endforeach()
foreach(kind Surface Volume)
    add_test(NAME "avbd.reject.${kind}" COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_LIST_DIR}/../check_avbd_rejections.py"
        "$<TARGET_FILE:SnippetDeformable${kind}AVBD>" "${kind}")
    set_tests_properties("avbd.reject.${kind}" PROPERTIES TIMEOUT 120)
endforeach()

# Public SDK probes inherited from the previous solver. Keep failure status
# independent from unsupported-case reporting and from the selected backend.
function(avbd_probe name source)
    add_executable(${name} "${source}")
    target_link_libraries(${name} PRIVATE HeadlessUtils)
    set_target_properties(${name} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin/$<CONFIG>")
endfunction()

avbd_probe(HingeEnergy HingeEnergy.cpp)
target_include_directories(HingeEnergy PRIVATE "${sdk}/source/lowleveldynamics/src")
foreach(isa native avx sse2)
    add_test(NAME avbd.surface.hinge.${isa} COMMAND HingeEnergy)
    set_tests_properties(avbd.surface.hinge.${isa} PROPERTIES LABELS "retained;sheet" TIMEOUT 15
        ENVIRONMENT "PHYSX_AVBD_CPU_ISA=${isa}")
endforeach()

avbd_probe(BoundedContact BoundedContact.cpp)
target_include_directories(BoundedContact PRIVATE "${sdk}/source/lowleveldynamics/src/avbd")
add_test(NAME avbd.contact.bounded COMMAND BoundedContact)
set_tests_properties(avbd.contact.bounded PROPERTIES LABELS "retained;contact" TIMEOUT 15)

avbd_probe(joint_impact_energy_test joint_impact_energy_test.cpp)
avbd_probe(joint_impact_stress_test joint_impact_stress_test.cpp)
foreach(solver avbd tgs)
    foreach(joint revolute prismatic)
        add_test(NAME "${solver}.chain.${joint}" COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_LIST_DIR}/check_chain.py" "$<TARGET_FILE:joint_impact_energy_test>"
            "${solver}" "${joint}")
        set_tests_properties("${solver}.chain.${joint}" PROPERTIES LABELS "retained;chain" TIMEOUT 90)
    endforeach()
endforeach()

foreach(suite fracture hinge_wake impact_energy impact_stress)
    add_test(NAME "avbd.chain.${suite}" COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_LIST_DIR}/../run_joint_${suite}.py"
        --bin-dir "$<TARGET_FILE_DIR:joint_impact_energy_test>"
        --output-root "${CMAKE_BINARY_DIR}/results/$<CONFIG>/${suite}")
    set_tests_properties("avbd.chain.${suite}" PROPERTIES LABELS "retained;chain" TIMEOUT 600)
endforeach()
set_property(TEST avbd.chain.impact_stress APPEND PROPERTY LABELS stress)

foreach(probe ArticulationGravity FreePatch CapsuleMomentum CcdOwnership VolumeMaterial)
    avbd_probe(${probe} ${probe}.cpp)
    add_test(NAME "avbd.public.${probe}" COMMAND ${probe})
    set_tests_properties("avbd.public.${probe}" PROPERTIES LABELS "retained;public" TIMEOUT 60)
endforeach()

target_include_directories(VolumeMaterial PRIVATE "${sdk}/snippets/snippetdeformablevolumeavbd")

add_test(NAME avbd.public.CapsuleFree COMMAND CapsuleMomentum free)
add_test(NAME avbd.public.CapsuleReverse COMMAND CapsuleMomentum reverse)
set_tests_properties(avbd.public.CapsuleFree avbd.public.CapsuleReverse PROPERTIES LABELS "retained;public" TIMEOUT 60)

# Run separately so that concurrent tests never contaminate the timings.
avbd_probe(ApiAudit api_audit/ApiAudit.cpp)
target_include_directories(ApiAudit PRIVATE "${CMAKE_CURRENT_LIST_DIR}" "${sdk}/snippets/snippetdeformablevolumeavbd")
add_test(NAME avbd.public.ApiAudit COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/check_api.py" "$<TARGET_FILE:ApiAudit>")
set_tests_properties(avbd.public.ApiAudit PROPERTIES LABELS "retained;public" TIMEOUT 90)

avbd_probe(DrapeTiming DrapeTiming.cpp)
target_include_directories(DrapeTiming PRIVATE "${sdk}/snippets/snippetdeformablesurfaceavbd")

avbd_probe(avbd_surface_controls SurfaceControls.cpp)
foreach(probe self swept approaching friction reinsert live)
    add_test(NAME "avbd.sheet.${probe}" COMMAND avbd_surface_controls "${probe}")
    set_tests_properties("avbd.sheet.${probe}" PROPERTIES LABELS "retained;sheet" TIMEOUT 60)
endforeach()

# The migration runner covers two workers. Check the same physical
# bounds with both wider dispatchers, without comparing pose hashes.
foreach(workers 4 8)
    add_test(NAME avbd.volume.visual-showcase.${workers}workers COMMAND SnippetDeformableVolumeAVBD
        --headless --solver=avbd --case=visual-showcase --frames=360 --dispatcher-threads=${workers} --particle3)
    set_tests_properties(avbd.volume.visual-showcase.${workers}workers PROPERTIES LABELS "volume;extended" TIMEOUT 600)
endforeach()

add_test(NAME avbd.volume.squeeze_30hz COMMAND SnippetDeformableVolumeAVBD --headless
    --solver=avbd --case=rigid-squeeze --particle3 --dt=0.03333333333333333
    --iterations=8 --frames=90 --dispatcher-threads=2)
set_tests_properties(avbd.volume.squeeze_30hz PROPERTIES LABELS "volume;retained" TIMEOUT 120)
add_test(NAME avbd.volume.step_policy COMMAND "${Python3_EXECUTABLE}" -B
    "${CMAKE_CURRENT_LIST_DIR}/check_step_policy.py" "$<TARGET_FILE:SnippetDeformableVolumeAVBD>")
set_tests_properties(avbd.volume.step_policy PROPERTIES LABELS "volume;retained" TIMEOUT 150)

get_property(avbd_fixture_tests DIRECTORY PROPERTY TESTS)
set_property(TEST ${avbd_fixture_tests} APPEND PROPERTY ENVIRONMENT "PHYSX_AVBD_STRICT_STEP=1")

# Optional standalone dynamic SDK compatibility binaries built from tools/avbd_sdk_compat/.
set(AVBD_SDK_BIN_DIR "" CACHE PATH "Directory containing the standalone tools/avbd_sdk_compat binaries")
if(AVBD_SDK_BIN_DIR)
    if(NOT EXISTS "${AVBD_SDK_BIN_DIR}/SnippetCCD_64.exe")
        message(FATAL_ERROR "AVBD_SDK_BIN_DIR must contain the built tools/avbd_sdk_compat binaries")
    endif()
    foreach(runner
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
        run_snippet_triggers run_snippet_vehicle_custom_suspension
        run_snippet_vehicle_custom_tire run_snippet_vehicle_direct_drive
        run_snippet_vehicle_four_wheel_drive run_snippet_vehicle_multithreading
        run_snippet_vehicle_tank_drive run_snippet_vehicle_truck)
        add_test(NAME "sdk.${runner}" COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_LIST_DIR}/../${runner}_headless.py"
            --bin-dir "${AVBD_SDK_BIN_DIR}" --mode acceptance)
        set_tests_properties("sdk.${runner}" PROPERTIES LABELS sdk TIMEOUT 300 RUN_SERIAL TRUE)
        # Release omits OmniPVD and profiler zones. Keep the full suite visible
        # and let Release callers explicitly exclude the instrumentation label.
        if(runner MATCHES "^run_snippet_(custom_profiler|omni_pvd)$")
            set_property(TEST "sdk.${runner}" APPEND PROPERTY LABELS sdk_instrumentation)
        endif()
    endforeach()
endif()

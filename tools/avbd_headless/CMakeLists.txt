cmake_minimum_required(VERSION 3.21)
project(AvbdHeadless LANGUAGES C CXX)

# Build the same SDK and headless translation units as the interactive examples.
# No OpenGL, CUDA, PVD connection or private build cache is required.
get_filename_component(sdk "${CMAKE_CURRENT_LIST_DIR}/../../physx" ABSOLUTE)
set(PX_GENERATE_GPU_PROJECTS OFF CACHE BOOL "" FORCE)
set(PX_GENERATE_STATIC_LIBRARIES ON CACHE BOOL "" FORCE)
set(NV_USE_STATIC_WINCRT OFF CACHE BOOL "" FORCE)
add_subdirectory("${sdk}" sdk EXCLUDE_FROM_ALL)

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
avbd_example(JointDrive JointDrive)
avbd_example(ArticulationRC Articulation)
avbd_example(Chainmail Chainmail)
set(sheet "${sdk}/snippets/snippetdeformablesurfaceavbd")
avbd_example(DeformableSurfaceAVBD DeformableSurfaceAVBD
    "${sheet}/SnippetJointSurface.cpp" "${sheet}/SnippetJointSurfaceHeadless.cpp")
target_include_directories(SnippetDeformableSurfaceAVBD PRIVATE "${sdk}/source/geomutils/include")
set(solid "${sdk}/snippets/snippetjointsoftbody")
avbd_example(DeformableVolumeAVBD DeformableVolumeAVBD
    "${solid}/SnippetJointSoftBodyApp.cpp" "${solid}/SnippetJointSoftBodyShowcase.cpp"
    "${solid}/SnippetJointSoftBodyHeadless.cpp" "${solid}/SnippetJointSoftBodyMultiHeadless.cpp")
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
avbd_test(avbd.drive joint_drive_headless --solver avbd)
avbd_test(avbd.chainmail avbd_migrations --snippet chainmail --solver avbd)
avbd_test(avbd.surface avbd_migrations --snippet surface --solver avbd)
# The full matrix retains the open stress cases documented in ROADMAP.md.
avbd_test(avbd.volume avbd_migrations --snippet volume --solver avbd --cases
    ground,rolling-sphere,static-box,dynamic-box,rigid-on-soft-separated,soft-soft,soft-soft-unloaded,embedded-sync,embedded-same-count,buffer-mutation)
# Keep the original 360-step floor impact as an independent, required check.
avbd_test(avbd.volume.secondary_impact avbd_migrations --snippet volume --solver avbd --cases soft-soft-recovery)
foreach(kind Surface Volume)
    add_test(NAME "avbd.reject.${kind}" COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_CURRENT_LIST_DIR}/../check_avbd_rejections.py"
        "$<TARGET_FILE:SnippetDeformable${kind}AVBD>" "${kind}")
    set_tests_properties("avbd.reject.${kind}" PROPERTIES TIMEOUT 120)
endforeach()

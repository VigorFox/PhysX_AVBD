## Redistribution and use in source and binary forms, with or without
## modification, are permitted provided that the following conditions
## are met:
##  * Redistributions of source code must retain the above copyright
##    notice, this list of conditions and the following disclaimer.
##  * Redistributions in binary form must reproduce the above copyright
##    notice, this list of conditions and the following disclaimer in the
##    documentation and/or other materials provided with the distribution.
##  * Neither the name of NVIDIA CORPORATION nor the names of its
##    contributors may be used to endorse or promote products derived
##    from this software without specific prior written permission.
##
## THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
## EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
## IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
## PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
## CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
## EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
## PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
## PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
## OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
## (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
## OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
##
## Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

#
# Build PhysXGpu common
#

SET(PHYSX_SOURCE_DIR ${PHYSX_ROOT_DIR}/source)

# Conditionally set the device source directory based on PUBLIC_RELEASE
IF(PUBLIC_RELEASE)
    SET(DEVICE_INCLUDE_DIR ${PHYSX_SOURCE_DIR}/physx/src/opensource/cudamanager/include)
ELSE()
    SET(DEVICE_INCLUDE_DIR ${PHYSX_SOURCE_DIR}/physx/src/internal/cudamanager/include)
ENDIF()

# Include here after the directories are defined so that the platform specific file can use the variables.
include(${PHYSX_ROOT_DIR}/${PROJECT_CMAKE_FILES_DIR}/${TARGET_BUILD_PLATFORM}/PhysXGpu.cmake)

# gpu
SET(PHYXGPU_HEADERS
	${PHYSX_SOURCE_DIR}/physxgpu/include/PxPhysXGpu.h
	${PHYSX_SOURCE_DIR}/physxgpu/include/PxGpuCooperativeLaunch.h
	${PHYSX_SOURCE_DIR}/physxgpu/src/PxgPhysXGpu.h
)
SOURCE_GROUP("include" FILES ${PHYXGPU_HEADERS})

SET(PHYXGPU_SOURCE
	${PHYSX_SOURCE_DIR}/physxgpu/src/PxgPhysXGpu.cpp
)
SOURCE_GROUP("src" FILES ${PHYXGPU_SOURCE})

SET(_PHYSXGPU_DEP_OBJS "")
IF(NOT (PX_GENERATE_STATIC_LIBRARIES AND PX_GENERATE_GPU_STATIC_LIBRARIES))
	SET(_PHYSXGPU_DEP_OBJS $<TARGET_OBJECTS:PhysXGpuDependencies>)
ENDIF()

ADD_LIBRARY(PhysXGpu ${PHYSXGPU_LIBTYPE}
	${PHYSXGPU_PLATFORM_SOURCES}
	${PHYXGPU_HEADERS}
	${PHYXGPU_SOURCE}
	$<TARGET_OBJECTS:PhysXArticulationGpu>
	$<TARGET_OBJECTS:PhysXBroadphaseGpu>
	$<TARGET_OBJECTS:PhysXCommonGpu>
	$<TARGET_OBJECTS:PhysXCudaContextManager>
	$<TARGET_OBJECTS:PhysXNarrowphaseGpu>
	$<TARGET_OBJECTS:PhysXSimulationControllerGpu>
	$<TARGET_OBJECTS:PhysXSolverGpu>
	${_PHYSXGPU_DEP_OBJS}
)

# Match the output name expected by the runtime loader (PX_PHYSX_GPU_SHARED_LIB_NAME).
# The PhysX runtime does dlopen("libPhysXGpu_64.so") / LoadLibrary("PhysXGpu_64.dll"),
# so the built library must use the _64 suffix to be found at runtime.
#
# In the standalone build (via source/compiler/cmake/CMakeLists.txt), NvidiaBuildOptions.cmake
# sets CMAKE_DEBUG_POSTFIX="_64" etc., so OUTPUT_NAME="PhysXGpu" + postfix="_64" produces the
# correct name. We only override OUTPUT_NAME when postfixes are NOT set (FetchContent path).
IF(NOT CMAKE_DEBUG_POSTFIX)
	IF(CMAKE_SIZEOF_VOID_P EQUAL 8)
		SET(_PX_GPU_BITNESS "64")
	ELSE()
		SET(_PX_GPU_BITNESS "32")
	ENDIF()
	SET_TARGET_PROPERTIES(PhysXGpu PROPERTIES OUTPUT_NAME "PhysXGpu_${_PX_GPU_BITNESS}")
ENDIF()

TARGET_INCLUDE_DIRECTORIES(PhysXGpu
	PRIVATE ${PXG_CUDA_OR_COMPAT_INCLUDES}
	PRIVATE ${PHYSX_ROOT_DIR}/include
	PRIVATE ${PHYSX_SOURCE_DIR}/common/include
	PRIVATE ${PHYSX_SOURCE_DIR}/common/src
	PRIVATE ${PHYSX_SOURCE_DIR}/geomutils/include
	PRIVATE ${PHYSX_SOURCE_DIR}/geomutils/src
	PRIVATE ${PHYSX_SOURCE_DIR}/geomutils/src/contact
	PRIVATE ${PHYSX_SOURCE_DIR}/geomutils/src/pcm
	PRIVATE ${PHYSX_SOURCE_DIR}/geomutils/src/mesh
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/api/include
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/api/include/windows
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/common/include/pipeline
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/common/include/utils
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevelaabb/include
	PRIVATE ${PHYSX_SOURCE_DIR}/lowleveldynamics/include
	PRIVATE ${PHYSX_SOURCE_DIR}/lowleveldynamics/shared
	PRIVATE ${PHYSX_SOURCE_DIR}/lowleveldynamics/src
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/software/include
	PRIVATE ${PHYSX_SOURCE_DIR}/gpusolver/include
	PRIVATE ${PHYSX_SOURCE_DIR}/gpubroadphase/include
	PRIVATE ${PHYSX_SOURCE_DIR}/gpunarrowphase/include
	PRIVATE ${PHYSX_SOURCE_DIR}/gpucommon/include
	PRIVATE ${PHYSX_SOURCE_DIR}/gpucommon/src/CUDA
	PRIVATE ${PHYSX_SOURCE_DIR}/gpusimulationcontroller/include
	PRIVATE ${PHYSX_SOURCE_DIR}/gpuarticulation/include
	PRIVATE ${PHYSX_SOURCE_DIR}/cudamanager/include
	PRIVATE ${PHYSX_SOURCE_DIR}/physxgpu/include
)

# Add CUDA manager include directory
IF(PUBLIC_RELEASE)
    TARGET_INCLUDE_DIRECTORIES(PhysXGpu PRIVATE ${PHYSX_SOURCE_DIR}/physx/src/opensource/cudamanager/include)
ELSE()
    TARGET_INCLUDE_DIRECTORIES(PhysXGpu PRIVATE ${PHYSX_SOURCE_DIR}/physx/src/internal/cudamanager/include)
ENDIF()

# For standalone builds (CMAKE_DEBUG_POSTFIX is set), keep the base name as "PhysXGpu"
# and let the postfix system add "_64". For FetchContent builds (no postfix), the
# OUTPUT_NAME was already set to "PhysXGpu_64" above.
IF(CMAKE_DEBUG_POSTFIX)
	SET_TARGET_PROPERTIES(PhysXGpu PROPERTIES OUTPUT_NAME "PhysXGpu")
ENDIF()

IF(PHYSXGPU_LIBTYPE STREQUAL "STATIC")
	SET_TARGET_PROPERTIES(PhysXGpu PROPERTIES
		ARCHIVE_OUTPUT_NAME_DEBUG "PhysXGpu_static"
		ARCHIVE_OUTPUT_NAME_CHECKED "PhysXGpu_static"
		ARCHIVE_OUTPUT_NAME_PROFILE "PhysXGpu_static"
		ARCHIVE_OUTPUT_NAME_RELEASE "PhysXGpu_static"
	)
ENDIF()

IF(PHYSXGPU_COMPILE_PDB_NAME_DEBUG)
	SET_TARGET_PROPERTIES(PhysXGpu PROPERTIES
		COMPILE_PDB_NAME_DEBUG ${PHYSXGPU_COMPILE_PDB_NAME_DEBUG}
		COMPILE_PDB_NAME_CHECKED ${PHYSXGPU_COMPILE_PDB_NAME_CHECKED}
		COMPILE_PDB_NAME_PROFILE ${PHYSXGPU_COMPILE_PDB_NAME_PROFILE}
		COMPILE_PDB_NAME_RELEASE ${PHYSXGPU_COMPILE_PDB_NAME_RELEASE}
	)
ENDIF()

TARGET_COMPILE_DEFINITIONS(PhysXGpu
	PRIVATE ${PHYSXGPU_COMPILE_DEFS}
)

SET_TARGET_PROPERTIES(PhysXGpu PROPERTIES
	LINK_FLAGS ${PHYSXGPU_LINK_FLAGS}
	LINK_FLAGS_DEBUG ${PHYSXGPU_LINK_FLAGS_DEBUG}
	LINK_FLAGS_CHECKED ${PHYSXGPU_LINK_FLAGS_CHECKED}
	LINK_FLAGS_PROFILE ${PHYSXGPU_LINK_FLAGS_PROFILE}
	LINK_FLAGS_RELEASE ${PHYSXGPU_LINK_FLAGS_RELEASE}
)

# Add linked libraries
TARGET_LINK_LIBRARIES(PhysXGpu
	PRIVATE ${PHYSXGPU_PRIVATE_PLATFORM_LINKED_LIBS}
	PUBLIC ${PHYSXGPU_PLATFORM_LINKED_LIBS}
)

SET(pxg_metalpak_script "${PHYSX_ROOT_DIR}/../tools/build_pxg_metalpak.py")
IF(APPLE AND PX_PHYSX_GPU_SLANG AND EXISTS "${pxg_metalpak_script}")
	FIND_PROGRAM(PXG_PYTHON NAMES python3 python)
	IF(PXG_PYTHON)
		SET(pxg_metalpak_dir "${CMAKE_CURRENT_BINARY_DIR}/pxg_slang_metal")
		SET(pxg_metalpak_out "${pxg_metalpak_dir}/pxg_kernels.metalpak")
		SET(pxg_metalpak_cache "${pxg_metalpak_dir}/cache")
		FILE(GLOB pxg_all_slang_sources CONFIGURE_DEPENDS
			"${PHYSX_SOURCE_DIR}/gpucommon/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpubroadphase/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpunarrowphase/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpuarticulation/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpusolver/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpusimulationcontroller/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpudevice/slang/*.slang"
		)
		ADD_CUSTOM_COMMAND(
			OUTPUT "${pxg_metalpak_out}"
			COMMAND ${CMAKE_COMMAND} -E make_directory "${pxg_metalpak_dir}"
			COMMAND "${PXG_PYTHON}" "${pxg_metalpak_script}"
				--out "${pxg_metalpak_out}"
				--cache-dir "${pxg_metalpak_cache}"
			DEPENDS ${pxg_all_slang_sources}
				"${PHYSX_SOURCE_DIR}/gpucommon/include/PxgKernelNames.h"
				"${pxg_metalpak_script}"
			WORKING_DIRECTORY "${PHYSX_ROOT_DIR}/.."
			COMMENT "Building PhysXGpu Slang Metal bundle (pxg_kernels.metalpak)"
			VERBATIM
		)
		ADD_CUSTOM_TARGET(pxg_metalpak DEPENDS "${pxg_metalpak_out}")
		ADD_DEPENDENCIES(PhysXGpu pxg_metalpak)
		ADD_CUSTOM_COMMAND(TARGET PhysXGpu POST_BUILD
			COMMAND ${CMAKE_COMMAND} -E copy_if_different "${pxg_metalpak_out}" "$<TARGET_FILE_DIR:PhysXGpu>/pxg_kernels.metalpak"
			COMMENT "Copying pxg_kernels.metalpak next to PhysXGpu"
		)
	ENDIF()
ENDIF()

SET(pxg_spvpak_script "${PHYSX_ROOT_DIR}/../tools/build_pxg_spvpak.py")
IF(NOT EMSCRIPTEN AND NOT APPLE AND (PX_PHYSX_GPU_SLANG OR PXG_VULKAN_INCLUDE_DIR OR PX_GENERATE_GPU_PROJECTS OR PX_GENERATE_GPU_PROJECTS_ONLY) AND EXISTS "${pxg_spvpak_script}")
	FIND_PROGRAM(PXG_PYTHON NAMES python3 python)
	IF(PXG_PYTHON)
		SET(pxg_spvpak_dir "${CMAKE_CURRENT_BINARY_DIR}/pxg_slang_spv")
		SET(pxg_spvpak_out "${pxg_spvpak_dir}/pxg_kernels.spvpak")
		SET(pxg_spvpak_cache "${pxg_spvpak_dir}/cache")
		SET(pxg_spvpak_rc "${pxg_spvpak_dir}/pxg_kernels_spvpak.rc")
		FILE(GLOB pxg_all_slang_sources CONFIGURE_DEPENDS
			"${PHYSX_SOURCE_DIR}/gpucommon/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpubroadphase/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpunarrowphase/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpuarticulation/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpusolver/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpusimulationcontroller/slang/*.slang"
			"${PHYSX_SOURCE_DIR}/gpudevice/slang/*.slang"
		)
		ADD_CUSTOM_COMMAND(
			OUTPUT "${pxg_spvpak_out}" "${pxg_spvpak_rc}"
			COMMAND ${CMAKE_COMMAND} -E make_directory "${pxg_spvpak_dir}"
			COMMAND "${PXG_PYTHON}" "${pxg_spvpak_script}"
				--out "${pxg_spvpak_out}"
				--rc "${pxg_spvpak_rc}"
				--cache-dir "${pxg_spvpak_cache}"
			DEPENDS ${pxg_all_slang_sources}
				"${PHYSX_SOURCE_DIR}/gpucommon/include/PxgKernelNames.h"
				"${pxg_spvpak_script}"
			WORKING_DIRECTORY "${PHYSX_ROOT_DIR}/.."
			COMMENT "Building PhysXGpu Slang SPIR-V bundle (pxg_kernels.spvpak)"
			VERBATIM
		)
		ADD_CUSTOM_TARGET(pxg_spvpak DEPENDS "${pxg_spvpak_out}" "${pxg_spvpak_rc}")
		ADD_DEPENDENCIES(PhysXGpu pxg_spvpak)
		IF(WIN32 AND NOT PX_GENERATE_GPU_STATIC_LIBRARIES)
			SET_SOURCE_FILES_PROPERTIES("${pxg_spvpak_rc}" PROPERTIES GENERATED TRUE OBJECT_DEPENDS "${pxg_spvpak_out}")
			TARGET_SOURCES(PhysXGpu PRIVATE "${pxg_spvpak_rc}")
		ENDIF()
		ADD_CUSTOM_COMMAND(TARGET PhysXGpu POST_BUILD
			COMMAND ${CMAKE_COMMAND} -E copy_if_different "${pxg_spvpak_out}" "$<TARGET_FILE_DIR:PhysXGpu>/pxg_kernels.spvpak"
			COMMENT "Copying pxg_kernels.spvpak next to PhysXGpu"
		)
	ENDIF()
ENDIF()

IF(PX_GENERATE_SOURCE_DISTRO)
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYXGPU_HEADERS})
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYXGPU_SOURCE})
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYSXGPU_PLATFORM_SOURCES})
ENDIF()

# enable -fPIC so we can link static libs with the editor
SET_TARGET_PROPERTIES(PhysXGpu PROPERTIES
	POSITION_INDEPENDENT_CODE TRUE
)


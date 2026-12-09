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
# Build PhysXBroadphaseGpu common
#

SET(PHYSX_SOURCE_DIR ${PHYSX_ROOT_DIR}/source)
SET(BROAD_PHASE_SOURCE_DIR ${PHYSX_SOURCE_DIR}/gpubroadphase/src)

# Include here after the directories are defined so that the platform specific file can use the variables.
include(${PHYSX_ROOT_DIR}/${PROJECT_CMAKE_FILES_DIR}/${TARGET_BUILD_PLATFORM}/PhysXBroadphaseGpu.cmake)

# setup grouping
# broadphase
SET(PHYXGPU_BROADPHASE_HEADERS
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgBroadPhaseCommonDefines.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgBroadPhaseDesc.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgBroadPhaseKernelIndices.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgBroadPhasePairReport.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgBroadPhase.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgCudaBroadPhaseSap.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgIntegerAABB.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgSapBox1D.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgAggregate.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgAggregateBuffer.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgBoundTransformUpdate.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgAABBManager.h
	${PHYSX_SOURCE_DIR}/gpubroadphase/include/PxgAggregateDesc.h
)
SOURCE_GROUP("broadphase include" FILES ${PHYXGPU_BROADPHASE_HEADERS})

IF(PX_GENERATE_GPU_PROJECTS OR PX_GENERATE_GPU_PROJECTS_ONLY)
	SET(PHYXGPU_BROADPHASE_CUDA_KERNELS
		${BROAD_PHASE_SOURCE_DIR}/CUDA/broadphase.cu
		${BROAD_PHASE_SOURCE_DIR}/CUDA/aggregate.cu
	)
ELSE()
	SET(PHYXGPU_BROADPHASE_CUDA_KERNELS "")
ENDIF()
SOURCE_GROUP("broadphase kernels/CUDA" FILES ${PHYXGPU_BROADPHASE_CUDA_KERNELS})

SET(PHYXGPU_BROADPHASE_SOURCE
	${BROAD_PHASE_SOURCE_DIR}/PxgCudaBroadPhaseSap.cpp
	${BROAD_PHASE_SOURCE_DIR}/PxgBroadPhase.cpp
	${BROAD_PHASE_SOURCE_DIR}/PxgAABBManager.cpp
)
SOURCE_GROUP("broadphase src" FILES ${PHYXGPU_BROADPHASE_SOURCE})

ADD_LIBRARY(PhysXBroadphaseGpu ${PHYSXBROADPHASEGPU_LIBTYPE}
	# broadphase
	${PHYXGPU_BROADPHASE_HEADERS}
	${PHYXGPU_BROADPHASE_CUDA_KERNELS}
	${PHYXGPU_BROADPHASE_SOURCE}
)

TARGET_INCLUDE_DIRECTORIES(PhysXBroadphaseGpu
	PRIVATE ${PXG_CUDA_OR_COMPAT_INCLUDES}
	PRIVATE ${PHYSX_ROOT_DIR}/include
	PRIVATE ${PHYSX_SOURCE_DIR}/common/include
	PRIVATE ${PHYSX_SOURCE_DIR}/common/src
	PRIVATE ${PHYSX_SOURCE_DIR}/physxgpu/include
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
	PRIVATE ${PHYSX_SOURCE_DIR}/cudamanager/include
)

SET_TARGET_PROPERTIES(PhysXBroadphaseGpu PROPERTIES
	OUTPUT_NAME PhysXBroadphaseGpu
)


IF(PHYSXBROADPHASEGPU_LIBTYPE STREQUAL "STATIC")
	SET_TARGET_PROPERTIES(PhysXBroadphaseGpu PROPERTIES
		ARCHIVE_OUTPUT_NAME_DEBUG "PhysXBroadphaseGpu_static"
		ARCHIVE_OUTPUT_NAME_CHECKED "PhysXBroadphaseGpu_static"
		ARCHIVE_OUTPUT_NAME_PROFILE "PhysXBroadphaseGpu_static"
		ARCHIVE_OUTPUT_NAME_RELEASE "PhysXBroadphaseGpu_static"
	)
ENDIF()

IF(PHYSXBROADPHASEGPU_COMPILE_PDB_NAME_DEBUG)
	SET_TARGET_PROPERTIES(PhysXBroadphaseGpu PROPERTIES
		COMPILE_PDB_NAME_DEBUG "${PHYSXBROADPHASEGPU_COMPILE_PDB_NAME_DEBUG}"
		COMPILE_PDB_NAME_CHECKED "${PHYSXBROADPHASEGPU_COMPILE_PDB_NAME_CHECKED}"
		COMPILE_PDB_NAME_PROFILE "${PHYSXBROADPHASEGPU_COMPILE_PDB_NAME_PROFILE}"
		COMPILE_PDB_NAME_RELEASE "${PHYSXBROADPHASEGPU_COMPILE_PDB_NAME_RELEASE}"
	)
ENDIF()

TARGET_COMPILE_DEFINITIONS(PhysXBroadphaseGpu
	# Common to all configurations
	PRIVATE ${PHYSXBROADPHASEGPU_COMPILE_DEFS}
)

# Slang device kernels for gpubroadphase.
SET(pxg_bp_slang_dir "${PHYSX_SOURCE_DIR}/gpubroadphase/slang")
FIND_PROGRAM(PXG_BP_SLANGC NAMES slangc
	HINTS "$ENV{AVBD_SLANGC_DIR}" "${PHYSX_ROOT_DIR}/buildtools/slang/bin")
IF((PX_GENERATE_GPU_PROJECTS OR PX_GENERATE_GPU_PROJECTS_ONLY) AND PXG_BP_SLANGC)
	GET_FILENAME_COMPONENT(pxg_bp_slang_include "${PXG_BP_SLANGC}" DIRECTORY)
	GET_FILENAME_COMPONENT(pxg_bp_slang_include "${pxg_bp_slang_include}" DIRECTORY)
	SET(pxg_bp_slang_include "${pxg_bp_slang_include}/include")
	SET(pxg_bp_slang_out "${CMAKE_CURRENT_BINARY_DIR}/pxg_broadphase_slang")
	SET(pxg_bp_slang_cu "${pxg_bp_slang_out}/pxg_broadphase_common.cu")
	SET(pxg_bp_slang_ptx "${pxg_bp_slang_out}/pxg_broadphase_common.ptx")
	SET(pxg_bp_slang_image "${pxg_bp_slang_out}/PxgBroadphaseSlangPtx.h")
	IF(CUDAToolkit_VERSION VERSION_LESS 13)
		SET(pxg_bp_virtual_arch compute_70)
	ELSE()
		SET(pxg_bp_virtual_arch compute_75)
	ENDIF()
	SET(pxg_bp_slang_entries
		translateAABBsLaunch markRemovedPairsLaunch markRemovedPairsProjectionsLaunch
		markCreatedPairsLaunch initializeSapBox1DLaunch markUpdatedPairsLaunch markUpdatedPairsLaunch2
		computeEndPtsHistogram outputEndPtsHistogram createRegionsKernel
		computeStartRegionsHistogram outputStartRegionsHistogram
		computeRegionsHistogram outputRegionsHistogram
		writeOutStartAndActiveRegionHistogram computeStartAndActiveRegionHistogram
		outputOrderedActiveRegionHistogram
		writeOutOverlapChecksForInsertedBoundsRegionsHistogram
		computeOverlapChecksForRegionsHistogram outputOverlapChecksForRegionHistogram
		performIncrementalSAP generateFoundPairsForNewBoundsRegion clearNewFlagLaunch
		computeIncrementalComparisonHistograms_Stage1 computeIncrementalComparisonHistograms_Stage2
		initializeRadixRanks updateHandles
		accumulateReportsStage_1 accumulateReportsStage_2 copyReports bpSignalComplete
		updateDirtyAggregate clearDirtyAggregates markAggregateBoundsUpdatedBitmap
		updateAggregateBounds sortAndUpdateAggregateProjections doSelfCollision
		doAggPairCollisions aggCopyReports addAggPairsStage1 addAggPairsStage2
		removeAggPairsStage1 removeAggPairsStage2 removeAggPairsStage3
		markAddedAndDeletedAggregatedBounds)
	SET(pxg_bp_slang_entry_args "")
	FOREACH(pxg_bp_entry ${pxg_bp_slang_entries})
		LIST(APPEND pxg_bp_slang_entry_args -entry ${pxg_bp_entry} -stage compute)
	ENDFOREACH()
	ADD_CUSTOM_COMMAND(OUTPUT "${pxg_bp_slang_image}"
		BYPRODUCTS "${pxg_bp_slang_cu}" "${pxg_bp_slang_ptx}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${pxg_bp_slang_out}"
		COMMAND "${PXG_BP_SLANGC}" "${pxg_bp_slang_dir}/pxg_broadphase_common.slang"
			-target cuda ${pxg_bp_slang_entry_args} -o "${pxg_bp_slang_cu}"
		COMMAND ${CMAKE_COMMAND} "-DSLANG_CU=${pxg_bp_slang_cu}"
			-P "${PHYSX_ROOT_DIR}/source/compiler/cmake/AvbdSlangPrelude.cmake"
		COMMAND "${CMAKE_CUDA_COMPILER}" --ptx --std=c++17 --use_fast_math --gpu-architecture=${pxg_bp_virtual_arch}
			-DNDEBUG "-I${PHYSX_ROOT_DIR}/include" "-I${pxg_bp_slang_include}"
			"${pxg_bp_slang_cu}" -o "${pxg_bp_slang_ptx}"
		COMMAND ${CMAKE_COMMAND} "-DINPUT=${pxg_bp_slang_ptx}" "-DOUTPUT=${pxg_bp_slang_image}"
			"-DNAME=pxgBroadphaseSlangPtx"
			-P "${PHYSX_ROOT_DIR}/source/compiler/cmake/AvbdEmbedPtx.cmake"
		DEPENDS "${pxg_bp_slang_dir}/pxg_broadphase_common.slang"
			"${pxg_bp_slang_dir}/pxg_broadphase_runtime.slang"
			"${pxg_bp_slang_dir}/pxg_broadphase.slang"
			"${pxg_bp_slang_dir}/pxg_aggregate.slang"
			"${PHYSX_SOURCE_DIR}/gpudevice/slang/pxg_runtime.slang"
			"${PHYSX_SOURCE_DIR}/gpudevice/slang/pxg_shared_math.slang"
			"${PHYSX_ROOT_DIR}/source/compiler/cmake/AvbdSlangPrelude.cmake"
			"${PHYSX_ROOT_DIR}/source/compiler/cmake/AvbdEmbedPtx.cmake"
		VERBATIM)
	TARGET_SOURCES(PhysXBroadphaseGpu PRIVATE
		"${pxg_bp_slang_image}"
		"${BROAD_PHASE_SOURCE_DIR}/PxgBroadphaseSlangPtx.cpp")
	TARGET_INCLUDE_DIRECTORIES(PhysXBroadphaseGpu PRIVATE "${pxg_bp_slang_out}")

	ADD_EXECUTABLE(pxg_broadphase_slang_abi "${pxg_bp_slang_dir}/abi_probe.cpp")
	TARGET_INCLUDE_DIRECTORIES(pxg_broadphase_slang_abi PRIVATE
		"${PHYSX_ROOT_DIR}/include"
		"${PHYSX_SOURCE_DIR}/gpubroadphase/include"
		"${PHYSX_SOURCE_DIR}/lowlevelaabb/include"
		"${PHYSX_SOURCE_DIR}/common/include")
	SET_TARGET_PROPERTIES(pxg_broadphase_slang_abi PROPERTIES FOLDER "PhysX/Source/GPUBroadPhase")
	FIND_PROGRAM(PXG_BP_PYTHON NAMES python3 python)
	IF(PXG_BP_PYTHON)
		ADD_CUSTOM_TARGET(pxg_broadphase_slang_abi_check
			COMMAND "${PXG_BP_PYTHON}" "${PHYSX_ROOT_DIR}/../tools/pxg_broadphase_slang_abi_check.py"
				--slangc "${PXG_BP_SLANGC}" --probe "$<TARGET_FILE:pxg_broadphase_slang_abi>"
			DEPENDS pxg_broadphase_slang_abi
			WORKING_DIRECTORY "${PHYSX_ROOT_DIR}/.."
			COMMENT "Checking Slang gpubroadphase ABI against the PhysX host structs"
			VERBATIM)
	ENDIF()
ENDIF()

# Since we are setting the C++ standard explicitly for Linux
# we need to do this for CUDA as well.
IF(PX_GENERATE_GPU_PROJECTS OR PX_GENERATE_GPU_PROJECTS_ONLY)
	IF(TARGET_BUILD_PLATFORM STREQUAL "linux")
		TARGET_COMPILE_FEATURES(PhysXBroadphaseGpu PRIVATE cuda_std_11)
	ENDIF()

	TARGET_COMPILE_OPTIONS(PhysXBroadphaseGpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${ARCH_CODE_LIST}>)
ENDIF()

IF(PX_GENERATE_SOURCE_DISTRO)
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYXGPU_BROADPHASE_HEADERS})
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYXGPU_BROADPHASE_SOURCE})
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYXGPU_BROADPHASE_CUDA_KERNELS})
ENDIF()

# enable -fPIC so we can link static libs with the editor
SET_TARGET_PROPERTIES(PhysXBroadphaseGpu PROPERTIES
	POSITION_INDEPENDENT_CODE TRUE
)


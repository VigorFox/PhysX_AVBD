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
SET(GPU_COMMON_SOURCE_DIR ${PHYSX_SOURCE_DIR}/gpucommon/src)

# Include here after the directories are defined so that the platform specific file can use the variables.
include(${PHYSX_ROOT_DIR}/${PROJECT_CMAKE_FILES_DIR}/${TARGET_BUILD_PLATFORM}/PhysXCommonGpu.cmake)


# setup grouping
# common
SET(PHYXGPU_COMMON_HEADERS
	${PHYSX_SOURCE_DIR}/gpucommon/include/AlignedMat33.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/AlignedQuat.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/AlignedTransform.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/cutil_math.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/mathsExtensions.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgAllocatorDesc.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCommon.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCommonDefines.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgContactsDebug.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCopyManager.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCopyDesc.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCudaBuffer.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCudaHelpers.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCudaMemoryAllocator.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCudaPagedFirstFitHoleAllocator.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCudaPagedLinearAllocator.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgCudaUtils.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgHeapMemAllocator.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgKernelIndices.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgIntrinsics.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgKernelWrangler.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgKernelNames.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgMemoryManager.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgRadixSortDesc.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxgRadixSortKernelIndices.h
	${PHYSX_SOURCE_DIR}/gpucommon/include/PxSpatialMatrix.h
    ${PHYSX_SOURCE_DIR}/gpucommon/include/PxgDevicePointer.h
)
SOURCE_GROUP("common include" FILES ${PHYXGPU_COMMON_HEADERS})

IF(PX_GENERATE_GPU_PROJECTS OR PX_GENERATE_GPU_PROJECTS_ONLY)
	SET(PHYXGPU_COMMON_CUDA_KERNELS
		${GPU_COMMON_SOURCE_DIR}/CUDA/MemCopyBalanced.cu
		${GPU_COMMON_SOURCE_DIR}/CUDA/radixSortImpl.cu
		${GPU_COMMON_SOURCE_DIR}/CUDA/utility.cu
	)
ELSE()
	SET(PHYXGPU_COMMON_CUDA_KERNELS "")
ENDIF()
SOURCE_GROUP("common kernels/CUDA" FILES ${PHYXGPU_COMMON_CUDA_KERNELS})

SET(PHYXGPU_COMMON_CUDA_INCLUDE
	${GPU_COMMON_SOURCE_DIR}/CUDA/shuffle.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/atomic.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/reduction.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/contactReduction.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/updateCacheAndBound.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/copy.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/utils.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/vector.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/SparseRemove.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/RadixSort.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/MemoryAllocator.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/gridCal.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/sbMidphaseScratch.cuh
	${GPU_COMMON_SOURCE_DIR}/CUDA/femMidphaseScratch.cuh
)
SOURCE_GROUP("common kernels cuda include" FILES ${PHYXGPU_COMMON_CUDA_INCLUDE})

SET(PHYXGPU_COMMON_SOURCE
	${PHYSX_GPU_PLATFORM_SOURCE}
	${GPU_COMMON_SOURCE_DIR}/PxgCopyManager.cpp
	${GPU_COMMON_SOURCE_DIR}/PxgCudaBuffer.cpp
	${GPU_COMMON_SOURCE_DIR}/PxgCudaMemoryAllocator.cpp
	${GPU_COMMON_SOURCE_DIR}/PxgHeapMemoryAllocator.cpp
	${GPU_COMMON_SOURCE_DIR}/PxgKernelWrangler.cpp
	${GPU_COMMON_SOURCE_DIR}/PxgMemoryManager.cpp
	${GPU_COMMON_SOURCE_DIR}/PxgCommon.cpp
)
SOURCE_GROUP("common src" FILES ${PHYXGPU_COMMON_SOURCE})

# Slang device kernels (S2). The same source compiles to CUDA PTX for
# same-card A/B and to SPIR-V for the portable targets.
SET(pxg_slang_dir "${PHYSX_SOURCE_DIR}/gpucommon/slang")
FIND_PROGRAM(PXG_SLANGC NAMES slangc
	HINTS "$ENV{AVBD_SLANGC_DIR}" "${PHYSX_ROOT_DIR}/buildtools/slang/bin")
IF((PX_GENERATE_GPU_PROJECTS OR PX_GENERATE_GPU_PROJECTS_ONLY) AND PXG_SLANGC)
	GET_FILENAME_COMPONENT(pxg_slang_include "${PXG_SLANGC}" DIRECTORY)
	GET_FILENAME_COMPONENT(pxg_slang_include "${pxg_slang_include}" DIRECTORY)
	SET(pxg_slang_include "${pxg_slang_include}/include")
	SET(pxg_slang_out "${CMAKE_CURRENT_BINARY_DIR}/pxg_slang")
	SET(pxg_slang_cu "${pxg_slang_out}/pxg_common.cu")
	SET(pxg_slang_ptx "${pxg_slang_out}/pxg_common.ptx")
	SET(pxg_slang_image "${pxg_slang_out}/PxgSlangPtx.h")
	IF(CUDAToolkit_VERSION VERSION_LESS 13)
		SET(pxg_virtual_arch compute_70)
	ELSE()
		SET(pxg_virtual_arch compute_75)
	ENDIF()
	SET(pxg_slang_entries
		MemCopyBalanced clampMaxValue clampMaxValues
		radixSortMultiBlockLaunch radixSortMultiCalculateRanksLaunch
		radixSortMultiBlockLaunchWithoutCount radixSortMultiCalculateRanksLaunchWithoutCount
		radixSortMultiBlockLaunchWithCount radixSortMultiCalculateRanksLaunchWithCount
		radixSortCopyHigh32Bits radixSortDoubleCopyHigh32Bits radixSortCopy radixSortDoubleCopy
		radixSortCopyBits2 radixSortCopy2
		interleaveBuffers normalVectorsAreaWeighted zeroNormals normalizeNormals
		interpolateSkinnedClothVertices interpolateSkinnedSoftBodyVertices)
	SET(pxg_slang_entry_args "")
	FOREACH(pxg_entry ${pxg_slang_entries})
		LIST(APPEND pxg_slang_entry_args -entry ${pxg_entry} -stage compute)
	ENDFOREACH()
	ADD_CUSTOM_COMMAND(OUTPUT "${pxg_slang_image}"
		BYPRODUCTS "${pxg_slang_cu}" "${pxg_slang_ptx}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${pxg_slang_out}"
		COMMAND "${PXG_SLANGC}" "${pxg_slang_dir}/pxg_common.slang"
			-target cuda ${pxg_slang_entry_args} -o "${pxg_slang_cu}"
		COMMAND ${CMAKE_COMMAND} "-DSLANG_CU=${pxg_slang_cu}"
			-P "${PHYSX_ROOT_DIR}/source/compiler/cmake/AvbdSlangPrelude.cmake"
		COMMAND "${CMAKE_CUDA_COMPILER}" --ptx --std=c++17 --use_fast_math --gpu-architecture=${pxg_virtual_arch}
			-DNDEBUG "-I${PHYSX_ROOT_DIR}/include" "-I${pxg_slang_include}"
			"${pxg_slang_cu}" -o "${pxg_slang_ptx}"
		COMMAND ${CMAKE_COMMAND} "-DINPUT=${pxg_slang_ptx}" "-DOUTPUT=${pxg_slang_image}"
			"-DNAME=pxgSlangPtx"
			-P "${PHYSX_ROOT_DIR}/source/compiler/cmake/AvbdEmbedPtx.cmake"
		DEPENDS "${pxg_slang_dir}/pxg_common.slang" "${pxg_slang_dir}/pxg_runtime.slang"
			"${PHYSX_SOURCE_DIR}/gpudevice/slang/pxg_runtime.slang"
			"${pxg_slang_dir}/pxg_copy.slang" "${pxg_slang_dir}/pxg_sort.slang"
			"${pxg_slang_dir}/pxg_sort_copy.slang" "${pxg_slang_dir}/pxg_utility.slang"
			"${PHYSX_ROOT_DIR}/source/compiler/cmake/AvbdSlangPrelude.cmake"
			"${PHYSX_ROOT_DIR}/source/compiler/cmake/AvbdEmbedPtx.cmake"
		VERBATIM)
ENDIF()

ADD_LIBRARY(PhysXCommonGpu ${PHYSXCOMMONGPU_LIBTYPE}
	# GPU common
	${PHYXGPU_COMMON_HEADERS}
	${PHYXGPU_COMMON_CUDA_KERNELS}
	${PHYXGPU_COMMON_CUDA_INCLUDE}
	${PHYXGPU_COMMON_SOURCE}
)

TARGET_INCLUDE_DIRECTORIES(PhysXCommonGpu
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
	PRIVATE ${PHYSX_SOURCE_DIR}/gpunarrowphase/src/CUDA
	PRIVATE ${PHYSX_SOURCE_DIR}/gpucommon/include
	PRIVATE ${PHYSX_SOURCE_DIR}/gpucommon/src/CUDA
	PRIVATE ${PHYSX_SOURCE_DIR}/gpusimulationcontroller/include
	PRIVATE ${PHYSX_SOURCE_DIR}/cudamanager/include
)

SET_TARGET_PROPERTIES(PhysXCommonGpu PROPERTIES
	OUTPUT_NAME PhysXCommonGpu
)


IF(PHYSXCOMMONGPU_LIBTYPE STREQUAL "STATIC")
	SET_TARGET_PROPERTIES(PhysXCommonGpu PROPERTIES
		ARCHIVE_OUTPUT_NAME_DEBUG "PhysXCommonGpu_static"
		ARCHIVE_OUTPUT_NAME_CHECKED "PhysXCommonGpu_static"
		ARCHIVE_OUTPUT_NAME_PROFILE "PhysXCommonGpu_static"
		ARCHIVE_OUTPUT_NAME_RELEASE "PhysXCommonGpu_static"
	)
ENDIF()

IF(PHYSXCOMMONGPU_COMPILE_PDB_NAME_DEBUG)
	SET_TARGET_PROPERTIES(PhysXCommonGpu PROPERTIES
		COMPILE_PDB_NAME_DEBUG "${PHYSXCOMMONGPU_COMPILE_PDB_NAME_DEBUG}"
		COMPILE_PDB_NAME_CHECKED "${PHYSXCOMMONGPU_COMPILE_PDB_NAME_CHECKED}"
		COMPILE_PDB_NAME_PROFILE "${PHYSXCOMMONGPU_COMPILE_PDB_NAME_PROFILE}"
		COMPILE_PDB_NAME_RELEASE "${PHYSXCOMMONGPU_COMPILE_PDB_NAME_RELEASE}"
	)
ENDIF()

TARGET_COMPILE_DEFINITIONS(PhysXCommonGpu
	PRIVATE ${PHYSXCOMMONGPU_COMPILE_DEFS}
)

IF((PX_GENERATE_GPU_PROJECTS OR PX_GENERATE_GPU_PROJECTS_ONLY) AND PXG_SLANGC)
	TARGET_SOURCES(PhysXCommonGpu PRIVATE "${pxg_slang_image}")
	TARGET_INCLUDE_DIRECTORIES(PhysXCommonGpu PRIVATE "${pxg_slang_out}")
	SET_PROPERTY(SOURCE ${PHYSX_SOURCE_DIR}/gpucommon/src/PxgKernelWrangler.cpp
		APPEND PROPERTY COMPILE_DEFINITIONS PX_GPU_SLANG_COMMON PX_GPU_SLANG_BROADPHASE)

	# Layout gate: Slang reflection must match sizeof/offsetof of the host structs.
	ADD_EXECUTABLE(pxg_slang_abi "${pxg_slang_dir}/abi_probe.cpp")
	TARGET_INCLUDE_DIRECTORIES(pxg_slang_abi PRIVATE
		"${PHYSX_ROOT_DIR}/include" "${PHYSX_SOURCE_DIR}/gpucommon/include")
	SET_TARGET_PROPERTIES(pxg_slang_abi PROPERTIES FOLDER "PhysX/Source/GPUCommon")
	FIND_PROGRAM(PXG_PYTHON NAMES python3 python)
	IF(PXG_PYTHON)
		ADD_CUSTOM_TARGET(pxg_slang_abi_check
			COMMAND "${PXG_PYTHON}" "${PHYSX_ROOT_DIR}/../tools/pxg_slang_abi_check.py"
				--slangc "${PXG_SLANGC}" --probe "$<TARGET_FILE:pxg_slang_abi>"
			DEPENDS pxg_slang_abi
			WORKING_DIRECTORY "${PHYSX_ROOT_DIR}/.."
			COMMENT "Checking Slang gpucommon ABI against the PhysX host structs"
			VERBATIM)
	ENDIF()
ENDIF()

# Since we are setting the C++ standard explicitly for Linux
# we need to do this for CUDA as well.
IF(PX_GENERATE_GPU_PROJECTS OR PX_GENERATE_GPU_PROJECTS_ONLY)
	IF(TARGET_BUILD_PLATFORM STREQUAL "linux")
		TARGET_COMPILE_FEATURES(PhysXCommonGpu PRIVATE cuda_std_11)
	ENDIF()

	TARGET_COMPILE_OPTIONS(PhysXCommonGpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${ARCH_CODE_LIST}>)
ENDIF()

IF(PX_GENERATE_SOURCE_DISTRO)
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYXGPU_COMMON_HEADERS})
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYXGPU_COMMON_SOURCE})
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYXGPU_COMMON_CUDA_INCLUDE})
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${PHYXGPU_COMMON_CUDA_KERNELS})
ENDIF()

# enable -fPIC so we can link static libs with the editor
SET_TARGET_PROPERTIES(PhysXCommonGpu PROPERTIES
	POSITION_INDEPENDENT_CODE TRUE
)


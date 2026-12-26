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
# Build LowLevelDynamics common
#

SET(PHYSX_SOURCE_DIR ${PHYSX_ROOT_DIR}/source)
SET(LL_SOURCE_DIR ${PHYSX_SOURCE_DIR}/lowleveldynamics/src)

# Include here after the directories are defined so that the platform specific file can use the variables.
include(${PHYSX_ROOT_DIR}/${PROJECT_CMAKE_FILES_DIR}/${TARGET_BUILD_PLATFORM}/LowLevelDynamics.cmake)


SET(LLDYNAMICS_BASE_DIR ${PHYSX_ROOT_DIR}/source/lowleveldynamics)

# Only this translation unit may issue 256-bit instructions. The kernel table
# and the rest of the SDK must remain executable on baseline x86-64 systems.
IF((MSVC AND (CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64" OR CMAKE_GENERATOR_PLATFORM STREQUAL "x64")) OR
   (NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm"))
    SET(AVBD_CONTACT_AVX_SOURCE ${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdContactAvx256.cpp)
    SET_PROPERTY(SOURCE ${LLDYNAMICS_BASE_DIR}/src/avbd/DyKernelTable.cpp APPEND PROPERTY COMPILE_DEFINITIONS PX_AVBD_AVX256)
    # Both kernels use AVX floating-point arithmetic. Keep unrelated FMA/BMI instructions optional.
    IF(MSVC)
        SET_PROPERTY(SOURCE ${AVBD_CONTACT_AVX_SOURCE} APPEND PROPERTY COMPILE_OPTIONS /arch:AVX)
    ELSE()
        SET_PROPERTY(SOURCE ${AVBD_CONTACT_AVX_SOURCE} APPEND PROPERTY COMPILE_OPTIONS -mavx -mno-fma)
    ENDIF()
ENDIF()

SET(LLDYNAMICS_INCLUDES
	${LLDYNAMICS_BASE_DIR}/include/DyArticulationCore.h
	${LLDYNAMICS_BASE_DIR}/include/DyVArticulation.h
	${LLDYNAMICS_BASE_DIR}/include/DyArticulationTendon.h
	${LLDYNAMICS_BASE_DIR}/include/DyArticulationMimicJointCore.h
	${LLDYNAMICS_BASE_DIR}/include/DyDeformableBodyCore.h
	${LLDYNAMICS_BASE_DIR}/include/DyDeformableSurface.h
	${LLDYNAMICS_BASE_DIR}/include/DyDeformableSurfaceCore.h
	${LLDYNAMICS_BASE_DIR}/include/DyDeformableVolume.h
	${LLDYNAMICS_BASE_DIR}/include/DyDeformableVolumeCore.h
	${LLDYNAMICS_BASE_DIR}/include/DyFeatherstoneArticulation.h
	${LLDYNAMICS_BASE_DIR}/include/DyFeatherstoneArticulationJointData.h
	${LLDYNAMICS_BASE_DIR}/include/DyFeatherstoneArticulationUtils.h
	${LLDYNAMICS_BASE_DIR}/include/DyConstraint.h
	${LLDYNAMICS_BASE_DIR}/include/DyConstraintWriteBack.h
	${LLDYNAMICS_BASE_DIR}/include/DyContext.h
	${LLDYNAMICS_BASE_DIR}/include/DySleepingConfigulation.h
	${LLDYNAMICS_BASE_DIR}/include/DyThresholdTable.h
	${LLDYNAMICS_BASE_DIR}/include/DyArticulationJointCore.h
	${LLDYNAMICS_BASE_DIR}/include/DyParticleSystemCore.h
	${LLDYNAMICS_BASE_DIR}/include/DyParticleSystem.h
	${LLDYNAMICS_BASE_DIR}/include/DyIslandManager.h
)
SOURCE_GROUP("include" FILES ${LLDYNAMICS_INCLUDES})

SET(LLDYNAMICS_SHARED
	${LLDYNAMICS_BASE_DIR}/shared/DyCpuGpuArticulation.h
	${LLDYNAMICS_BASE_DIR}/shared/DyCpuGpu1dConstraint.h
    ${LLDYNAMICS_BASE_DIR}/shared/DyCpuGpuBiasCoefficient.h
)
SOURCE_GROUP("shared" FILES ${LLDYNAMICS_SHARED})

SET(LLDYNAMICS_SOURCE		
	${LLDYNAMICS_BASE_DIR}/src/DyAllocator.h
	${LLDYNAMICS_BASE_DIR}/src/DyAllocator.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyArticulationContactPrep.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyArticulationMimicJoint.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyFeatherstoneArticulation.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyFeatherstoneForwardDynamic.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyFeatherstoneInverseDynamic.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyConstraintPartition.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyConstraintSetup.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyConstraintSetupBlock.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyContactPrep.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyContactPrep4.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyDynamicsBase.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyDynamics.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyFrictionCorrelation.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyRigidBodyToSolverBody.cpp
	${LLDYNAMICS_BASE_DIR}/src/DySolverConstraints.cpp
	${LLDYNAMICS_BASE_DIR}/src/DySolverConstraintsBlock.cpp
	${LLDYNAMICS_BASE_DIR}/src/DySolverControl.cpp
	${LLDYNAMICS_BASE_DIR}/src/DySolverConstraint1DStep.h
	${LLDYNAMICS_BASE_DIR}/src/DyThreadContext.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyThresholdTable.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyTGSDynamics.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyTGSContactPrep.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyTGSContactPrepBlock.cpp
	${LLDYNAMICS_BASE_DIR}/src/DyArticulationContactPrep.h
	${LLDYNAMICS_BASE_DIR}/src/DyBodyCoreIntegrator.h
	${LLDYNAMICS_BASE_DIR}/src/DyConstraintPartition.h
	${LLDYNAMICS_BASE_DIR}/src/DyConstraintPrep.h
	${LLDYNAMICS_BASE_DIR}/src/DyContactPrep.h
	${LLDYNAMICS_BASE_DIR}/src/DyContactPrepShared.h
	${LLDYNAMICS_BASE_DIR}/src/DyContactReduction.h
	${LLDYNAMICS_BASE_DIR}/src/DyCorrelationBuffer.h
	${LLDYNAMICS_BASE_DIR}/src/DyDynamicsBase.h
	${LLDYNAMICS_BASE_DIR}/src/DyDynamics.h
	${LLDYNAMICS_BASE_DIR}/src/DyFrictionPatch.h
	${LLDYNAMICS_BASE_DIR}/src/DyFrictionPatchStreamPair.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverBody.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverConstraint1D.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverConstraint1D4.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverConstraintDesc.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverConstraintExtShared.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverConstraintsShared.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverConstraintTypes.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverContact.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverContact4.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverContext.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverControl.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverCore.h
	${LLDYNAMICS_BASE_DIR}/src/DySolverCore.cpp
	${LLDYNAMICS_BASE_DIR}/src/DySolverExt.h
	${LLDYNAMICS_BASE_DIR}/src/DyThreadContext.h
	${LLDYNAMICS_BASE_DIR}/src/DyTGSDynamics.h
    ${LLDYNAMICS_BASE_DIR}/src/DyTGSContactPrep.h
    ${LLDYNAMICS_BASE_DIR}/src/DyTGS.h
    ${LLDYNAMICS_BASE_DIR}/src/DyPGS.h
	${LLDYNAMICS_BASE_DIR}/src/DySleep.h
	${LLDYNAMICS_BASE_DIR}/src/DySleep.cpp
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdDynamics.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceAxisBounds.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceBasis.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceBasisCook.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceCook.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceCpu.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceDispatch.inl
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceEndPlane.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceOgc.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceOps.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfacePairBatch.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfacePairDomain.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfacePlaneRanges.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfacePrimal.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceRowSeed.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceRows.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceSupport.cuh
	${LLDYNAMICS_BASE_DIR}/src/avbd/surface/SurfaceTable.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRowTiles.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRowTree.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdTetSeparation.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/UnifiedPrimalFlow.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/UnifiedPrimalState.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/UnifiedScopePlan.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/WideWorkView.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRigidLoop.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdPointResponse.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdPointResponse.inl
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRigidLoopSchedule.inl
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRigidLoopSolve.inl
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdColoring.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRowProgram.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdTetrahedron.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdBlockGroup.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdMaterialAssembly.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCommonProgram.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdSparseSymmetric.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCommonResidual.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCommonResponse.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdDynamics.cpp
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdEmbeddedBlock.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdEmbeddedBlock.cpp
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRigidPrediction.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRigidContactStep.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdVelocityContact.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdPredictionBatch.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaPrediction.cpp
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaContactTopology.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdInternal.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdContactPrep.cpp
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdJointPrep.cpp
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdSolve.cpp
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdOgc.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdVbd.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdKernelsScalar.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyKernelTable.h
	${LLDYNAMICS_BASE_DIR}/src/avbd/DyKernelTable.cpp
    ${AVBD_CONTACT_AVX_SOURCE}
)
IF(NOT EMSCRIPTEN AND NOT (PX_GENERATE_STATIC_LIBRARIES AND PX_GENERATE_GPU_STATIC_LIBRARIES))
	LIST(APPEND LLDYNAMICS_SOURCE
		${PHYSX_SOURCE_DIR}/gpudevice/include/PxVulkanCompute.h
		${PHYSX_SOURCE_DIR}/gpudevice/src/PxVulkanCompute.cpp
		${PHYSX_SOURCE_DIR}/gpudevice/include/PxWebGpuCompute.h
		${PHYSX_SOURCE_DIR}/gpudevice/src/PxWebGpuCompute.cpp
	)
ENDIF()
SOURCE_GROUP("src" FILES ${LLDYNAMICS_SOURCE})

# AVBD articulation correctness can require many nonlinear GS sweeps.  MSVC's
# fully unoptimized Debug code makes the small 6x6 kernel and live joint-row
# evaluation dominate snippet iteration time.  Optimize only these backend hot
# translation units; _DEBUG, PhysX checks and PDB generation remain enabled,
# while Host/NP/snippets and the rest of LowLevelDynamics stay ordinary Debug.
IF(MSVC)
	SET_PROPERTY(SOURCE
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdDynamics.cpp
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdEmbeddedBlock.cpp
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdJointPrep.cpp
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdSolve.cpp
		APPEND PROPERTY COMPILE_OPTIONS
		"$<$<CONFIG:debug>:/O2>"
	)
	SET_PROPERTY(SOURCE
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdDynamics.cpp
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdEmbeddedBlock.cpp
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdJointPrep.cpp
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdSolve.cpp
		APPEND PROPERTY VS_SETTINGS "BasicRuntimeChecks=Default"
	)
ENDIF()

ADD_LIBRARY(LowLevelDynamics ${LOWLEVELDYNAMICS_LIBTYPE}
	${LLDYNAMICS_INCLUDES}
	${LLDYNAMICS_SHARED}
	${LLDYNAMICS_SOURCE}
)

OPTION(PX_AVBD_SLANG_DEVICE "Enable portable Slang AVBD Vulkan/WebGPU compute backends without requiring CUDA" ON)

SET(avbd_kernel_dir "${LLDYNAMICS_BASE_DIR}/src/avbd")
SET(avbd_slang_dir "${avbd_kernel_dir}/slang")
SET(avbd_slang_out "${CMAKE_CURRENT_BINARY_DIR}/avbd_slang")
FIND_PROGRAM(AVBD_SLANGC NAMES slangc
	HINTS "$ENV{AVBD_SLANGC_DIR}" "${PHYSX_ROOT_DIR}/buildtools/slang/bin")

IF(PX_GENERATE_GPU_PROJECTS)
	SET(avbd_ptx_dir "${CMAKE_CURRENT_BINARY_DIR}/avbd_cuda")
	SET(avbd_ptx "${avbd_ptx_dir}/prediction.ptx")
	SET(avbd_image "${avbd_ptx_dir}/DyAvbdPredictionPtx.h")
	IF(CUDAToolkit_VERSION VERSION_LESS 13)
		SET(avbd_virtual_arch compute_70)
	ELSE()
		SET(avbd_virtual_arch compute_75)
	ENDIF()
	ADD_CUSTOM_COMMAND(OUTPUT "${avbd_image}"
		BYPRODUCTS "${avbd_ptx}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${avbd_ptx_dir}"
		COMMAND "${CMAKE_CUDA_COMPILER}" --ptx --std=c++17 --gpu-architecture=${avbd_virtual_arch}
			-MD -MT "${avbd_image}" -MF "${avbd_ptx_dir}/prediction.d"
			-ccbin "${CMAKE_CXX_COMPILER}" -DNDEBUG "-I${PHYSX_ROOT_DIR}/include"
			"${avbd_kernel_dir}/DyAvbdRigidPrediction.cu" -o "${avbd_ptx}"
		COMMAND ${CMAKE_COMMAND} "-DINPUT=${avbd_ptx}" "-DOUTPUT=${avbd_image}"
			-P "${CMAKE_CURRENT_LIST_DIR}/AvbdEmbedPtx.cmake"
		DEPENDS "${avbd_kernel_dir}/DyAvbdRigidPrediction.cu" "${avbd_kernel_dir}/DyAvbdRigidPrediction.h"
			"${CMAKE_CURRENT_LIST_DIR}/AvbdEmbedPtx.cmake"
		DEPFILE "${avbd_ptx_dir}/prediction.d"
		VERBATIM)
	TARGET_SOURCES(LowLevelDynamics PRIVATE "${avbd_image}")
	TARGET_INCLUDE_DIRECTORIES(LowLevelDynamics PRIVATE "${avbd_ptx_dir}")
	SET_PROPERTY(SOURCE ${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaPrediction.cpp
		APPEND PROPERTY COMPILE_DEFINITIONS PX_AVBD_CUDA_PREDICTION)
	SET_PROPERTY(SOURCE ${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaPrediction.cpp
		APPEND PROPERTY COMPILE_DEFINITIONS PX_USE_PORTABLE_CUDA_DRIVER)
	SET_PROPERTY(SOURCE ${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaPrediction.cpp
		APPEND PROPERTY INCLUDE_DIRECTORIES "${CUDAToolkit_INCLUDE_DIRS}")
	IF(MSVC)
		SET_PROPERTY(SOURCE ${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaPrediction.cpp
			APPEND PROPERTY COMPILE_OPTIONS /utf-8)
	ENDIF()

	# Slang AVBD CUDA PTX kernels (S1). The same Slang source compiles to CUDA
	# PTX for same-card A/B and to SPIR-V / WGSL below without needing CUDA.
	IF(AVBD_SLANGC)
		GET_FILENAME_COMPONENT(avbd_slang_include "${AVBD_SLANGC}" DIRECTORY)
		GET_FILENAME_COMPONENT(avbd_slang_include "${avbd_slang_include}" DIRECTORY)
		SET(avbd_slang_include "${avbd_slang_include}/include")
		SET(avbd_slang_cu "${avbd_slang_out}/avbd_kernels.cu")
		SET(avbd_slang_ptx "${avbd_slang_out}/avbd_kernels.ptx")
		SET(avbd_slang_image "${avbd_slang_out}/DyAvbdSlangPtx.h")
		SET(avbd_slang_entries
			avbdPredictRigidBatch avbdContactPredict avbdContactCondition avbdContactPrimal
			avbdContactDual avbdVelocityStart avbdVelocityPrepare avbdVelocityIslands
			avbdVelocityTiles avbdVelocityColor avbdVelocityCheck avbdVelocityGrid
			avbdVelocityFinish)
		SET(avbd_slang_entry_args "")
		FOREACH(avbd_entry ${avbd_slang_entries})
			LIST(APPEND avbd_slang_entry_args -entry ${avbd_entry} -stage compute)
		ENDFOREACH()
		ADD_CUSTOM_COMMAND(OUTPUT "${avbd_slang_image}"
			BYPRODUCTS "${avbd_slang_cu}" "${avbd_slang_ptx}"
			COMMAND ${CMAKE_COMMAND} -E make_directory "${avbd_slang_out}"
			COMMAND "${AVBD_SLANGC}" "${avbd_slang_dir}/avbd_kernels.slang"
				-target cuda ${avbd_slang_entry_args} -o "${avbd_slang_cu}"
			COMMAND ${CMAKE_COMMAND} "-DSLANG_CU=${avbd_slang_cu}"
				-P "${CMAKE_CURRENT_LIST_DIR}/AvbdSlangPrelude.cmake"
			COMMAND "${CMAKE_CUDA_COMPILER}" --ptx --std=c++17 --gpu-architecture=${avbd_virtual_arch}
				-DNDEBUG "-I${PHYSX_ROOT_DIR}/include" "-I${avbd_slang_include}"
				"${avbd_slang_cu}" -o "${avbd_slang_ptx}"
			COMMAND ${CMAKE_COMMAND} "-DINPUT=${avbd_slang_ptx}" "-DOUTPUT=${avbd_slang_image}"
				"-DNAME=avbdSlangPtx"
				-P "${CMAKE_CURRENT_LIST_DIR}/AvbdEmbedPtx.cmake"
			DEPENDS "${avbd_slang_dir}/avbd_kernels.slang" "${avbd_slang_dir}/abi.slang"
				"${avbd_slang_dir}/avbd_math.slang" "${avbd_slang_dir}/avbd_prediction.slang"
				"${avbd_slang_dir}/avbd_contact.slang" "${avbd_slang_dir}/avbd_velocity.slang"
				"${CMAKE_CURRENT_LIST_DIR}/AvbdSlangPrelude.cmake"
				"${CMAKE_CURRENT_LIST_DIR}/AvbdEmbedPtx.cmake"
			VERBATIM)
		TARGET_SOURCES(LowLevelDynamics PRIVATE "${avbd_slang_image}")
		TARGET_INCLUDE_DIRECTORIES(LowLevelDynamics PRIVATE "${avbd_slang_out}")
		SET_PROPERTY(SOURCE ${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaPrediction.cpp
			APPEND PROPERTY COMPILE_DEFINITIONS PX_AVBD_SLANG_KERNELS)
	ENDIF()
ENDIF()

IF(PX_AVBD_SLANG_DEVICE AND AVBD_SLANGC AND NOT PX_GENERATE_GPU_PROJECTS_ONLY)
	IF(MSVC)
		SET_PROPERTY(SOURCE ${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaPrediction.cpp
			APPEND PROPERTY COMPILE_OPTIONS /utf-8)
	ENDIF()
	SET(avbd_slang_portable_entries
		avbdPredictRigidBatch avbdContactPredict avbdContactCondition avbdContactPrimal
		avbdContactDual avbdVelocityStart avbdVelocityPrepare avbdVelocityIslands
		avbdVelocityTiles avbdVelocityColor avbdVelocityCheck avbdVelocityFinish)
	SET(avbd_slang_portable_entry_args "")
	FOREACH(avbd_entry ${avbd_slang_portable_entries})
		LIST(APPEND avbd_slang_portable_entry_args -entry ${avbd_entry} -stage compute)
	ENDFOREACH()

	# Portable SPIR-V modules for the gpudevice Vulkan compute backend (P1 + no-f64 fallback).
	SET(avbd_vulkan_hints "$ENV{VULKAN_SDK}/Include")
	IF(WIN32)
		FILE(GLOB avbd_vulkan_sdks LIST_DIRECTORIES true "C:/VulkanSDK/*")
		LIST(SORT avbd_vulkan_sdks ORDER DESCENDING)
		FOREACH(avbd_vk_sdk ${avbd_vulkan_sdks})
			LIST(APPEND avbd_vulkan_hints "${avbd_vk_sdk}/Include")
		ENDFOREACH()
	ENDIF()
	FIND_PATH(AVBD_VULKAN_INCLUDE_DIR NAMES vulkan/vulkan.h HINTS ${avbd_vulkan_hints})
	IF(AVBD_VULKAN_INCLUDE_DIR)
		SET(avbd_slang_spv "${avbd_slang_out}/avbd_kernels.spv")
		SET(avbd_slang_spv_header "${avbd_slang_out}/DyAvbdSlangSpv.h")
		SET(avbd_slang_tile256_spv "${avbd_slang_out}/avbd_tile256.spv")
		SET(avbd_slang_tile256_header "${avbd_slang_out}/DyAvbdSlangTile256Spv.h")
		SET(avbd_slang_nof64_spv "${avbd_slang_out}/avbd_nof64_tile256.spv")
		SET(avbd_slang_nof64_header "${avbd_slang_out}/DyAvbdSlangNoF64Spv.h")
		ADD_CUSTOM_COMMAND(OUTPUT "${avbd_slang_spv_header}" "${avbd_slang_tile256_header}" "${avbd_slang_nof64_header}"
			BYPRODUCTS "${avbd_slang_spv}" "${avbd_slang_tile256_spv}" "${avbd_slang_nof64_spv}"
			COMMAND ${CMAKE_COMMAND} -E make_directory "${avbd_slang_out}"
			COMMAND "${AVBD_SLANGC}" "${avbd_slang_dir}/avbd_kernels.slang"
				-target spirv -fp-mode precise -D AVBD_TARGET_SPIRV=1 -fvk-use-entrypoint-name
				${avbd_slang_portable_entry_args} -o "${avbd_slang_spv}"
			COMMAND ${CMAKE_COMMAND} "-DINPUT=${avbd_slang_spv}" "-DOUTPUT=${avbd_slang_spv_header}"
				"-DNAME=avbdSlangSpv"
				-P "${CMAKE_CURRENT_LIST_DIR}/AvbdEmbedSpv.cmake"
			COMMAND "${AVBD_SLANGC}" "${avbd_slang_dir}/avbd_kernels.slang"
				-target spirv -fp-mode precise -D AVBD_TARGET_SPIRV=1 -D AVBD_TILE_THREAD_COUNT=256 -D AVBD_TILE_CAPACITY=256
				-fvk-use-entrypoint-name -entry avbdVelocityTiles -stage compute
				-o "${avbd_slang_tile256_spv}"
			COMMAND ${CMAKE_COMMAND} "-DINPUT=${avbd_slang_tile256_spv}" "-DOUTPUT=${avbd_slang_tile256_header}"
				"-DNAME=avbdSlangTile256Spv"
				-P "${CMAKE_CURRENT_LIST_DIR}/AvbdEmbedSpv.cmake"
			COMMAND "${AVBD_SLANGC}" "${avbd_slang_dir}/avbd_kernels.slang"
				-target spirv -fp-mode precise -D AVBD_TARGET_SPIRV=1 -D AVBD_NO_FLOAT64=1 -D AVBD_TILE_THREAD_COUNT=256 -D AVBD_TILE_CAPACITY=256
				-fvk-use-entrypoint-name ${avbd_slang_portable_entry_args} -o "${avbd_slang_nof64_spv}"
			COMMAND ${CMAKE_COMMAND} "-DINPUT=${avbd_slang_nof64_spv}" "-DOUTPUT=${avbd_slang_nof64_header}"
				"-DNAME=avbdSlangNoF64Spv"
				-P "${CMAKE_CURRENT_LIST_DIR}/AvbdEmbedSpv.cmake"
			DEPENDS "${avbd_slang_dir}/avbd_kernels.slang" "${avbd_slang_dir}/abi.slang"
				"${avbd_slang_dir}/avbd_math.slang" "${avbd_slang_dir}/avbd_prediction.slang"
				"${avbd_slang_dir}/avbd_contact.slang" "${avbd_slang_dir}/avbd_velocity.slang"
				"${CMAKE_CURRENT_LIST_DIR}/AvbdEmbedSpv.cmake"
			VERBATIM)
		TARGET_SOURCES(LowLevelDynamics PRIVATE "${avbd_slang_spv_header}" "${avbd_slang_tile256_header}" "${avbd_slang_nof64_header}")
		TARGET_INCLUDE_DIRECTORIES(LowLevelDynamics PRIVATE "${avbd_slang_out}")
		SET_PROPERTY(SOURCE
			${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaPrediction.cpp
			${PHYSX_SOURCE_DIR}/gpudevice/src/PxVulkanCompute.cpp
			APPEND PROPERTY COMPILE_DEFINITIONS PX_AVBD_SLANG_VULKAN)
		SET_PROPERTY(SOURCE
			${PHYSX_SOURCE_DIR}/gpudevice/src/PxVulkanCompute.cpp
			APPEND PROPERTY INCLUDE_DIRECTORIES "${AVBD_VULKAN_INCLUDE_DIR}")
	ENDIF()

	FIND_PROGRAM(AVBD_PYTHON NAMES python3 python)
	SET(avbd_webgpu_hints "$ENV{WGPU_NATIVE_DIR}/include" "${PHYSX_ROOT_DIR}/buildtools/webgpu/include")
	FIND_PATH(AVBD_WEBGPU_INCLUDE_DIR NAMES webgpu/wgpu.h HINTS ${avbd_webgpu_hints})
	IF(AVBD_WEBGPU_INCLUDE_DIR AND AVBD_PYTHON)
		SET(avbd_slang_wgsl_header "${avbd_slang_out}/DyAvbdSlangWgsl.h")
		ADD_CUSTOM_COMMAND(OUTPUT "${avbd_slang_wgsl_header}"
			COMMAND ${CMAKE_COMMAND} -E make_directory "${avbd_slang_out}"
			COMMAND "${AVBD_PYTHON}" "${PHYSX_ROOT_DIR}/../tools/gen_avbd_wgsl_header.py"
				--slangc "${AVBD_SLANGC}"
				--input "${avbd_slang_dir}/avbd_kernels.slang"
				--output "${avbd_slang_wgsl_header}"
			DEPENDS "${avbd_slang_dir}/avbd_kernels.slang" "${avbd_slang_dir}/abi.slang"
				"${avbd_slang_dir}/avbd_math.slang" "${avbd_slang_dir}/avbd_prediction.slang"
				"${avbd_slang_dir}/avbd_contact.slang" "${avbd_slang_dir}/avbd_velocity.slang"
				"${PHYSX_ROOT_DIR}/../tools/gen_avbd_wgsl_header.py"
			VERBATIM)
		TARGET_SOURCES(LowLevelDynamics PRIVATE "${avbd_slang_wgsl_header}")
		TARGET_INCLUDE_DIRECTORIES(LowLevelDynamics PRIVATE "${avbd_slang_out}")
		SET_PROPERTY(SOURCE
			${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdCudaPrediction.cpp
			${PHYSX_SOURCE_DIR}/gpudevice/src/PxWebGpuCompute.cpp
			APPEND PROPERTY COMPILE_DEFINITIONS PX_AVBD_SLANG_WEBGPU)
		SET_PROPERTY(SOURCE
			${PHYSX_SOURCE_DIR}/gpudevice/src/PxWebGpuCompute.cpp
			APPEND PROPERTY INCLUDE_DIRECTORIES "${AVBD_WEBGPU_INCLUDE_DIR}")
		IF(WIN32)
			SET(_avbd_wgpu_dlls "")
			FIND_FILE(AVBD_WEBGPU_RUNTIME_DLL NAMES wgpu_native.dll
				HINTS "$ENV{WGPU_NATIVE_DIR}/lib" "$ENV{WGPU_NATIVE_DIR}/bin"
				"${PHYSX_ROOT_DIR}/buildtools/webgpu/lib" "${PHYSX_ROOT_DIR}/buildtools/webgpu/bin")
			IF(AVBD_WEBGPU_RUNTIME_DLL)
				LIST(APPEND _avbd_wgpu_dlls "${AVBD_WEBGPU_RUNTIME_DLL}")
			ENDIF()
			FILE(GLOB _avbd_dxc_dirs LIST_DIRECTORIES true "C:/Program Files (x86)/Windows Kits/10/bin/*/x64")
			LIST(SORT _avbd_dxc_dirs ORDER DESCENDING)
			FOREACH(_dxc_dir ${_avbd_dxc_dirs})
				IF(EXISTS "${_dxc_dir}/dxcompiler.dll" AND EXISTS "${_dxc_dir}/dxil.dll")
					LIST(APPEND _avbd_wgpu_dlls "${_dxc_dir}/dxcompiler.dll" "${_dxc_dir}/dxil.dll")
					BREAK()
				ENDIF()
			ENDFOREACH()
			SET(PX_AVBD_WEBGPU_RUNTIME_DLLS "${_avbd_wgpu_dlls}" CACHE INTERNAL "Runtime DLLs for AVBD WebGPU")
		ENDIF()
	ENDIF()

	# Layout gate: Slang reflection must match sizeof/offsetof of the host structs.
	ADD_EXECUTABLE(avbd_slang_abi "${avbd_slang_dir}/abi_probe.cpp")
	TARGET_INCLUDE_DIRECTORIES(avbd_slang_abi PRIVATE
		"${PHYSX_ROOT_DIR}/include" "${avbd_kernel_dir}")
	SET_TARGET_PROPERTIES(avbd_slang_abi PROPERTIES FOLDER "PhysX/Source/LowLevelDynamics")
	IF(AVBD_PYTHON)
		ADD_CUSTOM_TARGET(avbd_slang_abi_check
			COMMAND "${AVBD_PYTHON}" "${PHYSX_ROOT_DIR}/../tools/slang_abi_check.py"
				--slangc "${AVBD_SLANGC}" --probe "$<TARGET_FILE:avbd_slang_abi>"
				--target all
			DEPENDS avbd_slang_abi
			WORKING_DIRECTORY "${PHYSX_ROOT_DIR}/.."
			COMMENT "Checking Slang AVBD ABI against the PhysX host structs"
			VERBATIM)
	ENDIF()
ENDIF()

GET_TARGET_PROPERTY(PHYSXFOUNDATION_INCLUDES PhysXFoundation INTERFACE_INCLUDE_DIRECTORIES)

TARGET_INCLUDE_DIRECTORIES(LowLevelDynamics 
	PRIVATE ${LOWLEVELDYNAMICS_PLATFORM_INCLUDES}

	PRIVATE ${PHYSXFOUNDATION_INCLUDES}

	PRIVATE ${PHYSX_ROOT_DIR}/include

	PRIVATE ${PHYSX_SOURCE_DIR}/common/src
	
	PRIVATE ${PHYSX_SOURCE_DIR}/geomutils/src/contact
	PRIVATE ${PHYSX_SOURCE_DIR}/geomutils/src
	PRIVATE ${PHYSX_SOURCE_DIR}/geomutils/include
	
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/api/include
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/common/include
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/common/include/pipeline
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/common/include/utils
	PRIVATE ${PHYSX_SOURCE_DIR}/lowlevel/software/include

	PRIVATE ${PHYSX_SOURCE_DIR}/lowleveldynamics/include
	PRIVATE ${PHYSX_SOURCE_DIR}/lowleveldynamics/shared
	PRIVATE ${PHYSX_SOURCE_DIR}/lowleveldynamics/src
	
	PRIVATE ${PHYSX_SOURCE_DIR}/physxgpu/include
	PRIVATE ${PHYSX_SOURCE_DIR}/gpudevice/include
)

# Use generator expressions to set config specific preprocessor definitions
TARGET_COMPILE_DEFINITIONS(LowLevelDynamics 

	# Common to all configurations
	PRIVATE ${LOWLEVELDYNAMICS_COMPILE_DEFS}
)

SET_TARGET_PROPERTIES(LowLevelDynamics PROPERTIES 
    ARCHIVE_OUTPUT_NAME_DEBUG "LowLevelDynamics_static"
    ARCHIVE_OUTPUT_NAME_CHECKED "LowLevelDynamics_static"
    ARCHIVE_OUTPUT_NAME_PROFILE "LowLevelDynamics_static"
    ARCHIVE_OUTPUT_NAME_RELEASE "LowLevelDynamics_static"
)

IF(LLDYNAMICS_COMPILE_PDB_NAME_DEBUG)
	SET_TARGET_PROPERTIES(LowLevelDynamics PROPERTIES 
		COMPILE_PDB_NAME_DEBUG "${LLDYNAMICS_COMPILE_PDB_NAME_DEBUG}"
		COMPILE_PDB_NAME_CHECKED "${LLDYNAMICS_COMPILE_PDB_NAME_CHECKED}"
		COMPILE_PDB_NAME_PROFILE "${LLDYNAMICS_COMPILE_PDB_NAME_PROFILE}"
		COMPILE_PDB_NAME_RELEASE "${LLDYNAMICS_COMPILE_PDB_NAME_RELEASE}"
	)
ENDIF()

IF(PX_EXPORT_LOWLEVEL_PDB)
	SET_TARGET_PROPERTIES(LowLevelDynamics PROPERTIES 
		COMPILE_PDB_OUTPUT_DIRECTORY_DEBUG "${PHYSX_ROOT_DIR}/${PX_ROOT_LIB_DIR}/debug/"
		COMPILE_PDB_OUTPUT_DIRECTORY_CHECKED "${PHYSX_ROOT_DIR}/${PX_ROOT_LIB_DIR}/checked/"
		COMPILE_PDB_OUTPUT_DIRECTORY_PROFILE "${PHYSX_ROOT_DIR}/${PX_ROOT_LIB_DIR}/profile/"
		COMPILE_PDB_OUTPUT_DIRECTORY_RELEASE "${PHYSX_ROOT_DIR}/${PX_ROOT_LIB_DIR}/release/"
	)
ENDIF()

IF(PX_GENERATE_SOURCE_DISTRO)
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRigidPrediction.cu
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRigidContactKernels.cuh
		${LLDYNAMICS_BASE_DIR}/src/avbd/DyAvbdRigidVelocityKernels.cuh
		${CMAKE_CURRENT_LIST_DIR}/AvbdEmbedPtx.cmake)
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${LLDYNAMICS_INCLUDES})
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${LLDYNAMICS_SHARED})
	LIST(APPEND SOURCE_DISTRO_FILE_LIST ${LLDYNAMICS_SOURCE})	
ENDIF()

# enable -fPIC so we can link static libs with the editor
SET_TARGET_PROPERTIES(LowLevelDynamics PROPERTIES POSITION_INDEPENDENT_CODE TRUE)

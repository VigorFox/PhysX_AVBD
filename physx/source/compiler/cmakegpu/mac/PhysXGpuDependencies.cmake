## Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.
## SPDX-License-Identifier: BSD-3-Clause

SET(PHYSX_SOURCE_DIR ${PHYSX_ROOT_DIR}/source)
SET(GPUDEPENDENCIES_PLATFORM_INCLUDES "")

SET(GPUDEPENDENCIES_PLATFORM_SOURCE
	${PHYSX_SOURCE_DIR}/foundation/unix/FdUnixAtomic.cpp
	${PHYSX_SOURCE_DIR}/foundation/unix/FdUnixMutex.cpp
	${PHYSX_SOURCE_DIR}/foundation/unix/FdUnixSync.cpp
	${PHYSX_SOURCE_DIR}/foundation/unix/FdUnixThread.cpp
	${PHYSX_SOURCE_DIR}/foundation/unix/FdUnixPrintString.cpp
	${PHYSX_SOURCE_DIR}/foundation/unix/FdUnixSList.cpp
	${PHYSX_SOURCE_DIR}/foundation/unix/FdUnixSocket.cpp
	${PHYSX_SOURCE_DIR}/foundation/unix/FdUnixTime.cpp
	${PHYSX_SOURCE_DIR}/foundation/unix/FdUnixFPU.cpp
)
SOURCE_GROUP("foundation\\mac" FILES ${GPUDEPENDENCIES_PLATFORM_SOURCE})

SET(GPUDEPENDENCIES_COMPILE_DEFS
	${PHYSX_MAC_COMPILE_DEFS};PX_PHYSX_STATIC_LIB;
	$<$<CONFIG:debug>:${PHYSX_MAC_DEBUG_COMPILE_DEFS};>
	$<$<CONFIG:checked>:${PHYSX_MAC_CHECKED_COMPILE_DEFS};>
	$<$<CONFIG:profile>:${PHYSX_MAC_PROFILE_COMPILE_DEFS};>
	$<$<CONFIG:release>:${PHYSX_MAC_RELEASE_COMPILE_DEFS};>
)

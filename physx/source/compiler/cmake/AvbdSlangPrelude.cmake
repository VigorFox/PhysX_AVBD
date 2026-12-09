# Slang emits an absolute path to its CUDA prelude. Rewrite it to a bare
# include so the generated source does not depend on the toolchain location.
# Also annotate avbdVelocityTiles with __launch_bounds__(1024) matching
# DyAvbdRigidVelocityKernels.cuh so 1024-thread tiles never overflow CTA regs.
file(READ "${SLANG_CU}" contents)
string(REGEX REPLACE "#include \"[^\"]*slang-cuda-prelude\\.h\"" "#include \"slang-cuda-prelude.h\"" contents "${contents}")
string(REPLACE "extern \"C\" __global__ void avbdVelocityTiles(" "extern \"C\" __global__ __launch_bounds__(1024) void avbdVelocityTiles(" contents "${contents}")
file(WRITE "${SLANG_CU}" "${contents}")

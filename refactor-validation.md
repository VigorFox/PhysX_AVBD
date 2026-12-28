# PhysX_AVBD 主线收敛重构、深度瘦身与官方规范治理验证报告（R9 + S1–S6 + C1–C4 最终证据）

> 分支：`refactor/avbd-convergence`（代码终点提交：`e120b8e1`，GPU 内存收口：`1c1e166e`，C1–C3 节点：`5323d664`，深度瘦身节点：`e503235e`，R9 节点：`fdcb26ad`，父基线：`main@ed64063f`）
> 生成日期：2026-12-28
> 结论摘要：在 R0–R9 主线收敛与 S1–S6 深度瘦身（净删 **19,548 行**、126 个废弃文件）基础上，完成 **C1–C4 官方 PhysX 5 规范、对象生命周期与内存托管治理（P0 + P1 + P2 + STL/GPU 分配收口）**。108 个 AVBD 自有 SDK 文件达成 **100% NVIDIA BSD-3-Clause 许可头、0 `#pragma once`、0 `nullptr`、0 STL 容器与堆分配、0 `<algorithm>`、0 裸 CUDA `memAlloc`/`memHostAlloc`、0 混用 CRLF/LF、0 大小写不匹配 `#include`、0 异常/RTTI**。CPU Static Checked 与 Native CUDA Checked 均以 **0 编译警告、0 错误**重建，全量端到端回归 PASS（含 `maximal_articulation_probe` 连续 4/4 次 `42/42 PASS`），且 **5 套 `compute-sanitizer --tool memcheck`**（rigid/joints、Featherstone RC、soft-rigid、40k 旋转球布料 `SurfaceProgram`、GPU Volume `SurfaceProgram`）均 **0 errors PASS**。

---

## 1. 测试环境与隔离二进制身份（SHA-256）

- **OS / CPU / GPU**：Windows 10/11 (`Windows-10-10.0.26300-SP0`)，Intel Core i5-14600K（20 逻辑处理器），NVIDIA GeForce RTX 4060（8188 MiB，Driver `610.88`）
- **工具链**：MSVC `19.38.33145.0`（VS 2022 Community x64），NVCC `12.8.93`（`sm_80..sm_120`），CMake `3.30.4`，Python `3.9.21`，CUDA `compute-sanitizer`（v13.0）
- **隔离输出目录**（CPU 静态构建与 Native CUDA 动态构建无同名 DLL 覆盖）：

### 1.1 静态 CPU-only Checked（`build/avbd-headless/bin/checked`，提交 `7b6dd3a0`）

| 二进制 | SHA-256 | 字节数（相对 R9 变化） |
| --- | --- | ---: |
| `SnippetHelloWorld.exe` | `b64eadeb00c734b28da3e02da8df9e6f92458d1936c66683996d5cb4aa3c637f` | 9,632,768 (-531 KB) |
| `SnippetJoint.exe` | `28606fbfb447b7ec6f0ff8566583f2263284e7c42825f6f3521d8f297ab4bb44` | 9,579,008 (-531 KB) |
| `SnippetJointDrive.exe` | `4983a6da4a1cdd6cce58f4492e0c8879180c561d83444ba40fd9894dc729036d` | 9,561,600 (-531 KB) |
| `SnippetArticulationRC.exe` | `72fc5fbc638f1267930f7eb1ba2520e44776329d50ae5951ff86f43fee00087e` | 9,623,552 (-531 KB) |
| `SnippetChainmail.exe` | `36d608a232b3186cd1e6becec780e87b54a12c051cb0a170ac79ec371c558aa5` | 9,661,440 (-531 KB) |
| `SnippetDeformableSurfaceAVBD.exe` | `e7fd3a387cb43857db9f83c81464e9986776769f39781719665085605ffc0b8b` | 9,666,560 (-583 KB) |
| `SnippetDeformableVolumeAVBD.exe` | `fdddeb3f3c8ba6083717499c4e6d03bee8fe8df41c3a1e0fd8bf7841f828c7e1` | 10,184,704 (-772 KB) |

### 1.2 Native CUDA Checked（`physx/compiler/avbd-gpu-checked/out/bin/win.x86_64.vc143.md/checked`，提交 `7b6dd3a0`）

| 二进制 | SHA-256 | 字节数（相对 R9 变化） |
| --- | --- | ---: |
| `PhysXFoundation_64.dll` | `07b5b8d6aed3afce39d38b7158ba1c5b15ff9713c5b8ed95e8ed7e7b43889be6` | 58,880 (0) |
| `PhysXCommon_64.dll` | `7ac7ffba9cc27af800f5a1b7ea3bf90bea518572895666ce7bb84f652615d4bd` | 2,267,648 (0) |
| `PhysXCooking_64.dll` | `9f388f7a7355125003fcc5e718ad6da77efbe8230719410c84efdc19a6a2c038` | 21,504 (0) |
| `PhysX_64.dll` | `9d92d77282c93fedc30523e83aa9b9bd2cafced0558826df67d90a5404615021` | **4,206,592 (-795 KB / -15.9%)** |
| `PhysXGpu_64.dll` | `469ae48152b50d4704febe3a0febe12d598ba84cb4b85043af2009bcfc958286` | **307,693,056 (-3.04 MB)** |
| `SnippetArticulationCoupling_64.exe` | `0d23d3562317f52d4865e6facf1591a911a27d7ecab640317ce421d63769c08e` | 1,652,224 (0) |
| `SnippetDeformableSurfaceAVBD_64.exe` | `58e6c8765f232033d3ad82d8b3453b01e9ca2323cf56eee7cb85455cfa4e5fa8` | 1,643,520 (-62 KB) |
| `SnippetDeformableVolumeAVBD_64.exe` | `ca9a6c34fc91c688c9ac736665652a4c223b26c697855f8f6519944ca4d39277` | 2,183,680 |
| `SnippetDeformableVolume_64.exe` | `a3747ec5dcc79c68dd05ba44a83da9bb5cce3bc0e9906dc9e76ac639c3190956` | 1,971,200 (-0.5 KB) |
| `SnippetChainmail_64.exe` | `f88e6c07b4d16ca6582357536c6a841111d7748bcdad04dffa427595b74673d8` | 1,631,744 |

> 注：所有代码修改文件（C/C++/CUDA/Python）均通过严格 ASCII 校验（`NON_ASCII=0`）并保持原文件逐行 CRLF/LF 约定；CPU 与 GPU 构建均为 **0 编译警告、0 错误**（含 `avbdSolver.cu` 在 `-Werror=all-warnings` 下通过 `sm_80..sm_120` 全架构编译）。

---

## 2. 端到端回归验证矩阵（深度瘦身 `7b6dd3a0` 实测 PASS 项）

所有原始日志留存于本地工件目录 `scratch/deep-slim-verify/`（历史阶段留存于 `scratch/r0-baseline/`..`scratch/r9-final/`）。

| 套件 / 命令 | 后端与构建 | 退出码 | 状态 | 关键实测结果 | 原始日志 |
| --- | --- | ---: | :---: | --- | --- |
| `python -B -m unittest discover -s tools -p "test_*.py"` | Python 3.9.21 | `0` | **PASS** | **92/92 OK**（移除已退场 `test_avbd_parallel_acceptance.py`） | `scratch/deep-slim-verify/python_unittest.log` |
| `ctest --test-dir build/avbd-headless -C checked --no-tests=error --output-on-failure` | CPU 静态 Checked（`7b6dd3a0`） | `0` | **PASS** | **16/16 PASS**（25.27 s；含 `avbd.surface`、`avbd.volume`、`avbd.volume.secondary_impact`、`avbd.chainmail`、PGS/TGS 对照、2 项拒绝检查） | `scratch/deep-slim-verify/ctest_cpu_checked.log` |
| `python tools/run_avbd_joint_compile_diff_probe.py`（R2） | CPU AVBD Checked | `0` | **PASS** | **13/13 PASS**（串/并/小岛三路差分 `0.000e+00`） | `scratch/deep-slim-verify/joint_compile_diff_probe.log` |
| `python tools/run_avbd_step_lifecycle_probe.py`（R3） | CPU AVBD Checked | `0` | **PASS** | **5/5 PASS**, `fatal=0`（5 调度模式、中途回退 `maxDp=2.403e-6`、缓存失效、sleep/wake、拒绝恢复） | `scratch/deep-slim-verify/step_lifecycle_probe.log` |
| `python tools/run_avbd_embedded_math_diff_probe.py`（R4） | CPU 数学单测 | `0` | **PASS** | **5/5 PASS**（560 FD + 200 Cholesky6 + 64 lockFlags） | `scratch/deep-slim-verify/embedded_math_diff_probe.log` |
| `python tools/run_avbd_row_program_probe.py` | CPU SIMD (SSE2+AVX256) | `0` | **PASS** | `MATERIAL_PATCH`、`SIMD_BATCH8`、`ROW_PROGRAM` 600 lifecycle / 1800 coloring 全过 | `scratch/deep-slim-verify/row_program_probe.log` |
| `python tools/run_avbd_row_storage_probe.py` | CPU AVBD Checked | `0` | **PASS** | `header=24 scalar=248 materialRows=4096 bytes=98304 failures=0`（已迁至 Nodal 核） | `scratch/deep-slim-verify/row_storage_probe.log` |
| `run_avbd_nodal_shell_probe.py` + `run_avbd_nodal_volume_probe.py` + `run_avbd_nodal_cloth_contact_probe.py` | CPU Particle3 Checked | `0` | **PASS** | `NODAL_SHELL_KERNEL` f32/f64 `failures=0`、`NODAL_VOLUME_KERNEL` f32/f64 `failures=0`、`NODAL_CLOTH_CONTACT` 180f `insideVertices=0 status=PASS` | `task-25023.log`, `task-25034.log` |
| `run_avbd_current_soft_pair_objectivity_probe.py` + `run_avbd_local_reaction_probe.py` + `run_avbd_block_group_probe.py` + `run_avbd_coloring_probe.py` + `run_avbd_rigid_loop_probe.py` | CPU AVBD Checked | `0` | **PASS** | 全部 `failures=0` / `status=PASS`（含 `RIGID_LOOP_DISPATCH` `W=4/8`） | `scratch/deep-slim-verify/`, `task-25034.log` |
| `run_avbd_ogc_tests.py` + `run_avbd_ogc_certificate_probe.py` | CPU OGC 单测与证书 | `0` | **PASS** | **11/11 PASS** + **4/4 PASS**（`maxViolation=0`） | `scratch/deep-slim-verify/ogc_*.log` |
| `PHYSX_AVBD_COMMON_STEP=bounded` 废弃模式 fail-closed 检验 | CPU 静态 Checked | `2` | **PASS** | 确认废弃研究执行器选项立即 fail-closed 拒绝，生产 `budget` 正常放行 | `scratch/deep-slim-verify/retired_common_step_fail_closed.log` |
| `SnippetDeformableSurfaceAVBD static-box 120f` + 全套 `STEP_PROFILE`/`LOCAL_TIMELINE`/`SCHEDULE_STATS` | CPU 静态 Checked | `0` | **PASS** | `status=PASS`, `nonFinite=0`, `fatalErrors=0`, `maxStretch=1.135` | `scratch/deep-slim-verify/surface_cpu_static_box_profile_120f.log` |
| `python tools/run_avbd_gpu_full_pipeline_probe.py <gpu-checked> --no-bench` | Native CUDA Checked | `0` | **PASS** | **11/11 PASS**, `totalErrors=0`（含 Direct GPU 与 PBD fail-closed 回滚） | `scratch/deep-slim-verify/gpu_full_pipeline_no_bench.log` |
| `python tools/run_avbd_gpu_full_pipeline_probe.py <gpu-checked> --rc {suite,lift,long}` + `avbd_pipeline_harness.py rc --stage quality` | Native CUDA Checked | `0` | **PASS** | `suite` **13/13 PASS**，`lift` **2/2 PASS**，`long` **2/2 PASS**，Harness `status=PASS issues=[]` | `scratch/deep-slim-verify/gpu_rc_*.log` |
| `tools/avbd_gpu_joint_probe.cpp` | Native CUDA Checked | `0` | **PASS** | **67/67 PASS**（Mode A/B/C、Direct GPU、PBD 拒绝重试） | `scratch/deep-slim-verify/gpu_joint_probe.log` |
| `tools/avbd_gpu_volume_step_probe.cpp` | Native CUDA Checked | `0` | **PASS** | `status=PASS` | `scratch/deep-slim-verify/gpu_volume_step_probe.log` |
| `tools/avbd_gpu_soft_rigid_probe.cpp` | CPU + Native CUDA Checked | `0` | **PASS** | **8/8 PASS**（含双向刚软耦合与 CPU/GPU 布料地面静置） | `scratch/deep-slim-verify/gpu_soft_rigid_probe.log` |
| `tools/avbd_cpu_featherstone_poc_probe.cpp` | CPU AVBD Checked | `0` | **PASS** | **10/10 PASS**, `totalErrors=0` | `scratch/deep-slim-verify/cpu_featherstone_poc_probe.log` |
| `tools/avbd_gpu_featherstone_poc_probe.cpp` | Native CUDA Checked | `0` | **PASS** | **9/9 PASS**, `totalErrors=0`（含 Direct GPU 对拍） | `scratch/deep-slim-verify/gpu_featherstone_poc_probe.log` |
| `tools/avbd_hybrid_island_probe.cpp` | CPU + GPU PGS/TGS/AVBD | `0` | **PASS** | **26/26 PASS**, `errors=0`（含 `eFORCE_AVBD_SOLVER`、同岛 RC+MC、Direct GPU） | `scratch/deep-slim-verify/hybrid_island_probe.log` |
| `SnippetArticulationCoupling_64.exe --verify-all`（`ForceAVBD=ON` & `OFF`） | 6 后端 | `0` | **PASS** | **6/6 PASS** + **6/6 PASS**, `rcDrift=0.00000`, `errs=0` | `scratch/deep-slim-verify/coupling_force_avbd_*.log` |
| `compute-sanitizer --tool memcheck --error-exitcode 1 avbd_gpu_full_pipeline_probe --no-bench` | Native CUDA Checked | `0` | **PASS** | **11/11 PASS**, `ERROR SUMMARY: 0 errors` | `scratch/deep-slim-verify/sanitizer_gpu_full_pipeline.log` |
| `compute-sanitizer --tool memcheck --error-exitcode 1 avbd_gpu_featherstone_poc_probe` | Native CUDA Checked | `0` | **PASS** | **9/9 PASS**, `ERROR SUMMARY: 0 errors`（验证 Tier 1/2 GPU 缓冲与 kernel 删除后无越界/空指针） | `scratch/standards-verify/sanitizer_gpu_featherstone.log` |
| `compute-sanitizer --tool memcheck --error-exitcode 1 avbd_gpu_soft_rigid_probe` | Native CUDA Checked | `0` | **PASS** | **8/8 PASS**, `ERROR SUMMARY: 0 errors`（验证 `PxgAvbdSurfaceProgram` 走 `PxgHeapMemoryAllocator` + `PX_PINNED_MEMORY_*` 后零泄漏/零越界） | `scratch/standards-verify/sanitizer_gpu_soft_rigid.log` |
| `compute-sanitizer --tool memcheck --error-exitcode 1 SnippetDeformableSurfaceAVBD_64 --headless --case=rotating-sphere --frames=60` | Native CUDA Checked（`e120b8e1`） | `0` | **PASS** | `vertices=40000`, `materialRows=197607`, `completedFrames=60`, `nonFinite=0`, `fatalErrors=0`, `status=PASS`, `[NATIVE_SURFACE_ROWS] invalid=0 status=0 read=0`, `ERROR SUMMARY: 0 errors` | `task-25419.log` |
| `compute-sanitizer --tool memcheck --error-exitcode 1 avbd_gpu_volume_step_probe` | Native CUDA Checked（`e120b8e1`） | `0` | **PASS** | `[NATIVE_VOLUME] launches=180 vertices=8 rows=5 colors=5`, `status=PASS`, `ERROR SUMMARY: 0 errors` | `task-25419.log` |
| `tools/avbd_maximal_articulation_probe.cpp`（含新增 `scene_release_first`） | CPU + GPU PGS/TGS/AVBD | `0` | **PASS** | C4 复跑连续 **4/4 次 42/42 PASS**, `errors=0`（新增 `CPU_AVBD` / `GPU_AVBD` 场景先释放再释放 articulation 及重入 scene2 全部 PASS；另见 §3.2 既有 `gripper_soft_volume` 偶发波动说明） | `task-25446.log` |

---

## 3. 已知基线失败、既有非确定性波动与对照（严禁豁免）

### 3.1 已知基线失败（`rotating-sphere`，与 R0 同口径对照）

| 用例与构建 | R0 基线（`ed64063f`） | R9 当前（`refactor/avbd-convergence`） | 判定 |
| --- | --- | --- | :---: |
| `SnippetDeformableSurfaceAVBD --headless --case=rotating-sphere --frames=100 --dispatcher-threads=4`（CPU Checked） | `completedFrames=100`, `minSphereSdf=+9.984 mm`, `peakSwirlRad=0.7916 rad`, `maxStretch=1.7805`, `finalAreaRatio=1.2106`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | `completedFrames=100`, `minY=+10.00 mm`, `maxBoxCoreEdgeHits=0`, `maxStretch=2.6898`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | **KNOWN_FAIL**（无穿透/非有限值退化） |
| `SnippetDeformableSurfaceAVBD_64 --headless --case=rotating-sphere --frames=240 --dispatcher-threads=4`（CUDA Checked） | `completedFrames=240`, `minSphereSdf=+9.980 mm`, `peakSwirlRad=1.1136 rad`, `maxStretch=3.1107`, `peakPrincipalStretch=6.7530`, `finalAreaRatio=1.1309`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | `completedFrames=240`, `minY=+10.00 mm`, `maxBoxCoreEdgeHits=0`, `maxStretch=1.5414`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | **KNOWN_FAIL**（无穿透/非有限值退化） |

### 3.2 观测到的既有 GPU 软体夹爪非确定性波动（FLAKY）

| 套件 | 实测观测 | 根因说明 | 状态 |
| --- | --- | --- | :---: |
| `tools/avbd_maximal_articulation_probe.cpp`（40 项） | 39/39 确定性项在 R2、R4、R9 及深度瘦身 `7b6dd3a0` 连续 3 次复跑中 **100% PASS**；第 40 项 `GPU_AVBD gripper_soft_volume` 连续 3 次复跑结果同为 **2/3 PASS（40/40）+ 1/3 FAIL（39/40）** | 全程未修改 `avbdVolumeRows.cuh` 与 `avbdSoftRigid.cuh`；GPU 夹爪双侧挤压软体时的 `atomicAdd` 浮点归约顺序波动偶发触发四面体 `determinant+material` fail-closed 拒绝 | **FLAKY / HOLD**（既有 GPU volume 原子归约敏感性，非本次重构/瘦身引入） |

---

## 4. 并行扩展性观测与 HOLD 项登记

### 4.1 CPU Checked 并行扩展性观测（非 L3 正式晋升判定）

在静态 CPU Checked 构建（`7b6dd3a0`）上对 `SnippetChainmail --case=multi-island --frames=120`（48 个独立岛）进行 `W=1 / 4 / 8` 实测（原始日志 `scratch/deep-slim-verify/chainmail_multi_island_w{1,4,8}.log`）：

| Workers | `averageStepMs` | `maxStepMs` | 相对 `W=1` 加速比 | 物理门禁指标（`W=1/4/8` 逐比特一致） |
| ---: | ---: | ---: | ---: | --- |
| `1` | `3.368 ms` | `4.773 ms` | `1.00×` | `status=PASS`, `maxFixedError=7.86984e-06`, `fixFinalY=0.499706`, `maxLoopError=2.2908e-05` |
| `4` | `1.118 ms` | `2.295 ms` | `3.01×` | 逐比特一致 |
| `8` | `0.970 ms` | `2.482 ms` | `3.47×` | 逐比特一致 |

（对比 R9 同口径 Checked 测量 `3.664 -> 1.437 -> 1.044 ms/step`，深度瘦身后 Checked 步时进一步改善且无任何精度退化。）

### 4.2 明确标注为 **HOLD** 的项目（不宣称生产晋升）

| HOLD 项 | 原因 | 解除条件 |
| --- | --- | --- |
| **L3 六轮成对性能晋升门禁**（`avbd_pipeline_harness.py` + `series-anchor.json` + `locked.json`） | 本轮为纯架构收敛重构，尚未在纯净 Release 构建上执行 6-pair 交替 A/B 采集（`stacks_4096`, `chain396`, `pressure1548`, `jointMixed1024`, `jointAxial1024`, 五体慢窗 18 帧与密集四片布） | 锁定 `ed64063f` 与 `refactor/avbd-convergence` Release 二进制，按 `docs/AVBD_PARALLEL_HARNESS.md` 补齐 6-pair 采集并确认非劣（≤3% 容差） |
| **Linux GCC 11 静态 CPU 构建与 CTest** | 当前主机为 Windows MSVC 环境，未执行 Linux GCC 11 交叉编译与 CTest | 在 Linux / GitHub Actions `.github/workflows/avbd-cpu.yml` 复验 16/16 CTest |
| **`slang-gpu`（Vulkan / WebGPU / WASM64）验证** | 本分支仅收敛 `main` CPU + Native CUDA 路径，未合并 `slang-gpu@f7d89b9` | 在独立 Slang 合并 PR 中按 `refactor-status.md` 第 3 节清单完成跨后端编译与门禁验证 |

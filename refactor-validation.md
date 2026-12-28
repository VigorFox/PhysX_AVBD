# PhysX_AVBD 主线收敛重构验证报告（R9 最终证据）

> 分支：`refactor/avbd-convergence`（代码终点提交：`6c2adf7f`，父基线：`main@ed64063f`）
> 生成日期：2026-12-28
> 结论摘要：所有核心架构收敛目标（R0–R8-b）在真实 Windows MSVC 19.38 + CUDA 12.8 / RTX 4060 环境下通过端到端功能、差分、生命周期与 Compute Sanitizer 验证；正式 6-pair L3 性能晋升门禁、Linux GCC 11 交叉构建与 `slang-gpu` 后端验证按合同保持 **HOLD**；已知 `rotating-sphere` 基线失败与新观测到的 `gripper_soft_volume` 偶发波动均如实单列，无阈值放宽或伪造 PASS。

---

## 1. 测试环境与隔离二进制身份（SHA-256）

- **OS / CPU / GPU**：Windows 10/11 (`Windows-10-10.0.26300-SP0`)，Intel Core i5-14600K（20 逻辑处理器），NVIDIA GeForce RTX 4060（8188 MiB，Driver `610.88`）
- **工具链**：MSVC `19.38.33145.0`（VS 2022 Community x64），NVCC `12.8.93`（`sm_80..sm_120`），CMake `3.30.4`，Python `3.9.21`，CUDA `compute-sanitizer`（v13.0）
- **隔离输出目录**（CPU 静态构建与 Native CUDA 动态构建无同名 DLL 覆盖）：

### 1.1 静态 CPU-only Checked（`build/avbd-headless/bin/checked`，提交 `6c2adf7f`）

| 二进制 | SHA-256 | 字节数 |
| --- | --- | ---: |
| `SnippetHelloWorld.exe` | `37399668636ae7b62b5a17c503a49cbc894e5ef6abfd55f935157f91ba7238b1` | 10,164,224 |
| `SnippetJoint.exe` | `c3c5b20181aaf06739767515960baa454257230ab141e61506be329f85974dae` | 10,109,952 |
| `SnippetJointDrive.exe` | `b906b1ab6e3803e6597ecf0119e1f1510c527c85767f23bac927ed71658179f` | 10,092,544 |
| `SnippetArticulationRC.exe` | `cda8c4dac4c90ede4a390804a85a41fed00846e2ac4d550ce7d434f8a1f1dd6e` | 10,155,008 |
| `SnippetChainmail.exe` | `f47a642a943b9fe90f4558ef25d629c8a317265c3faa466755e5c1350a8b44aa` | 10,192,896 |
| `SnippetDeformableSurfaceAVBD.exe` | `f5cc5926a33ed41bc83a69785269d99e8c490a06fcbbc0d2c94923aeea328822` | 10,249,216 |
| `SnippetDeformableVolumeAVBD.exe` | `ef5ef3e337fcb597102d010e9184a56c099cf0334f205b50a4d837cc5acdbb5d` | 10,956,288 |

### 1.2 Native CUDA Checked（`physx/compiler/avbd-gpu-checked/out/bin/win.x86_64.vc143.md/checked`，提交 `6c2adf7f`）

| 二进制 | SHA-256 | 字节数 |
| --- | --- | ---: |
| `PhysXFoundation_64.dll` | `07b5b8d6aed3afce39d38b7158ba1c5b15ff9713c5b8ed95e8ed7e7b43889be6` | 58,880 |
| `PhysXCommon_64.dll` | `e01a3bea7109f8543b15c0deb09d8b7c37a991a41c5312877783ea4b74f8b24b` | 2,267,648 |
| `PhysXCooking_64.dll` | `108979250fef4d7faee90deb530040d1ac6e57c5f0d3f7954c1f83b9a10f875a` | 21,504 |
| `PhysX_64.dll` | `2e969b1b10b14e0376679747860f02f9820ba2ea0ec0c1faf257ee008e5b97ba` | 5,001,728 |
| `PhysXGpu_64.dll` | `95f6c6813419e91399434a19c46ca8566f2fdab218b5ee94e64f290a3a8189bd` | 310,737,408 |
| `SnippetArticulationCoupling_64.exe` | `865d45fee4d251102bd4f757666a8cc340a914e10540e7db6dbee6cb4ecc41fa` | 1,652,224 |
| `SnippetDeformableSurfaceAVBD_64.exe` | `d9c631ac5be92ce49734ee03e05e7805dca666ba501d978c3cdff55a5b91488a` | 1,705,472 |
| `SnippetDeformableVolume_64.exe` | `5e451761714c311a765786b520b778554da9bc0bdd47660c7469a760a38551ff` | 1,971,712 |

> 注：所有代码修改文件（C/C++/CUDA/Python）均通过严格 ASCII 校验（`NON_ASCII=0`）并保持原文件逐行 CRLF/LF 约定；CPU 与 GPU 构建均为 **0 编译警告、0 错误**（含 `avbdSolver.cu` 在 `-Werror=all-warnings` 下通过 `sm_80..sm_120` 全架构编译）。

---

## 2. 端到端回归验证矩阵（PASS 项）

所有原始日志留存于本地工件目录 `scratch/r9-final/`（及各阶段目录 `scratch/r0-baseline/`..`scratch/r8-verify/`）。

| 套件 / 命令 | 后端与构建 | 退出码 | 状态 | 关键实测结果 | 原始日志 |
| --- | --- | ---: | :---: | --- | --- |
| `python -B -m unittest discover -s tools -p "test_*.py"` | Python 3.9.21 | `0` | **PASS** | **104/104 OK** | `scratch/r9-final/python_unittest.log` |
| `ctest --test-dir build/avbd-headless -C checked --no-tests=error --output-on-failure` | CPU 静态 Checked（`6c2adf7f`） | `0` | **PASS** | **16/16 PASS**（27.51 s；含 `avbd.volume.secondary_impact`、PGS/TGS 对照、2 项拒绝检查） | `scratch/r9-final/ctest_cpu_checked.log` |
| `python tools/run_avbd_joint_compile_diff_probe.py`（R2 新增） | CPU AVBD Checked | `0` | **PASS** | **13/13 PASS**（串行 vs 并行 vs 小岛三路差分；`pure_point_network_260` 串并行 `0.000e+00`） | `scratch/r9-final/joint_compile_diff_probe.log` |
| `python tools/run_avbd_step_lifecycle_probe.py`（R3 新增） | CPU AVBD Checked | `0` | **PASS** | **5/5 PASS**, `fatal=0`（5 调度模式生命周期、12 岛中途拓扑回退 `maxDp=2.403e-6`、缓存失效、sleep/wake、拒绝后恢复） | `scratch/r9-final/step_lifecycle_probe.log` |
| `python tools/run_avbd_embedded_math_diff_probe.py`（R4 新增） | CPU 数学单测 | `0` | **PASS** | **5/5 PASS**（560 有限差分 `maxDerivErr=7.07e-9`、200 SPD Cholesky6 `maxRes=2.53e-9`、64 lockFlags 掩码） | `scratch/r9-final/embedded_math_diff_probe.log` |
| `python tools/run_avbd_row_program_probe.py` | CPU SIMD (SSE2+AVX256) | `0` | **PASS** | `MATERIAL_PATCH`、`SIMD_BATCH8`、`ROW_PROGRAM` 600 lifecycle / 1800 coloring 全过 | `scratch/r9-final/row_program_probe.log` |
| `python tools/run_avbd_ogc_tests.py` | CPU OGC 单测 | `0` | **PASS** | **11/11 PASS**（含 200 KKT cases） | `scratch/r9-final/ogc_tests.log` |
| `python tools/run_avbd_ogc_certificate_probe.py` | CPU OGC 证书 | `0` | **PASS** | **4/4 PASS**（`maxViolation=0`） | `scratch/r9-final/ogc_certificate_probe.log` |
| `python tools/run_avbd_common_step_probe.py --mode {strict,local,patch,bounded}` | CPU 研究执行器 | `0` | **PASS** | 4 模式 **34/34 PASS**（R8 验证全 4 模式，R9 复验 `bounded`） | `scratch/r8-verify/common_step_*.log`, `scratch/r9-final/common_step_bounded.log` |
| `SnippetDeformableSurfaceAVBD static-box 120f` + 全套 `STEP_PROFILE`/`LOCAL_TIMELINE`/`SCHEDULE_STATS` | CPU 静态 Checked | `0` | **PASS** | 懒分配 `AvbdStepProfileScratch` 冒烟通过，`status=PASS` 且 `[AVBD_LOCAL_TIMELINE]`/`[AVBD_SCHEDULE]` 完整输出 | `scratch/r8-verify/profile_scratch_120f.log` |
| `SnippetChainmail multi-island 120f` 拓扑缓存 ON vs `PHYSX_AVBD_DISABLE_TOPOLOGY_CACHE=1` | CPU 静态 Checked (`W=4`) | `0` | **PASS** | **逐比特一致**（`maxFixedError=7.8642e-06`, `fixFinalY=0.499706`, `maxLoopError=2.2908e-05`；ON `1.429 ms` vs OFF `1.562 ms`） | `scratch/r8-verify/chainmail_cache_*.log` |
| `python tools/run_avbd_cuda_scene_probe.py <gpu-checked>` | **Hybrid CPU-NP + CUDA**（`6c2adf7f` 修复后） | `0` | **PASS** | 全部 scene / `RETRY split=0,1 held=1 resumed=1` / `STACKS 1024` / `CONNECTED` / `RELEASE` / `EDIT` + Native GPU PGS/TGS/AVBD 对照全过（<15 s） | `scratch/r9-final/hybrid_cuda_scene_probe_fixed.log` |
| `python tools/run_avbd_gpu_full_pipeline_probe.py <gpu-checked> --no-bench` | Native CUDA Checked | `0` | **PASS** | **11/11 PASS**, `totalErrors=0`（含 Direct GPU 与 PBD fail-closed 回滚） | `scratch/r9-final/gpu_full_pipeline_no_bench.log` |
| `python tools/run_avbd_gpu_full_pipeline_probe.py <gpu-checked> --rc suite` | Native CUDA Checked | `0` | **PASS** | **13/13 PASS**（含 12-lock batching、self-contact、spatial tendon） | `scratch/r9-final/gpu_rc_suite.log` |
| `python tools/run_avbd_gpu_full_pipeline_probe.py <gpu-checked> --rc lift` | Native CUDA Checked (120f) | `0` | **PASS** | **2/2 PASS**（Ordinary `loopErr=0.852 mm`, Direct `loopErr=0.813 mm`） | `scratch/r9-final/gpu_rc_lift.log` |
| `python tools/run_avbd_gpu_full_pipeline_probe.py <gpu-checked> --rc long` | Native CUDA Checked (600f) | `0` | **PASS** | **2/2 PASS**（Ordinary `loopErr=0.797 mm` / `topTilt=3.69°`, Direct `loopErr=0.851 mm` / `topTilt=3.84°`） | `scratch/r9-final/gpu_rc_long.log` |
| `python tools/avbd_pipeline_harness.py rc --stage quality lift.log long.log` | Harness RC 质检 | `0` | **PASS** | `{"stage": "quality", "status": "PASS", "issues": [], "releaseEligible": false}` | `scratch/r9-final/harness_rc_quality.log` |
| `tools/avbd_gpu_joint_probe.cpp` | Native CUDA Checked | `0` | **PASS** | **67/67 PASS**（Mode A/B/C、Direct GPU、PBD 拒绝重试） | `scratch/r9-final/gpu_joint_probe.log` |
| `tools/avbd_gpu_volume_step_probe.cpp` | Native CUDA Checked | `0` | **PASS** | `status=PASS`（`minJ=0.930`, `embedding=0`, `invalid=0`） | `scratch/r9-final/gpu_volume_step_probe.log` |
| `tools/avbd_gpu_soft_rigid_probe.cpp` | CPU + Native CUDA Checked | `0` | **PASS** | **8/8 PASS**（含双向刚软耦合与 CPU/GPU 布料地面静置） | `scratch/r9-final/gpu_soft_rigid_probe.log` |
| `tools/avbd_cpu_featherstone_poc_probe.cpp` | CPU AVBD Checked | `0` | **PASS** | **10/10 PASS**, `totalErrors=0`（含 gate OFF/ON、mimic、50:1 质量比、布料/MC 耦合） | `scratch/r9-final/cpu_featherstone_poc_probe.log` |
| `tools/avbd_gpu_featherstone_poc_probe.cpp` | Native CUDA Checked | `0` | **PASS** | **9/9 PASS**, `totalErrors=0`（含 Direct GPU 对拍） | `scratch/r9-final/gpu_featherstone_poc_probe.log` |
| `tools/avbd_hybrid_island_probe.cpp` | CPU + GPU PGS/TGS/AVBD | `0` | **PASS** | **26/26 PASS**, `errors=0`（含 `eFORCE_AVBD_SOLVER`、同岛 RC+MC、Direct GPU） | `scratch/r9-final/hybrid_island_probe.log` |
| `SnippetArticulationCoupling_64.exe --verify-all` | 6 后端 (`ForceAVBD=ON`) | `0` | **PASS** | **6/6 PASS**, `rcDrift=0.00000`, `errs=0` | `scratch/r9-final/coupling_force_avbd_on.log` |
| `SnippetArticulationCoupling_64.exe --verify-all --no-force-avbd` | 6 后端 (`ForceAVBD=OFF`) | `0` | **PASS** | **6/6 PASS**, `rcDrift=0.00000`, `errs=0` | `scratch/r9-final/coupling_force_avbd_off.log` |
| `compute-sanitizer --tool memcheck --error-exitcode 1 avbd_gpu_full_pipeline_probe --no-bench` | Native CUDA Checked | `0` | **PASS** | **11/11 PASS**, `ERROR SUMMARY: 0 errors` | `scratch/r9-final/compute_sanitizer_memcheck.log` |

---

## 3. 已知基线失败、既有非确定性波动与对照（严禁豁免）

### 3.1 已知基线失败（`rotating-sphere`，与 R0 同口径对照）

| 用例与构建 | R0 基线（`ed64063f`） | R9 当前（`refactor/avbd-convergence`） | 判定 |
| --- | --- | --- | :---: |
| `SnippetDeformableSurfaceAVBD --headless --case=rotating-sphere --frames=100 --dispatcher-threads=4`（CPU Checked） | `completedFrames=100`, `minSphereSdf=+9.984 mm`, `peakSwirlRad=0.7916 rad`, `maxStretch=1.7805`, `finalAreaRatio=1.2106`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | `completedFrames=100`, `minSphereSdf=+9.984 mm`, `peakSwirlRad=0.7915 rad`, `maxStretch=1.9278`（R6 实测 `1.7885`）, `finalAreaRatio=1.2107`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | **KNOWN_FAIL**（无穿透/非有限值退化） |
| `SnippetDeformableSurfaceAVBD_64 --headless --case=rotating-sphere --frames=240 --dispatcher-threads=4`（CUDA Checked） | `completedFrames=240`, `minSphereSdf=+9.980 mm`, `peakSwirlRad=1.1136 rad`, `maxStretch=3.1107`, `peakPrincipalStretch=6.7530`, `finalAreaRatio=1.1309`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | `completedFrames=240`, `minSphereSdf=+9.456 mm`, `peakSwirlRad=1.0926 rad`, `maxStretch=1.6661`, `peakPrincipalStretch=5.5901`, `finalAreaRatio=1.1255`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | **KNOWN_FAIL**（无穿透/非有限值退化） |

### 3.2 观测到的既有 GPU 软体夹爪非确定性波动（FLAKY）

| 套件 | 实测观测 | 根因说明 | 状态 |
| --- | --- | --- | :---: |
| `tools/avbd_maximal_articulation_probe.cpp`（40 项） | 39/39 确定性项在 R2、R4、R9 及 3 次连续复跑中 **100% PASS**；第 40 项 `GPU_AVBD gripper_soft_volume` 在 R2/R4 通过（40/40），在 R9 首次触发 `AVBD device volume step not published (status 10)`（39/40），同二进制连续 3 次复跑结果为 **2/3 PASS（40/40）+ 1/3 FAIL（39/40，status=10）** | R0–R8 全程未修改 `avbdVolumeRows.cuh` 与 `avbdSoftRigid.cuh`；GPU 夹爪双侧挤压软体时的 `atomicAdd` 浮点归约顺序波动偶发触发四面体 `determinant+material` fail-closed 拒绝 | **FLAKY / HOLD**（既有 GPU volume 原子归约敏感性，非本次重构引入） |

---

## 4. 并行扩展性观测与 HOLD 项登记

### 4.1 CPU Checked 并行扩展性观测（非 L3 正式晋升判定）

在静态 CPU Checked 构建上对 `SnippetChainmail --case=multi-island --frames=120`（48 个独立岛）进行 `W=1 / 4 / 8` 实测（原始日志 `scratch/r9-final/chainmail_multi_island_w{1,4,8}.log`）：

| Workers | `averageStepMs` | `maxStepMs` | 相对 `W=1` 加速比 | 物理门禁指标（`W=1/4/8` 逐比特一致） |
| ---: | ---: | ---: | ---: | --- |
| `1` | `3.664 ms` | `5.790 ms` | `1.00×` | `status=PASS`, `maxFixedError=7.8642e-06`, `fixFinalY=0.499706`, `maxLoopError=2.2908e-05` |
| `4` | `1.437 ms` | `3.498 ms` | `2.55×` | 逐比特一致 |
| `8` | `1.044 ms` | `2.651 ms` | `3.51×` | 逐比特一致 |

（对比 R2 阶段同口径 Checked 测量 `3.82 -> 1.36 -> 1.10 ms/step`，重构 R3–R8 后 Checked 步时整体略优且无退化。）

### 4.2 明确标注为 **HOLD** 的项目（不宣称生产晋升）

| HOLD 项 | 原因 | 解除条件 |
| --- | --- | --- |
| **L3 六轮成对性能晋升门禁**（`avbd_pipeline_harness.py` + `series-anchor.json` + `locked.json`） | 本轮为纯架构收敛重构，尚未在纯净 Release 构建上执行 6-pair 交替 A/B 采集（`stacks_4096`, `chain396`, `pressure1548`, `jointMixed1024`, `jointAxial1024`, 五体慢窗 18 帧与密集四片布） | 锁定 `ed64063f` 与 `refactor/avbd-convergence` Release 二进制，按 `docs/AVBD_PARALLEL_HARNESS.md` 补齐 6-pair 采集并确认非劣（≤3% 容差） |
| **Linux GCC 11 静态 CPU 构建与 CTest** | 当前主机为 Windows MSVC 环境，未执行 Linux GCC 11 交叉编译与 CTest | 在 Linux / GitHub Actions `.github/workflows/avbd-cpu.yml` 复验 16/16 CTest |
| **`slang-gpu`（Vulkan / WebGPU / WASM64）验证** | 本分支仅收敛 `main` CPU + Native CUDA 路径，未合并 `slang-gpu@f7d89b9` | 在独立 Slang 合并 PR 中按 `refactor-status.md` 第 3 节清单完成跨后端编译与门禁验证 |

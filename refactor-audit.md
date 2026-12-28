# PhysX_AVBD 主线架构收敛与重构审计（R0 基线交付）

> 分支：`refactor/avbd-convergence`（独立工作分支，未修改或推送至 `main` / `slang-gpu`）
> 生成日期：2026-12-28
> 本文件为 R0 阶段交付物，仅做基线固化、调用关系审计、重复与风险登记，**未删除任何生产/实验路径，未修改任何默认求解路由**。

---

## 1. 仓库基线、硬件环境与二进制身份

### 1.1 提交与跨分支基线

| 项目 | 值 | 说明 |
| --- | --- | --- |
| 当前工作分支 HEAD | `ed64063faf68d72591100a5e6872c952e6dbccdd` | `main` 最新推送提交（来自 `slang-gpu` 精选 P0/P1/P2 回迁） |
| 指引文档审查基线 | `f2458bbde46c5c30d178d097e344558cc8c1657c` | `ed64063f` 仅在其上增加 1 个提交 |
| 跨平台只读参考 | `slang-gpu` @ `f7d89b91166b112d87a84e35cdd06fc64b99761e` | 位于只读对照库 `D:\projects\PhysX_AVBD_4` |
| 仓库 `AGENTS.md` | 无根级约束 | 仅 `reference/three-avbd/AGENTS.md`（第三方参考） |

**HEAD 相对 `f2458bbd` 的锚点差异**：
- `physx/source/lowleveldynamics/src/avbd/*`（全部 115 个 CPU AVBD 文件，共 43,352 行）：**与 `f2458bbd` 逐行一致，0 行漂移**。
- `physx/source/gpusolver/src/PxgAvbdCudaSolverCore.cpp`（2,238 行）：在 `gpuMemDMAbackSolverData()`（L1225）增加 1 行 `needsHostContactStreamReadback()` 条件，`solveContactMultiBlockParallel()` 移至 **L1496**（+1），`prepareEmbeddedFrame()` 移至 **L2039**（+1）。
- 其余变更位于窄相（`cudaBox.cu`、`PxgNarrowphaseCore.*`、`PxgNphaseImplementationContext.*`）、宽相（`PxgCudaBroadPhaseSap.cpp`）、PGS/TGS 求解器零初始化（`PxgCudaSolverCore.cpp`、`PxgTGSCudaSolverCore.cpp`、`PxgContext.cpp`）、SoftBody 剪枝（`PxgSoftBodyCore.cpp`）、PVD 标志透传（`PxsContext.*`、`NpScene.cpp`）及 `PxgAvbdSurfaceProgram.h` / `tools/avbd_row_program_probe.cpp`。

### 1.2 硬件与工具链

| 项目 | 实测值 |
| --- | --- |
| OS | Windows 10/11 (`Windows-10-10.0.26300-SP0`) |
| CPU | Intel(R) Core(TM) i5-14600K（20 逻辑处理器） |
| GPU / 驱动 | NVIDIA GeForce RTX 4060（8188 MiB），Driver `610.88` |
| 编译器（Windows C++） | MSVC `19.38.33145.0`（VS 2022 Community x64） |
| CUDA 工具链 | NVCC `12.8.93`（`sm_89`，独立输出目录构建） |
| 构建/脚本工具 | CMake `3.30.4`（VS 2022 生成器显式 `-G "Visual Studio 17 2022" -A x64`），Python `3.9.21` |

> **环境备忘**：本机 `PATH` 中 `C:\MinGW\bin\cmake.exe` 若不显式指定 `-G "Visual Studio 17 2022" -A x64` 会默认选中 Ninja + MinGW GCC，进而因 MSVC 风格标志报错；Windows 上配置 `tools/avbd_headless` 需显式传 `-G "Visual Studio 17 2022" -A x64`。

### 1.3 隔离输出目录与二进制 SHA-256

CPU 静态构建与 CUDA 动态构建严格使用不同输出目录，无同名 DLL 覆盖：

**A. 静态 CPU-only Checked（`build/avbd-headless/bin/checked`）**：
- `SnippetHelloWorld.exe`: `ab24d391950708b2498d8500d69bfab3d5ada9b4bc2c712bff857654a5bf5ad6` (10,199,040 B)
- `SnippetJoint.exe`: `f50da5d42e68904e41e66f87f93c5501bed08ab698375d08e8d5efa4297207a8` (10,145,280 B)
- `SnippetJointDrive.exe`: `24b0e5509d2a0793be38809916820a5101405a422112593c32b66226c9bba8fa` (10,127,872 B)
- `SnippetArticulationRC.exe`: `5a0582b976a2a715f0ceaa6f9f27630a2ed7e9803de5e22e81673694d6965efd` (10,189,824 B)
- `SnippetChainmail.exe`: `6e6205812aa7f523d8ede94b1179db52ac42341914e2e94ecc0feec3452fbc8a` (10,228,224 B)
- `SnippetDeformableSurfaceAVBD.exe`: `d995a04e490d91aa75fbd28164efb8b2cc60a39eef27ba9c18c21d6e3effad84` (10,284,544 B)
- `SnippetDeformableVolumeAVBD.exe`: `ea58885e894d8e5523d8603f4fda742b1c2a37edfd2666a25b8eb66ca54b1f8dc` (10,991,104 B)

**B. Native CUDA Checked（`physx/compiler/avbd-gpu-checked/out/bin/win.x86_64.vc143.md/checked`）**：
- `PhysXFoundation_64.dll`: `07b5b8d6aed3afce39d38b7158ba1c5b15ff9713c5b8ed95e8ed7e7b43889be6` (58,880 B)
- `PhysXCommon_64.dll`: `e01a3bea7109f8543b15c0deb09d8b7c37a991a41c5312877783ea4b74f8b24b` (2,267,648 B)
- `PhysXCooking_64.dll`: `108979250fef4d7faee90deb530040d1ac6e57c5f0d3f7954c1f83b9a10f875a` (21,504 B)
- `PhysX_64.dll`: `527bf4f7cd7836d72b9a1ff6c83fbf3e8fa2916218fac662c38dd1f74841c833` (5,032,448 B)
- `PhysXGpu_64.dll`: `97e8dc242259733827e9bff2578f961ea020764fcfd8368452769f684875cce0` (310,734,336 B)
- `SnippetArticulationCoupling_64.exe`: `86df47b0b69af397ec88c636d48c95171464788ed44f6e4675d5573d86e80adf` (1,652,224 B)
- `SnippetDeformableSurfaceAVBD_64.exe`: `dd83cc30b3a55e77d1697c4fe3ba43139e4f24b5f8276f8011f75857a622fd47` (1,705,472 B)
- `SnippetDeformableVolume_64.exe`: `95a8d902d64cf98206a6c732b3c1979ab811579539e6b40b076e11d5db167a5f` (1,971,712 B)

---

## 2. R0 实测回归基线与已知失败登记

原始日志留存于本地工件目录 `scratch/r0-baseline/`（不提交进仓库）。

### 2.1 通过项（PASS）

| 套件 | 实际后端 / 构建 | 退出码 | 结果摘要 |
| --- | --- | ---: | --- |
| `python -B -m unittest discover -s tools -p "test_*.py"` | Python 3.9.21 | `0` | **104/104 OK**（2.58 s） |
| `ctest --test-dir build/avbd-headless -C checked --no-tests=error` | 静态 CPU Checked（MSVC 19.38） | `0` | **16/16 PASS**（33.61 s；含 `avbd.volume.secondary_impact`、9 组 AVBD/PGS/TGS gated、2 组拒绝检查） |
| `run_avbd_gpu_full_pipeline_probe.py $gpu --no-bench` | Native CUDA Checked（RTX 4060） | `0` | **11/11 PASS**，`totalErrors=0`（含 Direct GPU、RC 准入、PBD 粒子 fail-closed 回滚） |
| `run_avbd_gpu_full_pipeline_probe.py $gpu --rc suite` | Native CUDA Checked | `0` | **13/13 PASS**（含 12-lock batching、self-contact、spatial tendon） |
| `run_avbd_gpu_full_pipeline_probe.py $gpu --rc lift` | Native CUDA Checked（120f） | `0` | **2/2 PASS**（Ordinary `loopErr=0.814 mm`, Direct `loopErr=0.911 mm`） |
| `run_avbd_gpu_full_pipeline_probe.py $gpu --rc long` | Native CUDA Checked（600f） | `0` | **2/2 PASS**（Ordinary `loopErr=0.797 mm` / `topTilt=3.65°`, Direct `loopErr=0.926 mm` / `topTilt=3.89°`） |
| `avbd_pipeline_harness.py rc lift.log long.log --stage quality` | Harness 校验 | `0` | `stage=quality, status=PASS, issues=[], releaseEligible=false` |
| `SnippetArticulationCoupling_64.exe --verify-all` | Checked 6 后端（`ForceAVBD=ON`） | `0` | **6/6 PASS**，`rcDrift=0.00000`, `errs=0` |
| `SnippetArticulationCoupling_64.exe --verify-all --no-force-avbd` | Checked 6 后端（`ForceAVBD=OFF`） | `0` | **6/6 PASS**，`rcDrift=0.00000`, `errs=0` |

> **工具链细节记录**：PowerShell 5.1 下 `Tee-Object` 写出 UTF-16LE BOM，会导致 `avbd_pipeline_harness.py rc`（按 UTF-8 解析）报 `exit=2`；后续运行需使用 `Out-File -Encoding utf8` 或 Python 直接重定向 UTF-8。

### 2.2 基线已知失败与 HOLD 项（严禁豁免或重标为 PASS）

| 项目 | 状态 | 实测基线记录 | 处置原则 |
| --- | --- | --- | --- |
| `SnippetDeformableSurfaceAVBD --case=rotating-sphere`（CPU Checked 100f W=4） | **已知 FAIL** | `completedFrames=100`, `minSphereSdf=+9.984 mm`, `peakSwirlRad=0.7916 rad`, `maxStretch=1.7805`, `peakPrincipalStretch=2.3891`, `finalAreaRatio=1.2106`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | 保留原 gate，单列对照；重构不得扩大 stretch/area 误差或引入穿透/非有限值 |
| `SnippetDeformableSurfaceAVBD --case=rotating-sphere`（CUDA Checked 240f W=4） | **已知 FAIL** | `completedFrames=240`, `minSphereSdf=+9.980 mm`, `peakSwirlRad=1.1136 rad`, `maxStretch=3.1107`, `peakPrincipalStretch=6.7530`, `finalAreaRatio=1.1309`, `nonFinite=0`, `fatalErrors=0`, `status=FAIL reason=physical_contract` | 同上 |
| `SnippetDeformableVolumeAVBD --case=rigid-on-soft` | **预期 fail-closed** | 初始 0.10 m 三角形重叠被几何域检验拒绝，由 `avbd.reject.Volume` 持续回归 | 保留 fail-closed 行为 |
| L3 六轮成对性能基线（`benchmark_avbd_dense_scaling.py` / `jointMixed1024` / `jointAxial1024`） | **HOLD（R0 未采集）** | 尚未生成正式 `series-anchor.json` 与 6-pair `locked.json` | 在进入 R2/R3/R5/R6 性能敏感改动前锁定 `ed64063f` 为固定 series anchor 并补齐配对采集 |
| Linux GCC 11 交叉构建与 CTest | **HOLD（本机为 Windows）** | 本机未在本次 R0 跑 Linux GCC 11 | 保留 `.github/workflows/avbd-cpu.yml` 合同，合并前由 Linux/CI 复验 |

---

## 3. 生产与实验执行路径全景审计（10 条路径）

缩写：`C = physx/source/lowleveldynamics/src/avbd/`，`G = physx/source/gpusolver/`。

| # | 路径 | 默认启用 | 入口与准入条件 | 核心数据所有者 | 执行阶段 | 历史与最终发布 | 失败 / 拒绝路径 | 现有测试 |
| --- | --- | :---: | --- | --- | --- | --- | --- | --- |
| 1 | **CPU 普通刚体与一般关节（全局着色）** | 是 | `PxSolverType::eAVBD`（CPU），`!localBudget && !commonProgram && !sheetOnly`，非小岛大分量（`DyAvbdDynamics.cpp:6670`） | `AvbdDynamicsContext`（`mBodies`, `mRows`, `mJoints`, `mJointStates`, `mColorOffsets/Blocks`） | Collect → Contact/JointPrep → CompileRowProgram（或 TopologyCache 复用）→ Colored Primal → JointRefresh（串行或并行区间）→ Dual → VelocityMaterial → Publish | `mContactWarm` + `mJointStates` + `mTopologyCache`；`finishStep()` 统一写回 `PxsBodyCore` 与 `ConstraintWriteback` | `mLocalDomainFailed` 阻断发布，保留旧状态与缓存清理 | `avbd.hello_world`, `avbd.joint`, `avbd.drive`, `avbd.chainmail`, `avbd_row_program_probe` |
| 2 | **CPU 独立小岛快路径** | 是 | `DyAvbdIslandSolve.inl:9` `buildSmallIslands()`：`iteration==0 && !commonProgram && !localBudget && !hasParticleBlocks` 且岛体数/约束数满足小岛上限，无弹性框/多体四面体 | 共享 `mBodies`/`mRows`，私有索引段 `mSmallIslands`, `mIslandOrder`, `mIslandJoints`, `mIslandContacts`, `mSmallIslandJointMask` | 单任务内联推进整个岛的 `iter=0..limit`：`solvePrimalBlock` + `refreshSingleJointInPlace` + `applyDualRange` + Chebyshev + 收敛早退 | 同步写回 `mJointStates`/`mArticJoints`；最终由统一 `finishStep()` 发布 | 若 `refreshSingleJointInPlace()` 行数变化返回 `false`，置 `topologyFailIter` 并交 `finishFallbackSmallIslands()` 串行恢复 | `SnippetChainmail multi-island`（48 岛）、`avbd.joint`、`avbd.hello_world` |
| 3 | **CPU 固定预算 Particle3（通用四轮）** | 是 | 场景存在激活 Deformable Volume 或未被 Sheet 独占接管的 Surface（`nativeParticles==true` → `mStep.commonProgram=true`, `mStep.localBudget=4`） | `mBlocks`（含 Particle3）、`mRows`、`mParticleContacts`、`mNodalContacts`、`mTetrahedronMaterials` | 4 轮原地着色 Primal（可交替逆序 `reverseColors`）+ `applyDualRange` + 1 次 BDF 速度重建 + 1 次发布（跳过刚体 `prepareImpactMaterial`） | `mNodalHistory` / `mWarmDomain`；仅在域证书通过后发布 | 阻尼表面、非 Neo-Hookean 体积、初始深穿透均 fail-closed 报错并回滚 | `avbd.surface`, `avbd.volume`, `avbd.volume.secondary_impact`, `avbd.reject.*` |
| 4 | **CPU Incidence / Wide-Node Particle3** | 是 | 固定预算 Particle3 场景下存在膜/体元高连接度节点（`mStep.incidencePrimal`, `mStep.hasWideNodes`） | `AvbdLocalWork`、`AvbdWideNomination`、`mColorTasks`（`UnifiedPrimalState`/`Flow`） | `IncidenceHistoryStage` → `dispatchCoarseMembrane` → `dispatchUnifiedPrimal` / `dispatchReadyWave` / `solveIncidencePrimal`（`DyAvbdDynamics.cpp:1438`） | 与路径 3 共用单次发布边界 | `mLocalDomainFailed` 原子置位，不发布 | `avbd.volume`（`visual-showcase`, `rigid-squeeze`）, `avbd.surface` |
| 5 | **CPU Sheet 特化快路径** | 是 | `SurfaceDispatch.inl:6` `compileSheetProgram()`：`localBudget==4`、无 attachment、单材质平坦网格、零弹性/弯曲/线性阻尼、启用 OGC 自碰撞、1 次碰撞子步、仅与静态/运动学球体或平面接触 | `mSheetPrograms`（`AvbdSurfaceProgram`），共享 `surface/SurfacePrimal.cuh` + `SurfaceOgc.cuh` | 按表面逐片运行 4 轮多尺度支持（2/4/8/2）+ OGC 自接触；若场景全为 Sheet 且未设 `PHYSX_AVBD_COMMON_STEP` 则清 `mStep.commonProgram=false`（L216） | 每片独立发布至 Surface 缓冲，可与刚体/Chainmail 共存 | 任一表面不满足准入则退回通用 Particle3 路径（不静默降级约束） | `SnippetDeformableSurfaceAVBD`（`rotating-sphere`, `rotating-sphere-coexist`） |
| 6 | **Host+CUDA Hybrid 刚体** | 条件启用 | CPU AVBD 场景 + 提供有效 `cudaContextManager` + 未设 `eENABLE_GPU_DYNAMICS`；`canDispatchCudaContacts()`（`DyAvbdDynamics.cpp:5966`）：4 轮纯动态正摩擦刚体接触、无锁轴/运动学/关节/RC/Particle3 | `AvbdCudaPrediction`（`DyAvbdCudaPrediction.cpp`）+ `DyAvbdCudaContactTopology.h`（双缓冲设备历史 + Host 镜像） | Host 分段并行收集 NP → 增量 16B diff 上传 → 单 CUDA stream 4 轮 primal/dual + 32-sweep 速度 KKT → DtoH 回读 → Host 发布与休眠 | 设备双缓冲历史 + Host 镜像用于回切 CPU | 不满足整程序准入或提交失败自动回落 CPU 求解并保留上帧历史 | `tools/run_avbd_cuda_scene_probe.py` |
| 7 | **Native CUDA 全管线** | 是（GPU 场景） | `PxSolverType::eAVBD` + `PxBroadPhaseType::eGPU` + `eENABLE_GPU_DYNAMICS` + `cudaContextManager`；路由至 `PxgAvbdDynamicsContext` + `PxgAvbdCudaSolverCore` | `PxgAvbdCudaSolverCore` 设备驻留缓冲（`mEdgeWarmData`, `mPairs`, `mGeneralJoints`, `SurfaceProgram`） | `avbdGpuPreIntegrationAllLaunch` → `avbdGpuBuildContactsLaunch` → `avbdGpuGraphAndColorCoopLaunch` → Rigid / Joint Mode A/B/C / Featherstone / Surface / Volume 协作求解 → `avbdGpuVelocitySolveCoopLaunch` → `avbdGpuIntegrateCoreParallelLaunch` | 设备常驻 `mEdgeWarmData` 与关节历史；支持普通 fetch 与 Direct GPU API；无消费者时跳过 Host 接触流回传 | PBD 粒子、多片/多体软-软、深埋初始重叠由设备状态位触发 fail-closed 零漂移回滚 | `avbd_gpu_full_pipeline_probe`, `avbd_gpu_joint_probe`, `avbd_gpu_volume_step_probe`, `avbd_gpu_soft_rigid_probe` |
| 8 | **Embedded AVBD（PGS/TGS 子步内嵌）** | Opt-in（`eFORCE_AVBD_SOLVER`） | CPU/GPU PGS 或 TGS 场景中含 `PxConstraintFlag::eFORCE_AVBD_SOLVER` 或 `PxMaximalArticulationFlag::eFORCE_AVBD_SOLVER` | CPU：`AvbdEmbeddedIslandBlock`（`DyAvbdEmbeddedBlock.cpp`）；GPU：`PxgAvbdCudaSolverCore` Embedded 缓冲 + `avbdEmbedded.cuh` | 宿主 PGS/TGS 子步循环内调用 `refreshJoint` → `solveBodyPrimal` → `updateDuals`，随后速度迭代步收敛，不修改上游 PGS/TGS kernel | 独立于 Full AVBD 的 embedded 历史与 writeback；速度直接汇入宿主速度池 | 不支持的组合按原 PGS/TGS 处理或报错 | `avbd_hybrid_island_probe`（26 项）, `avbd_maximal_articulation_probe`（40 项）, `SnippetArticulationCoupling` |
| 9 | **Featherstone RC 默认耦合** | 是（可用 `=0` 关闭） | CPU/GPU AVBD 场景中存在 `PxArticulationReducedCoordinate`（除非 `PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE=0`） | CPU：`DyAvbdFeatherstoneCoupling.inl` + `mFeatherstoneTreeOmega` / `mFeatherstoneSelfLoopRows`；GPU：`avbdFeatherstone.cuh` | 原生 Featherstone 推进树内部驱动/限位/mimic/tendon；AVBD 负责外部接触/关节有效质量代理 + ADMM 耦合；GPU 同树球铰闭环走 warp reduced-coordinate Schur（`prepareLoopResponse` + `selfLoops`） | 同步写回 Featherstone 内部速度与链接位姿；GPU 图缓存 key 含 `hasSelfJoints` | 环境变量 `=0` 保留 4 条插入路径拒绝门禁；非有限速度显式报错拒绝 | `avbd_gpu_articulation_probe`（13 项 + 600f）, `avbd_gpu_featherstone_poc_probe`, `avbd_cpu_featherstone_poc_probe`, `SnippetArticulationCoupling` |
| 10 | **实验 Common / Bounded / Patch 执行器** | 否（仅环境变量 opt-in） | `PHYSX_AVBD_COMMON_STEP` 非空（`bounded` / `patch` / `budget` / 其他），且非 Particle3 场景；`commonCapability()` 校验纯 Rigid6、无恢复系数、无负 restDistance | `mCommonPublication`、`mBoundedResponse`、`StepState::commonOffsets/Blocks/Constant` | `compileCommonProgram` → `beginBoundedCommon` / `dispatchBoundedWave` / `completeBoundedCommon` 或 `solveCommonCandidate` → `resumeCommonPublication` | 复用主 `mBodies`/`mJointStates` 发布，仅写回成功收敛步 | 任一能力不满足或线性/非线性残差拒绝即报错返回，不发布 | `avbd_common_program_probe`, `avbd_common_program_scene_probe`, `avbd_bounded_response_probe`, `avbd_local_response_probe` |

---

## 4. 源码体量、关键符号锚点与依赖分类

### 4.1 代码体量热点

- **CPU AVBD（`C/`）**：115 个文件，共 **43,352 行**。前 7 大文件占总量 48%：
  1. `DyAvbdDynamics.cpp`：8,044 行（总协调器、`advancePrimal` L6670–7360、`finishStep` L7361–7768、`solveIncidencePrimal` L1438–2226）
  2. `DyAvbdSolve.cpp`：4,855 行（含 Common/Bounded/Patch 执行器 L1108–2020 + 通用 primal/dual/velocity 求解）
  3. `DyAvbdEmbeddedBlock.cpp`：2,015 行
  4. `DyAvbdJointPrep.cpp`：1,713 行（3 份重复的逐关节编译逻辑）
  5. `DyAvbdContactPrep.cpp`：1,164 行
  6. `DyAvbdFeatherstoneCoupling.inl`：1,138 行
  7. `DyAvbdDynamics.h`：1,120 行（`StepState` L989–1100 混杂 110+ 个跨阶段/诊断字段）
  8. `DyAvbdIslandSolve.inl`：1,039 行
- **GPU AVBD（`G/`）**：15 个文件，共 **18,786 行**。核心文件：`avbdSolver.cu`（5,119）、`avbdEmbedded.cuh`（2,496）、`PxgAvbdCudaSolverCore.cpp`（2,238）、`avbdNativeJoint.cuh`（2,156）、`avbdGeneralJoint.cuh`（2,003）、`avbdFeatherstone.cuh`（1,691）、`avbdSoftRigid.cuh`（700）、`avbdVolumeRows.cuh`（657）、`PxgAvbdSurfaceProgram.h`（448）。

### 4.2 关键头文件依赖分类（严禁按文件名批量删除）

通过全仓 `git ls-files physx/source tools` 精确扫描 `#include` 依赖，结果如下：

| 分类 | 头文件 | 实际引用者 | R1–R8 处置策略 |
| --- | --- | --- | --- |
| **生产核心数学（必须保留共享）** | `DyAvbdCoulombNcp.h`, `DyAvbdLinearResponse.h`, `DyAvbdMixedKkt.h`, `DyAvbdSparseSymmetric.h`, `DyAvbdCurvatureMetric.h`, `DyAvbdSupportedDual.h`, `DyAvbdJointPairResponse.h`, `DyAvbdNonlinearBlock.h`, `DyAvbdNonlinearGroup.h`, `DyAvbdLocalWork.h`, `DyAvbdOgc*.h`, `DyAvbdElasticFrame*.h`, `DyAvbdPointResponse.*`, `DyAvbdRigidLoop.*`, `DyAvbdRow*.h`, `Unified*.h` | 被 `DyKernelTable.cpp/h`、`DyAvbdDynamics.cpp`、`DyAvbdSolve.cpp`、`avbdNativeJoint.cuh`（GPU 复用 `DyAvbdSupportedDual.h` / `DyAvbdJointPairResponse.h`）等生产核心直接依赖 | **保留为核心数学算子**，供生产与研究执行器共用，不复制、不删除 |
| **被生产/研究双引用的数据结构** | `DyAvbdCommonProgram.h`, `DyAvbdLocalResponse.h`, `DyAvbdLocalCorrection.h`, `DyAvbdLocalAcceleration.h`, `DyAvbdNormalBounds.h`, `DyAvbdNormalCone.h`, `DyAvbdCoupledDomain.h` | `DyAvbdCommonProgram.h` 被 `DyAvbdCurvatureMetric.h`、`DyAvbdForceExchange.h`、`DyAvbdLocalResponse.h` 等 9 个内部头引用；`DyAvbdLocalResponse.h` 被 `DyKernelTable.cpp` 直接注册 | **R1 逐符号剥离**：先分离被生产核复用的轻量数学/结构，再隔离纯实验求解器 |
| **仅研究执行器 + 探针依赖** | `DyAvbdBoundedResponse.h`, `DyAvbdCommonResidual.h`, `DyAvbdCommonResponse.h`, `DyAvbdRowWorkingSet.h` | 仅被 `DyAvbdDynamics.cpp` / `DyAvbdSolve.cpp` 中的 `PHYSX_AVBD_COMMON_STEP` 分支、`DyKernelTable.cpp`（`AVBD_BOUNDED_*`）以及 `tools/avbd_*_probe.cpp` 引用 | **R1 抽离至独立研究执行器适配器**，从默认生产 `StepState` 与 `advancePrimal()` 主干解耦；保留现有 probe 兼容 |
| **零引用候选（`UNKNOWN` → 待复核清理）** | `C/DyAvbdNormalPatch.h`（46 行） | `git grep DyAvbdNormalPatch` 在全仓 **0 命中**（生产 0、工具 0） | R0 不删除；R1/R8 确认无外部脚本/宏引用后单独提交清理 |

### 4.3 `PHYSX_AVBD_*` 环境变量全量清单（25 个）

| 类别 | 环境变量 | 所在源文件 |
| --- | --- | --- |
| **生产特性开关 / 兼容性** | `PHYSX_AVBD_EXPERIMENTAL_FEATHERSTONE` | `DyAvbdDynamics.h`, `DyAvbdFeatherstoneCoupling.inl`, `PxgAvbdDynamicsContext.cpp` |
| **执行调优 / ISA 选择** | `PHYSX_AVBD_CPU_ISA`, `PHYSX_AVBD_LOCAL_ITERATIONS` | `DyKernelTable.cpp`, `DyAvbdDynamics.cpp` |
| **研究模式选择器（R1 隔离重点）** | `PHYSX_AVBD_COMMON_STEP` | `DyAvbdDynamics.cpp`, `DyAvbdSolve.cpp`, `SurfaceDispatch.inl` |
| **研究捕获与失败转储** | `PHYSX_AVBD_COMMON_CAPTURE`, `..._CLOSING`, `..._CONTACTS`, `..._LOAD`, `..._SOLVE`, `..._FAILED_CANDIDATE`, `..._FAILED_NCP`, `..._FAILED_NP` | `DyAvbdSolve.cpp`, `DyAvbdContactPrep.cpp`, `DyAvbdCommonResponse.h` |
| **性能/诊断统计（R8 收敛重点）** | `PHYSX_AVBD_BOUNDED_PROFILE`, `PHYSX_AVBD_COMMON_STATS`, `PHYSX_AVBD_CUDA_HOST_PROFILE`, `PHYSX_AVBD_CUDA_STATS`, `PHYSX_AVBD_GROUP_TRACE`, `PHYSX_AVBD_LOCAL_PROFILE`, `PHYSX_AVBD_LOCAL_TIMELINE`, `PHYSX_AVBD_MATERIAL_STATS`, `PHYSX_AVBD_MOMENTUM_TRACE`, `PHYSX_AVBD_SCHEDULE_STATS`, `PHYSX_AVBD_STEP_PROFILE`, `PHYSX_AVBD_SURFACE_STATS`, `PHYSX_AVBD_VOLUME_STATS` | `DyAvbdDynamics.cpp`, `DyAvbdSolve.cpp`, `DyAvbdCudaPrediction.cpp`, `DyKernelTable.cpp`, `PxgAvbdSurfaceProgram.h` |

> **热路径问题**：`DyAvbdSolve.cpp`、`DyAvbdContactPrep.cpp`、`DyAvbdDynamics.cpp` 中多处在每步甚至每次迭代/失败路径重复调用 `std::getenv("PHYSX_AVBD_*")`，适合在 R8 统一收敛到 step-start 解析的类型化配置结构（同时保持运行时环境变量可动态切换的测试语义）。

---

## 5. 核心重复实现与真实语义差异清单（R1–R8 依据）

### 5.1 R1：`mStep.commonProgram` 语义过载

`DyAvbdDynamics.cpp:6104` 将生产 Particle3 与研究模式混入同一布尔值：
```cpp
mStep.commonProgram = nativeParticles || program != NULL;
mStep.boundedCommon = !nativeParticles && program && std::strcmp(program, "bounded") == 0;
```
导致后续 4 个文件必须靠 `!mStep.commonProgram || mStep.localBudget` 等组合推断真实意图：
- `DyAvbdJointPrep.cpp` L718/1033/1263/1307/1654：5 处通过 `(!mStep.commonProgram || mStep.localBudget)` 判定是否在驱动行清零 `lambda`（即：仅在研究模式 `commonProgram && !localBudget` 保留驱动 `lambda`）。
- `DyAvbdSolve.cpp` L4481/4597/4611/4724：用 `!mStep.commonProgram` 跳过刚体 `prepareImpactMaterial`（实际上原生 Particle3 也依赖此分支）。
- `SurfaceDispatch.inl` L214–216：全 Sheet 接管且未设环境变量时回写 `mStep.commonProgram = false`。
- **R1 解法**：显式拆分为 `ExecutionPolicy`（生产刚体 / 生产固定预算 Particle3 / 生产 Sheet）与 `ResearchExecutorMode`（`None` / `Common` / `Patch` / `Bounded`），消除布尔交叉推断。

### 5.2 R2：`DyAvbdJointPrep.cpp` 三入口逐项差异表（首批最高价值重构）

三个函数各自复制了约 **145 行**完全同构的 `solverPrep` → finite-spring → 3-row orthogonal `pointLock` → `AvbdRow` 转换 → `integratedAngular` → 符号翻转限幅 → `eSPRING` 驱动参数 → `rho` 选择逻辑，但在以下细节存在真实差异：

| 维度 | `refreshJointRows()` (L379) | `refreshJointRange()` (L803) | `refreshSingleJointInPlace()` (L1109) |
| --- | --- | --- | --- |
| 调用场景 | 串行重建 / `beginStep` / 并行失败回退 | 大场景并行区间（`mJoints >= 128`, `workers > 1`） | 小岛任务内联原位刷新（`solveSmallIsland`） |
| `elasticFramePrep` / `multiBody` | 支持 | 在 `beginParallelJointRefresh` 准入即拒绝 | 不检查（依赖小岛准入排除） |
| `beginStep` 状态初始化（`passiveLock`, `hasGroundedJoint`, `finiteSprings` `integratedC0`） | 支持 | 支持（用原子 `mJointHasGrounded`） | **无**（固定 `!beginStep`） |
| `pointRowRetired` 快路径 | 支持（L486） | 支持（L827） | **缺失**（总是调 `solverPrep`） |
| `fusedDualDirty` 前置同步 | 函数头全局 `writeJointDualState()` | 逐关节内联 `if (syncPrevDual)` 写回 `state.lambda/rho` | 无（小岛自管 dual 写回） |
| 行数变化处理（`newNbRows != oldNbRows`） | 原地追加 `mRows.pushBack`，置 `topologyChanged=true` | 置原子 `mJointTopologyChanged=1` 跳过该关节，交 `finishParallelJointRefresh` 回退串行 | 直接 `return false`，触发 `isl.topologyFailIter` → `finishFallbackSmallIslands()` |
| `fuseDual` | 无（由 `finishParallelJointRefresh` 补调） | 支持（末端直接 `applyDualRange`） | 无（由 `solveSmallIsland` 外层执行） |
| `invMassScale` | 传 `(1,1,1,1)`（注释明示 CPU AVBD 当前不支持） | 同左 | 同左 |

**R2 结论**：提取纯计算核心 `compileJointRows(const JointCompileInput&, JointCompileOutput&)` 后，三入口只需各自持有轻量写入器（append / fixed-slot / in-place），所有物理行解释规则收敛到唯一权威实现；**先写三入口 differential probe 固化上述差异后再替换**。

### 5.3 R3：`StepState` 所有权混杂与大小岛恢复路径差异

1. **`StepState`（`DyAvbdDynamics.h:989–1100`）** 约 110 个字段把 5 种生命周期揉在同一结构中：
   - **Frame / Phase 控制**：`continuation`, `iteration`, `iterPhase`, `jointRefreshPhase`, `finishPhase`, `sweepPrepared`, `npLifetime`, `lostTouchLifetime`；
   - **Execution Plan 派生**：`localBudget`, `hasParticleBlocks`, `useJointChebyshev`, `featherstoneCoupling`, `smallIslandsActive`, `sheetOnly`, `topologyCacheHit`；
   - **Task / Fan-in 游标**：`npPackCursor`, `hostCursor`, `smallIslandCursor`, `jointRefreshCursor`, `dualJointCursor`, `finishJointCursor`, `finishBodyCursor`；
   - **研究路径私有状态**：`commonProgram`, `boundedCommon`, `commonOffsets/Blocks/Constant`, `commonComponent`, `commonClosed`；
   - **可选 Profiler/Diagnostics**：`jobTicks[32]`, `prepareTicks[8]`, `localShape[17][3]`, `localWaveTaskTicks[128]`, `hotItems[128]`, `localTrace[128][4]` 等（每步均留在主结构中）。
2. **`solveSmallIsland()`（L545）vs `finishFallbackSmallIslands()`（L756）真实差异**：
   - 恢复分支（`finishFallbackSmallIslands`）在 `iter == isl.topologyFailIter` 之前先执行一次 `refreshJointRows(false)`（L765），进入循环后在 `iter == isl.topologyFailIter` 再次执行 `refreshJointRows(false)`（L806）——首轮重复刷新；
   - 恢复分支完全省略了 Chebyshev 加速和 2-sweep 收敛早退检查；
   - 恢复分支仍需保留 `mStep.rowProgramValid` 与已提交的 `completedSweeps` 语义，R3 需先明确恢复策略并用显式 policy 复用同一单轮迭代算子。

### 5.4 R4–R8 关键审计要点

- **R4（Embedded vs Full）**：`DyAvbdEmbeddedBlock.cpp`（2,015 行）的 `refreshJoint`（L332）/ `solveBodyPrimal`（L794）/ `updateDuals`（L963）与 `avbdEmbedded.cuh`（2,496 行）的 `embedRefreshJoint`（L221）/ `embedSolveBodyPrimal`（L796）/ `embedUpdateJointDual`（L1027）独立维护了与 Full AVBD 高度相似的 6×6 局部求解与关节行编译，但宿主时序（PGS/TGS 子步 `subDt` vs Full `dt`、外部冲量映射、无独立积分）必须留在 Host Adapter 中隔离。
- **R5（GPU Host 与 `slang-gpu` 对照）**：`PxgAvbdCudaSolverCore.cpp`（2,238 行）单文件同时承担显存分配、PhysX 描述符适配、Mode A/B/C 与 RC/Surface/Volume 调度、CUDA Graph 缓存与 Embedded 适配。对照 `slang-gpu@f7d89b9`：
  - `slang-gpu` 采用多 WG 拆分 + 间接调度 + 指针间接参数，且 **Mode B 显式路由至 Mode C**，尚未同步 `main@f2458bb` 的 warp RC Schur 闭环投影（12-lock batching + self-contact）。
  - R5 将在 `main` 侧切分 Resource / Plan / Dispatch 边界，绝不降级 CUDA 协作启动或 Mode B，并为未来 Slang 后端预留清晰的 Capability/Plan 接口。
  - 旧 Host+CUDA Hybrid（`DyAvbdCudaPrediction.cpp`，688 行）目前仍服务于 CPU 场景 + `cudaContextManager` + `!eENABLE_GPU_DYNAMICS` 的 `run_avbd_cuda_scene_probe.py`，R5 仅审计并明晰其范围，不擅自删除。
- **R6（Surface / Particle3 / OGC）**：`SurfaceDispatch.inl` 的 `compileSheetProgram()` 准入条件分散在 80 行嵌套 `if` 中（单材质、零阻尼、仅球/平面、无动态刚体、启用 OGC）；`solveIncidencePrimal()`（`DyAvbdDynamics.cpp:1438–2226`，约 788 行）混合了 packet 准备、材料装配、局部求解与提交，需在保留完整 OGC 读集与零穿透合同前提下拆清职责。
- **R7（Featherstone RC 耦合）**：确认 `DyAvbdFeatherstoneCoupling.inl:680–685` 中 `findArticIndex()` 对未命中指针静默返回 `0u`（错误别名为第 0 棵 articulation），且 `stepFeatherstoneCoupling()` 每次调用均构造局部 `PxArray<LinkRecord>` 堆缓冲。需在独立提交中改为稳定 tree 映射 + 未命中显式错误 + 可复用 scratch。
- **R8（缓存签名与配置）**：`tryReuseCompiledTopology()`（`DyAvbdIslandSolve.inl:847`）与 `saveCompiledTopology()`（L959）分别手写签名构造，易因漏改字段导致缓存失效不全；25 个 `PHYSX_AVBD_*` 环境变量散落 8 个文件，热路径多次 `getenv`。

---

## 6. 阶段执行计划与风险登记

按指引第 2 节依赖顺序分阶段小步提交（每次提交仅改单一机制，独立回归验证）：

| 阶段 | 优先级 | 目标与独立提交切分 | 关键风险与防护 | 必跑验收 |
| --- | --- | --- | --- | --- |
| **R0** | P0 | 基线固化 + `docs/refactor-audit.md`（本提交） | 仅文档，0 代码风险 | 已完成（见第 2 节） |
| **R1** | P0 | ① 引入显式 `ExecutionPolicy` + `ResearchMode` 拆分 `mStep.commonProgram`；② 抽离 Common/Bounded/Patch 研究执行器至独立单元（保留旧 env 兼容映射与探针）；③ 核验并清理零引用 `DyAvbdNormalPatch.h` | 误伤原生 Particle3（同样走 `localBudget=4`）或破坏 `avbd_common_program_probe` / `avbd_bounded_response_probe` → 先验证所有 `mStep.commonProgram` 站点的双向映射 | CPU 16/16 CTest + 104 Python 单测 + Common/Bounded 探针 |
| **R2** | P0 | ① 新增三入口 joint differential probe；② 提取共享 `compileJointRows()` 核心，收敛 `refreshJointRows` / `refreshJointRange` / `refreshSingleJointInPlace`；③ 收敛 dual 同步与 writeback 重复代码 | 误改小岛原位行变化回退或驱动 `lambda` 语义 → 先用 differential probe 锁定全 64 lock mask、驱动、软硬限位、断裂与行数突变 | 三入口 differential probe + CPU 16/16 CTest + Chainmail/Scissor + `jointMixed1024`/`jointAxial1024` 1/4/8w 基线对照 |
| **R3** | P0 | ① 抽取小岛/恢复共享单轮 `IterationOps` 并显式化恢复 policy；② 拆分 `StepState`（Frame / Cache / Plan / Scratch / Diagnostics）与阶段状态机，收紧 `npLifetime`/continuation 所有权 | 破坏小岛无全局同步并行扩展性或引入 `npLifetime` 提前释放竞态 → 新增 0/1/多 worker 生命周期与拓扑恢复 probe + 48 岛/Chainmail 扩展性检查 | 生命周期 probe + CPU 16/16 CTest + 独立岛/Chainmail 配对检查 |
| **R4** | P1 | 梳理并抽离 Full/Embedded 共享局部关节/6×6 数学算子（CPU + CUDA 各自语言内共享，保留宿主子步适配器） | 混入 Full AVBD 积分或改变 PGS/TGS 默认行为 → 先建数学差异表 + 局部输入 differential test | `avbd_hybrid_island_probe`（26 项）+ `avbd_maximal_articulation_probe`（40 项）+ `SnippetArticulationCoupling` 6×2 |
| **R5** | P1 | 拆分 `PxgAvbdCudaSolverCore` 的 Resource / Plan / Dispatch / Publish 边界，沉淀 `slang-gpu` 对接能力契约表 | 引入多余设备拷贝或破坏 CUDA Graph key / 协作启动性能 → 确认 `deviceExecuted`/`sdkStep`/`deviceWriteback` + GPU 栈性能非劣 | GPU full 11/11 + RC 13/13 + 600f lift + joint 67/67 + soft-rigid 8/8 + `compute-sanitizer` |
| **R6** | P1 | 集中管理 `compileSheetProgram()` 能力判定；拆分 `solveIncidencePrimal()` 阶段并提取共享 Surface 材料/几何合同 | 误放宽 OGC 几何读集或加剧 `rotating-sphere` stretch → 保留原门禁并对照基线 `rotating-sphere` 指标 | CPU/GPU surface + volume + `avbd_ogc_certificate_probe` + `avbd_ogc_tests` |
| **R7** | P1 | 独立 Featherstone RC 耦合状态与可复用 scratch；修复 `findArticIndex` 静默回落 `0u`（独立提交+测试） | 改动耦合几何/惯性采样时刻 → 严格保序并用 120f/600f lift 与 6-bay 回归 | CPU/GPU Featherstone probe + RC suite + 600f lift + `SnippetArticulationCoupling` |
| **R8** | P2 | 单一 topology signature 构造器、集中化类型化 `PHYSX_AVBD_*` 配置、剥离可选诊断数组与错误状态统一 | 破坏热测试动态修改环境变量语义或静默缓存错命中 → 新增 cache-hit vs cache-off 对照测试 | 全量 CPU + CUDA 回归 |
| **R9** | P0 | 补齐 L3 双基线配对性能验收、产出 `docs/refactor-status.md`、`docs/refactor-validation.md` 并同步 `AVBD_ARCHITECTURE.md` / `ROADMAP.md` | 不得在证据不足时宣称 L3 PASS | 按指引第 12–13 节完整交付 |

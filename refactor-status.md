# PhysX_AVBD 架构收敛与重构状态（R0–R9）

> 工作分支：`refactor/avbd-convergence`（基线起点：`main@ed64063f`；未合并或推送至 `main` / `slang-gpu`）
> 只读跨平台对照：`D:\projects\PhysX_AVBD_4`（`slang-gpu@f7d89b9`，未改动）
> 最后更新：2026-12-28

---

## 1. R0–R9 逐阶段执行与提交总表

| 阶段 | 状态 | Commit SHA | 核心变更与消除的真实重复 | 源文件与新增测试 | 未完成 / 遗留项 |
| --- | :---: | --- | --- | --- | --- |
| **R0** | **DONE** | `fdf31f8a` | 固化静态 CPU Checked 与 Native CUDA Checked 双隔离基线（含 SHA-256）、登记 10 条生产/实验执行路径所有权与已知失败（`rotating-sphere`），未改动求解路由 | `refactor-audit.md` | 正式 6-pair L3 性能 anchor 仍为 HOLD |
| **R1** | **DONE** | `a35f948d` | 拆分 `StepState::commonProgram` 为显式 `StepContract`（`eCONTRACT_RIGID` / `eCONTRACT_COMMON`）与 `ResearchMode`（`eRESEARCH_NONE`..`eRESEARCH_COMMON_BOUNDED`）；将 `mCommonPublication`、`mBoundedResponse` 与 12 个实验字段移入懒分配 `AvbdResearchCommonState`；解除 `DyAvbdDynamics.cpp` 对 `DyAvbdBoundedResponse.h` 的耦合 | `DyAvbdDynamics.h`, `DyAvbdDynamics.cpp`, `DyAvbdSolve.cpp`, `DyAvbdContactPrep.cpp`, `surface/SurfaceDispatch.inl` | 无 |
| **R1-b** | **DONE** | `e9995a1f` | 清理 0 引用的孤立头文件 `DyAvbdNormalPatch.h` | 删除 `DyAvbdNormalPatch.h` | 无 |
| **R2** | **DONE** | `0ab30e0b` | 抽取权威单源关节编译/对偶同步/写回头文件 `DyAvbdJointCompile.h`（`avbdCompileStandardJointRows<RowWriter>`、`AvbdSerialJointRowWriter`、`AvbdInPlaceJointRowWriter`、`avbdSyncJointDualState`、`avbdComputeAndApplyJointWriteback`），消除串行/并行/小岛 3 份重复编译代码、2 份 writeback、4 处 dual sync（`DyAvbdJointPrep.cpp` 净减 708 行）；先建 13 项三路差分探针后重构 | `DyAvbdJointCompile.h`, `DyAvbdJointPrep.cpp`, `DyAvbdIslandSolve.inl`, `LowLevelDynamics.cmake`, `tools/avbd_joint_compile_diff_probe.cpp`, `tools/run_avbd_joint_compile_diff_probe.py` | 无 |
| **R3-a** | **DONE** | `e8665c12` | 抽取大小岛与回退路径共享迭代算子 `DyAvbdIterationOps.h`（Chebyshev omega/步进、NP 接触闭合统计与收敛判据）；在 `DyAvbdIslandSolve.inl` 拆分 `runSmallIslandPrimalSweep` / `runSmallIslandDualSweep` / `checkSmallIslandConvergence`；**修复 `finishFallbackSmallIslands()` 重复首轮 `refreshJointRows` 以及漏写 `pLin`/`qLin`/`completedSweeps`/收敛早退的真实 bug**；新增 5 项生命周期探针 | `DyAvbdIterationOps.h`, `DyAvbdDynamics.h`, `DyAvbdDynamics.cpp`, `DyAvbdIslandSolve.inl`, `LowLevelDynamics.cmake`, `tools/avbd_step_lifecycle_probe.cpp`, `tools/run_avbd_step_lifecycle_probe.py` | 无 |
| **R3-b** | **DONE** | `e17fe191` | 将裸整数 `jointRefreshPhase`/`iterPhase`/`finishPhase` 替换为强类型枚举 `JointRefreshPhase`/`IterPhase`/`FinishPhase` 与 `StepStageStatus`；拆分 `advancePrimal()` 为 `advanceStepPreparation()`、`prepareIterationSweep()`、`advancePostPrimalIteration()`；集中 `releaseNpLifetime()`/`releaseLostTouchLifetime()` | `DyAvbdDynamics.h`, `DyAvbdDynamics.cpp` | 无 |
| **R4** | **DONE** | `b467178d` | 将 `avbdFiniteSpringResidual`、`avbdRotationChartGradient` 标记 `PX_CUDA_CALLABLE`，在 `DyAvbdRigidMetric.h` 统一 CPU/CUDA 共享算子 `avbdBoundedRowEnergyT<T>`、`avbdBoundedRowForceAndStiffness<T>`、`avbdEndpointRowMobility`、`avbdApplyLockFlagsToVel`、`avbdUpdateHardRowDual`；抽离 `DyAvbdJointMath.h`（`avbdIsPointLock1DRows`、`avbdSolveCholesky6Double`）；接入 Full CPU、Embedded CPU、CUDA Mode C 与 CUDA Embedded；新增 5 组数学差分单测 | `DyAvbdRigidMetric.h`, `DyAvbdJointMath.h`, `DyAvbdContactPotential.h`, `DyAvbdJointCompile.h`, `DyAvbdSolve.cpp`, `DyAvbdEmbeddedBlock.cpp`, `avbdGeneralJoint.cuh`, `avbdEmbedded.cuh`, `LowLevelDynamics.cmake`, `tools/avbd_embedded_math_diff_probe.cpp`, `tools/run_avbd_embedded_math_diff_probe.py` | 无 |
| **R5** | **DONE** | `e449843f` | 在 `PxgAvbdCudaSolverCore` 引入显式 `GpuRoute`（`eGPU_ROUTE_RIGID_ONLY` / `eGPU_ROUTE_NATIVE_JOINTS_ABC` / `eGPU_ROUTE_FEATHERSTONE_RC`）与 `GpuStepPlan`；分离资源生命周期函数（`prepareArticulationBinding`、Full/Embedded 共用 `bindGeneralJointDeviceBuffers`、`ensureNativeJointDeviceBuffers`、`uploadTruePartitionBatchOffsets`）与 6 个阶段分发函数（与 `slang-gpu` multi-WG 挂钩边界一一对应）；零改动 CUDA 协作 kernel、Mode B Schur 与 CUDA Graph 捕获；审计并保留 `DyAvbdCudaPrediction`（CPU-NP 混合路径） | `PxgAvbdCudaSolverCore.h`, `PxgAvbdCudaSolverCore.cpp` | `slang-gpu` 合并留待独立 PR |
| **R6** | **DONE** | `b99b77f2` | 在 `surface/SurfaceDispatch.inl` 提取类型化 `AvbdSheetAdmissionReason`、`avbdEvaluateSheetAdmission()`、`avbdEnsureBakedSheetProgram()`、`avbdCompileSheetRigidContacts()`（保持全部原有准入与 fail-closed 检查不变）；在 `DyAvbdDynamics.cpp::solveIncidencePrimal()` 消除 3 处静态顶点平面包含重复、2 处 3×3 平面约束 Newton 求解/步长裁剪重复，并抽离 `avbdEvalStagedHingeCandidateEnergy`、`avbdAdmitStagedMembraneTrianglePath` 与 `solveIncidenceUnstagedFallback()` | `surface/SurfaceDispatch.inl`, `DyAvbdDynamics.h`, `DyAvbdDynamics.cpp` | `rotating-sphere` 基线 FAIL 留待独立物理研究 |
| **R7** | **DONE** | `7d99683e` | **修复 `DyAvbdFeatherstoneCoupling.inl` 中线性 `findArticIndex()` 找不到 articulation 时静默返回 `0u`（错误映射到树 0）的缺陷**，改为 `PxHashMap` O(1) `findFeatherstoneArticIndex()` 并在缺失时 fail-closed；将每 sweep/每帧堆分配的 `LinkRecord`/`TreeStats`/掩码/写回数组移入复用 `AvbdFeatherstoneCouplingScratch`；将 400 行 `stepFeatherstoneCoupling()` 拆为 5 个阶段函数并消除 3 处重复的内部约束+自环扫掠循环 | `DyAvbdDynamics.h`, `DyAvbdFeatherstoneCoupling.inl` | GPU `avbdFeatherstone.cuh` 保持不变 |
| **R8** | **DONE** | `99bdc836` | 在 `DyAvbdIslandSolve.inl` 统一拓扑缓存资格判定与 4 个位打包签名函数（消除 check/save 双份副本漂移风险），新增诊断开关 `PHYSX_AVBD_DISABLE_TOPOLOGY_CACHE=1` 校验缓存等价性；将 `DyAvbdDynamics.cpp` 中 17 处分散 `std::getenv` 集中至每步一次的 `parseStepConfig()` -> `StepState::AvbdStepConfig`；将 `StepState` 中约 **10,496 B** 的 opt-in profiling 数组移入按需懒分配 `AvbdStepProfileScratch` | `DyAvbdIslandSolve.inl`, `DyAvbdDynamics.h`, `DyAvbdDynamics.cpp`, `DyAvbdSolve.cpp` | 无 |
| **R8-b** | **DONE** | `6c2adf7f` | **修复 R9 回归捕获的 `main@ed64063f` 既有死锁缺陷**：Hybrid CPU-NP + CUDA 路径在 `finishCudaContactPreparation()` 的 `if (error)` 拒绝出口只释放了 `mStep.continuation` 而遗漏 `releaseLostTouchLifetime()`，导致 `run_avbd_cuda_scene_probe.py` 的 `[AVBD_CUDA_RETRY]` 在 `fetchResults(true)` 永久死锁 | `DyAvbdDynamics.cpp` | 无 |
| **R9** | **DONE** | `fdcb26ad` | 完成 CPU/Hybrid/Native CUDA/Sanitizer 全量端到端回归，固化二进制 SHA-256，产出 `refactor-status.md`、`refactor-validation.md` 并如实更新 `docs/AVBD_ARCHITECTURE.md` | `refactor-status.md`, `refactor-validation.md`, `docs/AVBD_ARCHITECTURE.md` | 正式 6-pair L3 性能 A/B、Linux GCC 11 与 Slang 后端验证诚实标注 **HOLD** |
| **S1–S2** | **DONE** | `bde73e08` | **深度瘦身 Tier 1 + Tier 2**：移除 CPU 死声明/只写字段；移除 GPU 每帧未消费 DMA（`mConstraintsPerPartition`、`mArtiConstraintsPerPartition`）与孤立 kernel `AVBD_FEATHERSTONE_REFLOOR`；移除不可达的旧 GPU 极大坐标 RC 内关节路径（3 个 CUDA kernel + `eWORK_ARTIC_INTERNAL`/`eGEN_ROW_ARTIC_INTERNAL`/`ArtiHistory` + 宿主/设备缓冲），严格保留 `slang-gpu@f7d89b9` 结构体字节偏移 ABI | `DyAvbdDynamics.h/.cpp`, `PxgAvbdCudaSolverCore.h/.cpp`, `PxgKernelNames.h`, `avbdFeatherstone.cuh`, `avbdGeneralJoint.cuh`, `avbdSolver.cu`（净减 1,087 行） | 无 |
| **S3** | **DONE** | `4f901fc7` | **深度瘦身 Tier 3C（退场 Hybrid CPU-NP + CUDA Prediction）**：移除 `LowLevelDynamics` 内嵌 `nvcc --ptx` 编译流程与 `AvbdEmbedPtx.cmake`（使 `LowLevelDynamics` 回归纯 CPU），保留共享 `DyAvbdRigidPrediction.h` 与 `AvbdVelocityPair`，删除 9 个混合路径源/探针文件 | `DyAvbdDynamics.h/.cpp`, `DyAvbdContactPrep.cpp`, `DyAvbdSolve.cpp`, `DyAvbdInternal.h`, `DyAvbdRigidContactStep.h`, `DyKernelTable.h`, `LowLevelDynamics.cmake`（净减 2,875 行，删 9 文件） | 无 |
| **S4** | **DONE** | `c4cdcbd5` | **深度瘦身 Tier 3A（退场 Common/Bounded/LocalResponse 研究执行器）**：完整保留生产 `Particle3` 使用的 `PHYSX_AVBD_COMMON_STEP=budget`（`localBudget`/`eCONTRACT_COMMON`），对其余废弃值 fail-closed；移除 `AvbdResearchCommonState`、10 个研究 kernel ID、14 个研究头文件与 28 个研究探针 | `DyAvbdDynamics.h/.cpp`, `DyAvbdSolve.cpp`, `DyAvbdJointCompile.h`, `DyAvbdJointPrep.cpp`, `DyKernelTable.h/.cpp`, `LowLevelDynamics.cmake`（净减 6,792 行，删 42 文件） | 无 |
| **S5** | **DONE** | `cea70335`, `7b6dd3a0` | **深度瘦身 Tier 3B（退场 Rigid6/ElasticFrame/Tetrahedron 对比路径）**：将 `PxConstraint` / `PxConstraintDesc` / `PxPhysics` / `NpConstraint` / `Sc::Constraint*` / `Dy::Constraint` / `SnSerialization` 恢复至上游 PhysX 5 契约；保留 `Particle3` 生产四面体体积路径与刚体闭环求解器；迁移公共 PVD 辅助至 `SnippetAvbdPvd.h`；删除 7 个 `avbd/` 头文件、`SnippetJointSoftBody`、`SnippetJointSurface*` 与 46 个废弃对比探针/脚本；补齐 `DyAvbdNodalShell.h` 独立 `<initializer_list>` 头文件依赖 | 119 文件变更（净减 8,795 行，删 75 文件）+ `DyAvbdNodalShell.h`（+1 行） | 无 |
| **S6** | **DONE** | `e503235e` | 深度瘦身后全量双构建（CPU Static Checked + Native CUDA Checked，0 警告 0 错误）与端到端回归 + 2× `compute-sanitizer --tool memcheck`（0 errors），更新文档 | `refactor-status.md`, `refactor-validation.md`, `docs/AVBD_ARCHITECTURE.md` | L3 6-pair Release A/B、Linux GCC 11、`slang-gpu` 合并仍保持 **HOLD** |
| **C1–C3** | **DONE** | `8dfe9a20`, `57d09f56`, `bc42e0b4`, `0ec978d5` | **官方 PhysX 5 规范与对象生命周期治理（P0 + P1 + P2，全提交含 `-s` DCO Sign-off）**：消除 `PxMaximalArticulation` 场景先释放 UAF（动态 `getScene()`、补齐 `userData`/OOM 回滚/`PX_CHECK_AND_RETURN*` 与 CPU/GPU 反向析构测试）；修复 `PxgAvbdCudaSolverCore`/`SurfaceProgram` 幂等析构置空与 `PX_NOCOPY`；初始化 `AvbdDynamicsContext` 未初始化字段、`finishStep()` 防御性 `releaseNpLifetime()`、补齐所有独占资源类 `PX_NOCOPY`；移除 SDK 内 `std::string`/`std::atomic`/`<functional>`/重复 `<cstring>` 并统一 `UnifiedPrimal*` 至 `physx::Dy` + `PxArray`/`PxMutex`/`PX_ASSERT`（顺带修复 `dispatchUnifiedPrimal` >32 线程越界）；108 个 AVBD 自有 SDK 文件 100% 统一官方 25 行 NVIDIA BSD-3-Clause 许可头、`#ifndef` 宏守卫、`NULL`、`PxU32`/`PxU64` 与单一 CRLF/LF 行尾 | 30/30 回归全 PASS（`maximal_articulation_probe` 42/42 PASS）+ 3× `compute-sanitizer --tool memcheck`（rigid/joints、Featherstone RC、soft-rigid）均 `0 errors` | L3 6-pair Release A/B、Linux GCC 11、`slang-gpu` 合并仍保持 **HOLD** |

---

## 2. 发现的真实缺陷、语义差异与保留算法

### 2.1 重构过程中发现并修复的真实缺陷（3 项）

1. **小岛中途拓扑回退路径不一致（R3-a 修复，`e8665c12`）**：`finishFallbackSmallIslands()` 此前在 `iter == topologyFailIter` 首轮重复调用了 `refreshJointRows(false)`，且遗漏了回退轮次的 `pLin`/`qLin` 同步、`completedSweeps` 递增及 `contactJointClosure` 收敛检查。已统一复用共享迭代算子并用 12 岛中途解锁差分测试验证（相对串行参考 `maxDp=2.403e-6`）。
2. **Featherstone RC 耦合未知 articulation 静默映射为索引 0（R7 修复，`7d99683e`）**：原 `findArticIndex()` 线性查找失败时返回 `0u`，存在将未知 articulation 的冲量或自环静默作用到 0 号树的隐患。已替换为 `mFeatherstoneScratch.articMap` O(1) 查找并在缺失时记录 `eINVALID_OPERATION` + 置 `mLocalDomainFailed = 1` fail-closed。
3. **Hybrid CUDA 步拒绝路径泄漏 `lostTouchLifetime` 导致死锁（R8-b 修复，`6c2adf7f`）**：`main@ed64063f` 既有的 `finishCudaContactPreparation()` 在 `error != 0` 出口遗漏 `releaseLostTouchLifetime()`，致使 `run_avbd_cuda_scene_probe.py` 的 `[AVBD_CUDA_RETRY]` 在 `fetchResults(true)` 挂死。补齐后全套 Hybrid CUDA 探针在 <15 s 内 100% 通过。

### 2.2 发现的既有非确定性 / 基线限制（未掩盖、未放宽阈值）

- **`avbd_maximal_articulation_probe` 的 `gripper_soft_volume` 偶发波动**：在 R0–R8 完全未改动 `avbdVolumeRows.cuh` / `avbdSoftRigid.cuh` 的前提下，同一二进制连续 3 次运行出现 2/3 `40/40 PASS` 与 1/3 `status=10`（material + determinant fail-closed 拒绝），源于 GPU 软-刚双向挤压的浮点原子累加顺序差异。已在 `refactor-validation.md` 如实单列。
- **`rotating-sphere` 基线物理合同未达标（已知 FAIL）**：CPU 100f 与 CUDA 240f 仍超出严格 `1.80` stretch showcase 门槛（`status=FAIL reason=physical_contract`），重构前后无退化，未豁免或放宽阈值。

### 2.3 完整保留的核心算法与并行机制

- CPU 侧：独立小岛零屏障任务波（`IslandSolveStage`）、全局着色与 `AvbdColorTasks`、Wide-Node 归约、`HostCollectStage` + `NpContactPackStage`、静态拓扑缓存（现由单源签名防漂移）、SIMD 核（`DyKernelTable` SSE2/AVX256/NEON）、OGC 几何证书、Particle3 通用四轮（`PHYSX_AVBD_COMMON_STEP=budget`）与 `AvbdSurfaceProgram` Sheet 特化共存路径、`DyAvbdEmbeddedBlock`、CPU Featherstone ADMM + Rayleigh/secant 耦合；`LowLevelDynamics` 已回归 100% 纯 CPU 构建。
- GPU 侧：Native CUDA 全管线（`avbdSolver.cu` 协作发射、热冷拆分布局、Mode A 独立对、Mode B Schur 接触-关节网络、Mode C 通用双精度 6×6 Cholesky + LDF 着色、Embedded TGS/PGS 内嵌块、Featherstone RC 耦合 + 12-lock warp Schur + CUDA Graph `mFsLoopGraphExec` 捕获、单体积/单布料双向软-刚耦合及 Direct GPU API），已消除每帧未消费 partition DMA 与 4 个死 CUDA kernel，同时严格保持 `IterativeSolveDataAvbd` / `nativeJoint::Program` / `nativeJoint::GeneralJointRows` 的 `slang-gpu@f7d89b9` 字节偏移 ABI。
- 公共 API 与上游兼容性：深度瘦身 S5 移除了专用于旧 Rigid6 实验的 `PxConstraintShaderTable::{tetrahedronPrep, elasticFramePrep}`、`PxConstraint::{getNbActors, getActors, setActors}` 与四体 `PxPhysics::createConstraint`，将约束公共头恢复至标准上游 PhysX 5 契约；上游 PGS/TGS kernel **0 改动**。

---

## 3. `slang-gpu`（`f7d89b9`）合并接口对齐清单

为后续独立 PR 合并 `slang-gpu` 分支（参考 `D:\projects\PhysX_AVBD_4@f7d89b9`），R5 已在 `PxgAvbdCudaSolverCore` 中固定了与 Slang 多工作组（multi-WG）精确对齐的阶段边界：

| 边界 / 接口维度 | `refactor/avbd-convergence`（Native CUDA） | `slang-gpu@f7d89b9`（只读对照事实） | 后续合并 PR 必须核对项 |
| --- | --- | --- | --- |
| **宿主规划与资源生命周期** | `prepareArticulationBinding()`、`bindGeneralJointDeviceBuffers()`、`ensureNativeJointDeviceBuffers()`、`uploadTruePartitionBatchOffsets()`、`buildStepPlan()` | 共享同一 `PxgAvbdCudaSolverCore` 类；额外持有 `mAvbdIndirectArgs` 与 `mRigidGraphUsedMultiWg` | 合并时保持资源绑定单源，仅在 `PxgAvbdCudaSolverCore` 中增量添加间接分发缓冲 |
| **Graph & Color 阶段** | `dispatchGraphAndColorStage()`（单次协作 kernel `AVBD_GRAPH_AND_COLOR_COOP`） | 非 CUDA 且支持 indirect dispatch 且 `wantedBlocks > 1` 时切换 7-pass multi-WG（`SCAN_BLOCKS/PREFIX/SCATTER`、`CSR_SCATTER`、`COLOR_ROUND0/PROPOSE/COMMIT`） | 在 `dispatchGraphAndColorStage()` 内部按后端能力分派，CUDA 保持 0 额外开销 |
| **Rigid Primal/Dual 与 Velocity 阶段** | `dispatchRigidPrimalDualStage()`、`dispatchVelocitySolveStage()`（协作发射 + opt-in 动态共享内存） | 直接网格跨步 multi-WG（单 compute pass，规避 DX12/WebGPU 间接校验开销）+ 1-WG 小场景快路径 | 在上述 2 个阶段函数内部按 backend 分派；保持 `GpuStepPlan` 不变 |
| **Native Joints（Mode A/B/C）阶段** | `dispatchNativeJointsStage()`（Mode A + **Mode B Schur** + Mode C） | **重要语义事实**：Slang 路径未实现 Mode B 协作 Schur，复合接触-关节网络自动路由至 Mode C 通用求解器 | 合并时不得假定 Slang 存在 Mode B；需以 `GpuStepPlan` 显式区分是否具备 Mode B 能力并补齐同场景对拍 |
| **Featherstone RC 耦合阶段** | `dispatchFeatherstoneCoupledStage()` + `makeFeatherstoneStepProgram()` + CUDA Graph（`mFsLoopGraphExec`） | multi-WG Slang kernel，非 CUDA 后端跳过 `cuGraph*` 捕获 | 在 `releaseFsLoopGraph()` 与捕获分支加 `isCudaBackend()` 守卫，保留 CUDA Graph key 不变性 |
| **Surface / Volume 阶段** | `dispatchNodalSurfaceAndVolumeStage()` + `PxgAvbdSurfaceProgram.h` | `PxgAvbdSurfaceProgram.h` + `pxg_solver_avbd_volume.slang` multi-WG | 核对 `PxgWgslMirror.h` 结构对齐与 0 WGSL barrier-uniformity 告警 |
| **数值精度与共享算子** | CPU/CUDA 共用 `DyAvbdRigidMetric.h`（部分路径 FP64） | Slang/WGSL 为 FP32（必要处 double-float 模拟） | 对 `avbdBoundedRowEnergyT` / `avbdRotationChartGradient` / Mode C 6×6 求解保持跨后端数值误差回归门禁 |
| **Slang 合并前必备验证（当前 HOLD）** | — | Vulkan、Native WebGPU DX12、Emscripten WASM64 Chrome E2E、9 serverless snippets | 合并前必须在真实 Vulkan/WebGPU/WASM64 环境下重跑全套 Slang 门禁与 Native CUDA 回归 |

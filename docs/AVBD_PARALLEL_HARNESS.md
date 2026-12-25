# AVBD 并行流水线验收合同

本合同适用于窄相交接、行装配、着色、数据布局、SIMD、派工、归约和设备执行的优化。允许独立改变一个机制做因果实验。先验证路径覆盖，再逐步收紧物理与成本要求。生产性能验收仍须同时交付整步结果、物理结果和整个流水线的资源账。登记为四轮的比较继续遵循统一四轮 AVBD、共享 dual、原地着色 primal、一次 BDF 和一次发布等要求，详见[架构合同](AVBD_ARCHITECTURE.md#parallel-performance-first)。

## 开发阶段与生产验收

各层累加。工具保留原始结果，报告中的 `issues[].blocking` 标记该项是否阻塞当前阶段。明确失败返回 1，证据不足返回 2，通过返回 0。开发阶段始终写入 `releaseEligible=false`。

| 阶段 | 要回答的问题 | 阻塞条件 |
|---|---|---|
| L0 `safety` | 仿真是否安全运行 | 异常退出、超时、非有限值、错误路径、致命错误或无效证据。剪刀架还检查机构解体与异常抛飞。 |
| L1 `coverage` | 预期的工作是否发生 | 未跑完目标帧、未命中预期接触、缺少布片、剪刀架未抬升或缺任一 API。未登记的软体采集和 RC 日志评估默认使用此层。 |
| L2 `quality` | 已覆盖的工作是否达到物理要求 | 叠加原物理门槛。五体两次碰撞都要按既有窗口离开。剪刀架保留 5 mm 闭环误差、平台 10°、底座 5°、货物最低高度 3.8 m 等限制。 |
| L3 `release` | 有足够证据改变生产性能结论吗 | 按下文锁定双基线、工作量、物理、开销、并行性和采样要求。只有 `check` 检查完整证据后才能判定。 |

开发时按实际配置运行，允许单对采样检查功能。整步 P95、CPU、扩展性和目标是否达成用于定位问题。若物理合同失败但进程完整返回，覆盖层仍记录该失败并继续其余场景。带 `--harness-plan` 强制走发布采集，并复核四轮、单次发布等逐帧计数。未登记的采样不能导出发布证据。

```powershell
python tools/benchmark_avbd_dense_scaling.py $cpu coverage-run --pairs 1
python tools/benchmark_avbd_dense_scaling.py $cpu quality-run --stage quality --cases five --pairs 1
python tools/run_avbd_gpu_full_pipeline_probe.py $gpu --rc suite
python tools/run_avbd_gpu_full_pipeline_probe.py $gpu --rc lift > lift.log
python tools/run_avbd_gpu_full_pipeline_probe.py $gpu --rc long > long.log
python tools/avbd_pipeline_harness.py rc lift.log long.log --stage quality
```

`$cpu` 和 `$gpu` 指向各自的 Checked 二进制目录。RC 探针本身始终严格判定。单独运行的 `lift` 和 `long` 分别测 120 和 600 帧，普通接口和 Direct GPU API 都逐帧读出闭环与货物。保留探针退出码，只有完整的双接口日志才能分层解读。RC 使用现有的 Featherstone 耦合预算，不能把它填成四轮发布证据。

## 三个实现如何组织工作

| 环节 | Jolt CPU | Newton SolverVBD | PhysX 5.9.0 CPU TGS |
|---|---|---|---|
| 碰撞交给谁 | 碰撞 job 带有自己的 ContactAllocator。获得有效 manifold 后执行接触回调，并可在该调用链创建变长接触约束、准备速度约束数据。产生 body pair 的队列有界，队列满时生产者可以直接处理该对。 | 碰撞管线写 Contacts。求解端在设备数组上建立刚体接触列表或粒子邻接，当前颜色的 kernel 读取它们并装配局部力、Hessian。 | NP 提供流形。求解端通过 contact manager output 和岛内索引取当前点、材质、力回报地址。知道 partition 和 batch 后才确定最终标量或向量布局。 |
| 哪些数据可复用 | 读前一份 manifold cache，写本次接触及其冲量，步间交换缓存。当前流形决定哪些旧冲量可继承。 | 刚体、粒子有模型级颜色。接触列表有独立的刷新合同。沿用上一份接触结果且可解性不变时可以复用列表，C0、历史或乘子仍按各自时序维护。 | 排序的 descriptor、batch header、约束流和摩擦数据各有消费阶段。线程上下文持有准备流与暂存，压紧空 descriptor 后供后续迭代消费。 |
| 如何安全并行 | 大岛按可写 body 的掩码分 split，同一 split 里的批次并行。过小的 split 可并入串行部分。批次实际完成后才推进依赖。 | 按颜色解粒子或刚体。接触累加可按当前节点 gather，或并行遍历活跃接触项进行 scatter。粒子弹性还有 tile 路径。两种累加的代价分别在间接读取与原子争用。 | 按可写端点的冲突 partition，形成可并发的 batch。适配的四条独立约束一起准备并做四路 SIMD，其余按适用格式处理。并行 solve 按批领取，partition 之间有进度等待。 |
| 如何保持局部性 | 小范围内继续推进同一个软体，遇到不能推进的依赖再切换。软体共享拓扑可以离线重排约束。 | 设备上的结构化数组、预分配列表和固定 kernel 边界使拓扑可以跨轮使用。当前状态、活跃数量及有效边界仍要读取。 | 写最终求解流时把同批热字段靠在一起。向量批的填充、摩擦关联和非向量批的代价都真实存在。 |

Jolt 给出的可移植设计是让产生活的接触流形的 job 利用现有缓存和分配器，并给积压工作设置上限。它仍会拷贝供宽相重排的 body ID，且大岛存在剩余串行工作。[作者 GDC 讲稿](https://jrouwe.nl/architectingjolt/ArchitectingJoltPhysics_Rouwe_Jorrit_Notes.pdf) · [生产者与消费队列](https://github.com/jrouwe/JoltPhysics/blob/a45f543e24f630b33fd3366c7c2ae241b63816b3/Jolt/Physics/PhysicsSystem.cpp#L893-L1025) · [接触创建](https://github.com/jrouwe/JoltPhysics/blob/a45f543e24f630b33fd3366c7c2ae241b63816b3/Jolt/Physics/Constraints/ContactConstraintManager.cpp#L1131-L1362) · [大岛分批与完成](https://github.com/jrouwe/JoltPhysics/blob/a45f543e24f630b33fd3366c7c2ae241b63816b3/Jolt/Physics/LargeIslandSplitter.cpp) · [软体重排](https://github.com/jrouwe/JoltPhysics/blob/a45f543e24f630b33fd3366c7c2ae241b63816b3/Jolt/Physics/SoftBody/SoftBodySharedSettings.cpp#L613)

Newton 的重要边界是数据有效期。相同缓冲地址在重新碰撞后可装着全新的记录；质量或运动学标志变化也会使旧邻接失效。借鉴它的预分配、设备驻留和局部聚合时，本树仍由统一行程序拥有刚软两端的反力。[接触刷新合同](https://github.com/newton-physics/newton/blob/b3528c6cc5d8fc261f59963890084abebce86cfc/newton/_src/solvers/vbd/solver_vbd.py#L2648-L2671) · [设备邻接](https://github.com/newton-physics/newton/blob/b3528c6cc5d8fc261f59963890084abebce86cfc/newton/_src/solvers/vbd/solver_vbd.py#L3612-L3640) · [按颜色累加](https://github.com/newton-physics/newton/blob/b3528c6cc5d8fc261f59963890084abebce86cfc/newton/_src/solvers/vbd/solver_vbd.py#L4207-L4268) · [SolverVBD 接口](https://newton-physics.github.io/newton/latest/api/_generated/newton.solvers.SolverVBD.html)

TGS 展示了推迟最终打包的价值。求解顺序和 lane 伙伴确定后，一次向量化准备可服务多次迭代。其 CPU 实现中的四路指四条独立约束。移植这一布局思想时须保留 AVBD 的局部方程、完整几何读集及共享 dual。[NP 读取与 SIMD 选择](https://github.com/NVIDIA-Omniverse/PhysX/blob/110.1-omni-and-physx-5.9.0/physx/source/lowleveldynamics/src/DyTGSDynamics.cpp#L819-L947) · [partition 构建](https://github.com/NVIDIA-Omniverse/PhysX/blob/110.1-omni-and-physx-5.9.0/physx/source/lowleveldynamics/src/DyConstraintPartition.cpp#L476-L560) · [四路接触准备](https://github.com/NVIDIA-Omniverse/PhysX/blob/110.1-omni-and-physx-5.9.0/physx/source/lowleveldynamics/src/DyTGSContactPrepBlock.cpp#L1386-L1485) · [并行迭代](https://github.com/NVIDIA-Omniverse/PhysX/blob/110.1-omni-and-physx-5.9.0/physx/source/lowleveldynamics/src/DyTGSDynamics.cpp#L2724-L2820)

## 在本树执行

当前 Host 已有分段捕获 NP manager、并行准备行及在规模足够时编码 CUDA 行的实现，设备端可复用拓扑和发送差量。Particle3 行还要记录完整几何支持集。第一组有意义的 A/B 是沿同一份最终见证追踪生产者写入、各 worker 读取、汇合压紧、热行生成和上传，分别在稳定接触与拓扑编辑时统计读写遍数和字节。若汇合搬运占关键路径，试验让生产者写到预留区间；若耗时来自热点节点的候选反复求值，提前打包只能改善其中的数据访问成本。[Host 捕获与准备](../physx/source/lowleveldynamics/src/avbd/DyAvbdContactPrep.cpp) · [CUDA 驻留与主机交接范围](AVBD_ARCHITECTURE.md#hybrid-cuda-execution)

对同一个测量区间，可以用三个下界解释扩展性上限：依赖最长路径的耗时、单线程等效总工作量除以可用 worker 数、必须通过某级存储的字节量除以该级可达带宽。取三者最大值，分别标明测量或估算方式。提高 worker 数主要改善第二项。若 8 workers 在等末块、争用同一缓存行或已吃满带宽，继续细分会增加唤醒和访问次数；这些现象由下面的配对指标区分。

1. **按有效期装配。** NP 在见证有效时提供稳定端点、特征、支持集及可消费的区间。保留已有 NP 所有权和接触修改时序。若修改尚未完成，只能提前保存仍有效的字段。岛映射、最终行槽、材料、当前力臂和 warm-start 身份各在其输入具备时填写。把几何零权重但会参与证书读取的端点纳入冲突域。[当前接触支持集](../physx/source/lowleveldynamics/src/avbd/DyAvbdContactPrep.cpp)
2. **指定写者和目的地。** 对可确定长度用稳定槽或计数、前缀和、分段写入。记录跨线程移交的范围和字节。生产者直写、worker 本地缓存和汇合时压紧都可以实验，均需计入分配、重扫和复制。缓存命中要区分结构可复用、特征仍匹配、数值需刷新。覆盖新增、移除、拓扑分裂或合并、休眠唤醒和拒绝后重试。
3. **同时审查图与布局。** 在完整读写集上预烘焙静态材料邻接，同色表跨四轮使用，动态接触只在有效域内修复。记录建图时间、颜色宽度分布、真正有工作时的屏障及最重颜色。评估 SoA/AoSoA 时报告有效 lane、间接访问、cache line 或设备访存事务和为了填满 lane 额外扫描的行。
4. **区分有用计算、串行跨度和空等。** 记录进入颜色、tile 就绪、首次开工、最后一个叶片结束、归约完成、下一颜色首次开工。worker·ms 只在确有依赖已满足且待领取任务的区间累计空闲。单个最慢块还需记录行数、候选次数、几何和能量拒绝次数。CPU 的线程时间总和与 wall 的关键路径分别报告，跨 worker 重叠的时间段不能直接相加。
5. **CUDA 按端到端边界对照。** 同时报 Host 捕获、上传准备、H2D/D2H 字节、提交次数、设备事件、同步返回与发布。多个 kernel 重叠取关键路径，设备事件与 Host 返回延迟分别解释。记录真实 device route 和活跃规模，预热、持续接触、拓扑变动与稀疏路径分别验证。4→8 反映 Host workers 的扩展性；设备并行另看批宽、活跃 lane、访存事务与设备跨度。切换默认设备前另附同期 CPU 与 CUDA 对照。

## 生产性能验收必须锁定的项目

| 栏目 | 采集和判定 |
|---|---|
| 工作负载 | CPU 软体包括完整五体 360 帧、默认落布和密集四片布各 150 帧。五体固定 91–97、163–167、274–279，共 18 帧。两种布另看 51–150 帧。刚体包括 4,096 球堆叠、396 球连通列和 1,548 球持续受压 240 帧。为刚体预登记接触窗口和活动数。CUDA 加稀疏卸载与休眠唤醒。共用路径登记 shared，涉及两个后端则分别锁计划。实际尚未覆盖的设备能力只能取得所覆盖范围的结论。 |
| 物理与工作覆盖 | 固定 dt、种子、四轮、接触历史、外部负载和窗口。逐次核对生产与候选的数值范围，保留有效端点、接触活动、局部工作上界、单次发布与实际执行后端的原始记录。不同线程可产生不同轨迹。五体含真实穿透、棱柱首次回弹、受载翻倒、拉尖、终帧应变和混合反作用。布料含垂落、支承和拉伸。刚体含传力、滑移、队形与支承。涉及物理的改动另附现有 PGS/TGS 公共回归及对应长程回归。 |
| 配对、成本与扩展性 | 同机 Checked、同套用例及默认线程亲和性。至少六个完整配对轮次，交替 worker 数及二进制先后。刚体密集场景含 1、4、8 workers。时间取完整 simulate 到 fetch 返回，每轮分别取全程和固定窗口 P95，保留每个原始帧。进程 CPU 用 user+kernel 毫秒除以完整帧数，包含 headless 观察者。对同一实现按轮计算 T1/T4（有单 worker 样本时）和 T4/T8。随 T1/T4 报告区间、两个 worker 数的绝对耗时、CPU 成本及配对背景负载差。 |
| 机制指标 | 装配跨度、搬运量、建图成本、同色屏障、窄颜色工作占比、局部性、汇合尾部、合并 CPU、仍有就绪工作时的空闲量全部登记。CUDA 增加双向传输、设备跨度、Host 等待、设备局部性和提交次数。各项记录单位、仪器、统计窗口、分母、绝对和相对预算，另记有效工作量。零值须有实际观测。 |
| 多代对照 | 每次比较当期生产和同一系列最初认可的固定基线。两者散列相同可复用同次 A/B。基线移动须保留旧基线及跨代对照，并由评审确认。每次新构建生成新锁，所有凭据绑定锁和实际运行映像。 |

刚体滚动与受压用例须明确滑移的物理含义。全体球的 `|v_z-rω_x|` 同时包含离地运动、承载黏着和达到 Coulomb 容量后的滑动。记录真实间隙、法向冲量及两方向切向速度，并分别报告未饱和承载点的黏着误差、饱和点的滑动速度与最大耗散方向误差、摩擦锥超额、法向和切向投影 KKT 残差。发生预期的受迫滑动时，仍以同一见证、同一冲量容量及实际两端速度核对材料定律。全体滚动速度继续作为原始观测量。用同期 PGS/TGS、原生 AVBD 的相同输入检查其适用范围，同时验真实穿透、传力、队形和外力功。已有锁定协议保留其原判定，补充诊断单列；新协议应在采样前登记各物理量及上限。

预先选一个主目标，例如五体 8 workers 慢帧整步 P95。先用 A/A 了解同机噪声，注册可接受的误差及机制预算，再沿用同一口径做 A/B。软体沿用现有 P95 定义，取排序后从零计的第 floor((N−1)×0.95) 项。默认整步及 CPU 非劣容差上限 3%，背景负载配对差上限 5 个百分点，可以更严。机制预算默认相对 5%、绝对 0。允许在锁定前解释具体交换，例如多一次短索引写换掉多遍全行重读，并注明绝对上限。绝对预算使用计数器的单位。没有 PMU 权限可预先选择有原始 trace 的代理量，例如每千次行访问触及的不同缓存行，标记 proxy。它只能说明访问布局，不能宣称测到了命中率。

工具对每个结果用配对 log 比的几何均值与按轮重采样的 95% 区间。加速损失按 S基线/S候选−1 定向，正数代表退化。诊断量按原单位比较 B−A×(1+相对预算)，与绝对预算相比较，因此支持基线为零。区间用于逐指标决策，六轮的区间仍可能很宽。结果波动时按预先确定的新一组完整轮次复测，保留旧报告。性能与诊断分开采集，避免插桩改变发布决策。

结果中的 `workerScaling` 单列各刚体实现的 1→4 观测。`speed` 和 `fullSpeed` 分别是固定窗口、全程的 P95 加速比，`cpuRatio` 是四 workers 进程 CPU 成本除以单 worker 成本。三个数组依次记录几何均值、95% 区间下限和上限。`comparable` 检查时序与背景负载，`physics` 记录该组 headless 是否通过。已锁计划继续按原先登记的指标判定回迁。

需要软体1→4对照时，在lock前用可选 `workerCounts` 为全部工作负载列出线程档位，例如五体、默认布和密集布均为 `[1,4,8]`。值须排序、无重复且仅包含1/4/8，不能删除原来必须的档位。注册采集器按该表交错采样，验证器对单线程同样检查物理、整步、CPU和九轴；缺失保持HOLD，并在 `workerScaling` 中报告实测1→4。旧锁无该字段时保留原档位，不重标历史记录。该字段不引入逐位/轨迹相等或新的线性加速门槛。

| 决策 | 对生产的含义 |
|---|---|
| PASS，退出 0 | 主目标区间证实收益，每个受影响场景和基线均满足物理、整步、CPU、扩展性和机制预算。 |
| FAIL，退出 1 | 物理失败、可确认的扩展性损失、成本或机制指标证实超预算等。更快的单个场景不能抵扣。 |
| HOLD，退出 2 | 缺少哈希匹配的证据、样本不完整、实际后端未确认、负载不匹配、区间不足以判定等。保留实验，补测后再评审。 |

## 独立关节组验收

`joint` 范围只用于隔离关节组，必须覆盖 `jointMixed1024` 和 `jointAxial1024`，分别交错测量 1、4、8 workers。1→4 与 4→8 都纳入扩展性判定。四项观测 `anchorGap`、`centerSpeed`、`angularMomentumPerMass` 和 `energyGrowth` 的上限依次为 0.001、0.001、0.002、0.005。还须核对自由运动、锁轴、承载、断开卸载以及拒绝重试。

CUDA 证据须包含 `deviceExecuted`、`sdkStep`、`deviceJointHistory` 和 `deviceWriteback`。单独的 kernel 计时无法证明 SDK 整步通过。修改共用调度、混合端点或接触图时，仍须另行覆盖受影响的套件。关节验收工具用于评估候选实现，当前主线的原生 CUDA 关节仍处于不支持状态。

## 使用工具

将每轮计划、原始应用日志、逐帧 CSV、CPU/GPU trace 和报告放在本地 benchmark-results 或 CI 工件目录。仓库跟踪本合同和工具。独立实验仍可自由拆解，生产回迁必须随评审附上 PASS 和原始凭据。

```powershell
python tools/avbd_pipeline_harness.py anchor series-anchor.json D:/sdk/accepted/checked
python tools/avbd_pipeline_harness.py template soft cpu proposal.json
# 在 proposal.json 填写场景、环境、每个指标的边界、物理范围和实际二进制
python tools/avbd_pipeline_harness.py lock proposal.json locked.json
python tools/benchmark_avbd_dense_scaling.py D:/sdk/current/checked raw-current --compare-sdk D:/sdk/candidate/checked --pairs 6 --harness-plan locked.json
python tools/avbd_pipeline_harness.py check locked.json raw-current/evidence.json additional.json --out decision.json
```

`binaries.production` 和 `candidate` 是运行目录或文件路径的数组。`binaries.anchor` 指向系列 anchor 清单。目录自动取动态库和两个软体 snippet，其他 runner 可显式登记。生产与固定基线不同时另以基线 SDK 运行并传 `--harness-reference anchor`，将两份证据和对应的补充记录都交给 check。lock 和报告只创建新文件。完整锁包含工作负载、物理阈值、采集定义和二进制 SHA-256；测得结果后改定义须重新采集。

软体采集器写全程、固定窗口 P95、每帧进程 CPU、配对顺序、背景负载与物理数值。五体依次使用四种真实几何穿透的最大值、棱柱沿入射法线的首次 rise、受载 halfSecondRad、五体最大的表皮 peakLengthRatio 和 finalEdgeStrain。布料 strain 使用最大边长比 maxStretch。每个计时 run 单独检查预登记范围，并保留原生 headless gate。独立三轮 profile 还会导出锁中明确选用的已有计数，如 colorMs、primalWaves、compileMs 和 topologyBytes；最后一项只计材料拓扑字节。可在既有 runner 上做预算内的命名代理，或补充真实计数。

旧计数入口的范围须按实际代码解释：`primalSpanMs`、`primalConcurrency`、`primalWaves`仅覆盖legacy stage0，不能代表统一事务表或stage3；未执行时span/concurrency为null，导出时保持缺失。`colorMs`仅compileBlockColors，不含bake与统一图。`compileMs`是`rowPreparationMs`的历史别名，实际为prepare part4；`contactPackMs`只覆盖buildContactRows，不含后续native接触行。`contactAndNativePreparationMs`合计连续prepare parts2+3+4，含NP/native准备、其间预测/派工及初始行程序；`packMs`是更长的准备前缀。它们不是纯编译、纯NP或实际复制字节，且存在包含关系，不能串行相加。采集器随记录附profileScopes，新计划须据边界登记，不能把旧接口0当新流程零成本。

其他 trace 和现有刚体、CUDA、反作用测试按相同格式提供证据。每个 JSON 片段包括 `planSha256`、`environment`、`reference`、对应两臂的 `identities`、原始文件相对路径到 SHA-256 的 `artifacts` 及 `records`。每条记录都有 case、arm、workers、从零开始的 round、source。三种记录可分文件。所有摘要由可信采集器从原始产物生成，审核时可按 source 重算。下面给出单条记录的结构，示意值不能作为实测输入。

```json
{"phase":"profile","case":"five","arm":"candidate","workers":8,"round":0,"source":"trace-five-8-0.json","metrics":{"copiedBytes":4096,"lastTileToJoinUs":16.2}}
```

- `timing` 每臂每 worker 每轮一条，含唯一的采集 order、passed、fullP95Ms、windowP95Ms、cpuMs、otherBusyPct、物理实数 values。刚体与 CUDA 适配器须登记受压加载、滑移、支承、撤载等观测的单位与边界。计时进程失败直接保留失败日志并停止回迁。
- `profile` 必须有三组独立配对采集，每个注册的维度均有 metrics。使用独立 trace 分片时同一维度只允许写一次。直接测量与代理在报告中分别标识。
- `quality` 使用第 0 轮，checks 来自真实运行、结构审计或既有物理 runner。包括实际后端、工作覆盖、有界工作、场景专用检查等。CUDA 的 deviceExecuted 必须证明请求的求解阶段在设备执行，可用设备 kernel 轨迹与端点计数。未知项保留空缺。Python 判定器校验散列、结构、数值和预算，专用 probe 负责证明这些原始值的物理含义。

## 独立诊断映像

诊断DLL与无插桩计时DLL不同时，可在锁定前用可选的 `diagnostics` 字段为 production、candidate、anchor 登记伴随清单路径。证据的 `identities` 必须始终写实际使用的映像。清单只绑定来源和已审查差异，不自动证明观察无侵入、计数语义或物理质量。

每份清单的 kind 为 `avbd-diagnostic-companion-v1`，包含 `binaries`（实际文件或运行目录）、`originIdentities`（该臂计时映像身份）、`instrumentedFiles`（实际变化的binary名字），以及 `review` 中的 reviewer、scope、limitations。`sourceArtifacts`、`reviewedDiffs`、`validationArtifacts` 分别给出非空的“相对该清单路径 → SHA-256”表。验证产物须为含 `status: PASS` 的JSON，仍由专用采集器和审查证明其覆盖；一个PASS字段本身不能充当物理证据。lock和check均复核实际文件、全部散列、来源与变更名单。

伴随证据另写 `originIdentities`（两臂计时身份）和 `diagnostics`（使用伴随映像的臂 → 已锁清单SHA-256），其 `identities` 为两臂实际诊断或普通映像。该文件只允许 `profile` 记录，不能包含 `timing` 或 `quality`。未登记映像、错误来源、修改清单/原件或跨阶段均拒绝。原生物理、实际后端和CUDA设备执行检查仍从独立有效证据取得。

没有该字段的旧锁和证据继续使用原身份规则。采用新锁须按新planSha256重新采集，不能重标历史运行；六轮、三组、全部九轴与原有非劣/负载预算不变。

软体工具入口见[Checked 成对采集器](../tools/benchmark_avbd_dense_scaling.py)与[混合反作用对照](../tools/benchmark_avbd_mixed_reaction.py)。刚体与 CUDA 的捕获方式见[本树设备验证说明](AVBD_ARCHITECTURE.md#hybrid-cuda-execution)。判定和退出码由[统一验收工具](../tools/avbd_pipeline_harness.py)实现。

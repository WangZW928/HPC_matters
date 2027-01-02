# AVWiS 逐项迁移

`main` 继续提供现有求解能力。`dev` 以原版 VWiS 的科研任务为主，逐项迁移和验证 `main` 的可用能力。**目前可以检查网格、几何度量、混合交错初场、外边界流量和一层邻域。规则网格可指定一个静态加密区。** [单层研究运行](DEVELOPMENT.md#单层研究运行)已接入 `avwis --run`。可在解析正交网格或 `xyz` 坐标轴上推进流场，按需启用 HDF5 输出和续算。[单层数值验证](experiments/verification.md)覆盖 Re=100 顶盖方腔、Taylor–Green 涡和时间加密。单块 `grid` 或 `binary` 节点网格可从均匀初场推进，支持周期方向、[曲线无滑移壁](experiments/mapped_momentum/README.md)、[非正交压力投影](experiments/mapped_pressure/README.md)、快照和换分区续算。[扭曲通道对照](experiments/warped_channel/README.md)给出了与旧版的差异、二阶时间加密以及半隐式黏性的适用范围。多层网格仍只做启动检查。

## 编译和启动

使用 C++17 和已安装的三维双精度 AMReX。默认构建包含研究测试，需要 AMReX 启用 `AMReX_LINEAR_SOLVERS`。将 `AMREX_PREFIX` 指向安装前缀。CMake 至少为 3.20，且须满足所选 AMReX 包的要求。串行、MPI 或 CUDA 由该安装决定。不同后端使用独立构建目录，详见[构建与测试](DEVELOPMENT.md#构建与后端选择)。

```bash
cmake -S . -B build/check -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$AMREX_PREFIX"
cmake --build build/check --parallel 4
ctest --test-dir build/check --output-on-failure --no-tests=error
build/check/avwis_mesh --check cases/startup/inputs
build/check/avwis --check cases/startup/inputs
ctest --test-dir build/check -V -R '^channel$'
```

[输入示例](cases/startup/inputs)将单位立方体划分为 16 × 12 × 8 个单元，x、z 周期。`avwis_mesh` 应报告 4 个 Box 和 1,536 个单元。`avwis` 还应报告 `pressure_cells=1536 faces=1536,1664,1536`。y 方向两端各有独立边界面。两条 `--check` 命令只检查启动状态，不生成流场文件。

[局部加密示例](cases/mesh_state/inputs)在拉伸、斜切的网格中加密 32 个粗单元。运行 `build/check/avwis --check cases/mesh_state/inputs` 应得到 416 个有效单元、总体积 24 和 `faces=440,472,464`。原版坐标文件、度量和场的约定见[启动检查](DEVELOPMENT.md#启动检查的范围)。

[边界示例](cases/boundary/inputs)使用速度入口、流量平衡出口、滑移面和移动壁，展向周期。运行 `build/check/avwis --check cases/boundary/inputs`，进出流量应各为 12，出口法向速度修正为 0.75。初场与入口速度不同，局部单元仍有净流量。详见[边界设置](DEVELOPMENT.md#外边界和一层邻域)。

## 运行流场

[恒流量通道实验](experiments/mac_channel/README.md)可从旧版 512×96×288 面速度启动，逐阶段检查流量。分子黏性、定系数 LES、LES 加光滑壁模型均可换分区续算。原分辨率的 2048 步分段统计仍有漂移。

曲线节点网格另有[开口通道和凸起通道](experiments/warped_channel/open.md)的研究算例。可选均匀或抛物线入口、流量平衡或定压出口。[整步精度与并行测量](experiments/warped_channel/measurements.md)给出网格加密、动量和动能收支、跨节点耗时及显存记录。

启用线性求解器的 AMReX 默认构建 `avwis --run`。先运行[层流通道](cases/laminar_channel/inputs)，再用[全周期涡](cases/runtime/vortex)检查非零压力右端和时变体力。

```bash
build/check/avwis --run cases/laminar_channel/inputs
build/check/avwis --run cases/runtime/vortex avwis.run.stop_time=0.002
build/check/avwis --run cases/runtime/vortex avwis.run.integrator=rk3 avwis.run.max_cfl=0.5
build/check/avwis --run cases/runtime/lid avwis.run.integrator=midpoint avwis.run.steps=100
build/check/avwis --run cases/runtime/inlet
```

通道默认从解析剖面推进 100 步。周期涡的步长为 0.001，上面的停止时刻对应第 2 步。默认每个已接受步输出一行 `AVWiS step`，列出质量收支、最大散度、投影迭代次数、残差、耗时和内存。设置 `avwis.run.log_interval=10` 可只记录步号为 10 的倍数的步和最后一步，程序仍逐步检查收支。若求解失败，所有进程撤回本次试算并退出。配置、用户函数、并行 HDF5 与换分区续算见[运行说明](DEVELOPMENT.md#单层研究运行)。本阶段的[运行计划](plans/runtime.toml)和[层流试点](plans/laminar_channel.toml)均为研究用途。

[公共算子基准](tests/performance/README.md)给出从快照复算空间和时间误差、比较整步耗时的方法。[首轮实测](tests/performance/baseline.md)列出相同网格下的串行、MPI 与单卡结果，并单独核对通信及数据搬运。

## 目录导航

新增算例、修改算法或准备验收时，可按目录查找对应模块。具体分工和示例见[各目录的职责与边界](DEVELOPMENT.md#仓库目录)。

```text
applications/     avwis 和 avwis_mesh 两个程序入口
src/              求解器与网格工具的共享模块
  config/         参数解析与组合检查
  simulation/     时间步控制、接受与回退
  mesh/           背景网格、度量和加密层次
  geometry/       物体几何与坐标变换
  state/          场、历史、缓存和工作区
  execution/      并行交换、归约与资源管理
  conditions/     初始条件和外边界条件
  numerics/       离散算子、时间积分、投影和线性求解
  physics/        LES、壁面、多物体、IBM 和致动模型
  coupling/       流固耦合与外部结构接口
  io/             格式转换、快照与续算
  diagnostics/    物理收支、统计和性能核算
cmake/            构建与依赖配置
cases/            可复现的算例输入
tests/            规则、单元、集成和性能测试
experiments/      隔离的研究试验
plans/            能力范围和迁移决定
oracles/          独立参照与验收阈值
evidence/         测量结果和原始数据索引
templates/        计划、判据和证据的模板
tools/            开发与验收工具
.github/workflows/ 持续集成
```

## 设计文档

| 文档 | 读者可以查到什么 |
|---|---|
| [总体架构设计](ARCHITECTURE.md) | A01–A50 的决策、模块职责、物理模型组合和时间步提交顺序 |
| [数值方法与守恒检查](NUMERICS.md) | 变量位置、符号、离散算子、边界、压力时间层及流固载荷 |
| [开发与验收](DEVELOPMENT.md) | AMReX 复用、试验与独立验证、HDF5 续算、并行成本和现有检查范围 |
| [迁移路线与验证依据](ROADMAP.md) | 首个试点、23 项迁移任务、清单外的原版能力和已有误差记录 |

[迁移清单](migration.toml) · [首个试点计划](plans/laminar_channel.toml) · [开发分工和评审规则](AGENTS.md)

## 查看进度

在仓库根目录使用 Git 和 Python 3.11 以上版本，仅需标准库。

```bash
python3 tools/gate.py --inventory
python3 -m unittest discover -s tests -v
python3 tools/gate.py --base HEAD
python3 tools/regress.py --serial "$SERIAL_PREFIX" --mpi "$MPI_PREFIX"
```

只克隆了 `dev` 时，可先用 `git fetch origin main` 取得清单里的旧版提交。`--base HEAD` 检查暂存区，比较整批变更时改用起点提交。记录检查中的 `PENDING` 表示还要运行回归。

最后一条命令需要 CMake 3.24 以上、Open MPI 或 Hydra 和两套三维双精度 AMReX 安装前缀。它编译并运行串行与 MPI 的 CTest，再按判据核对本次结果。加上 `--hdf5` 可按 CI 的配置检查快照和换分区续算，需要串行和并行 HDF5，以及运行脚本的 Python 环境中的 h5py 和 NumPy。`build/regression/` 保存日志、JUnit 报告和本次测量。改动共享代码后直接重跑，不必逐份更新候选证据。

在并行云的单卡作业中，可另加 `--cuda "$CUDA_PREFIX"`。CUDA 用例按顺序运行，避免多个测试同时占用同一张卡。判据可在原有串行和 MPI 基础上声明 `backends = ["serial", "mpi", "cuda"]`。此时缺少单卡测量会使对应的候选回归失败。尚未声明 CUDA 判据的候选只在报告的 `unscored_cuda` 中保留单卡观测值。

要判断某项能力能否交付，运行 `python3 tools/gate.py --require laminar_channel`。在试点通过全部必需检查并获准支持前，这条命令应返回非零。规则单测使用合成记录。实际程序由上面的 CTest 用例启动。

## 如何从 main 接回一项能力

[首批清单](migration.toml)按 `2b9d441` 的 7 个求解入口和 3 个辅助入口拆出 23 项工作。清单还会细分，条目数不能作为迁移完成比例。旧程序名用于追溯行为，多个入口可以共用同一实现。原版 PETSc 程序提供功能和数值对照，其源码树、其他研究项目和大文件不随本轮迁入。

1. **确定要保留的行为。** 从清单选一个标识，在 `plans/<id>.toml` 填写[计划](templates/plan.toml)。明确工况、时间层、状态、资源预算和退出条件。评估沿用、适配、重新实现或停止支持的代价。
2. **独立确定验收条件。** 在 `oracles/<id>.toml` 按[判据模板](templates/oracle.toml)逐项定义参照、测量方法、单位、比较符和限值。将判据和验收测试与求解器实现分开提交和评审。没有可靠参照时保留未决状态。
3. **在独立工作树验证候选。** 用固定提交运行旧版，在相同输入与物理时刻测量新版。旧版用于比较行为。解析解、独立离散或实验数据用于判断正确性。若旧版存在偏差，先写明预期差异和独立判据，再决定保留何种行为。每次开发自检后，另开只读会话做[独立 AI 审查](DEVELOPMENT.md#独立-ai-审查)，由原会话核实、修复并复测。
4. **按用途保留证据。** 在计划的 `inputs` 登记源码、构建设置、算例及测试脚本。`@core` 展开为[共享文件清单](plans/inputs/core.toml)，新增文件仍需逐项登记。`startup`、`mesh_state` 和 `boundary` 的候选测量由上面的回归命令产生。正式交付和未接入自动回归的候选仍按[记录格式](templates/evidence.json)保留归档索引。对固定提交执行 `python3 tools/gate.py --fingerprint <id>`，记录完整提交号及实测值。工具会取回该提交的计划、判据和输入重算指纹，再核对当前版本。
5. **逐项切换。** 复核证据、旧版差异、兼容范围和回退方法后，在计划的 `decision` 写明裁决。只有获准支持的范围才切换到 `dev`。其他用户继续使用 `main`。退出时先归档证据、移走失效实现，再保留标为 `retired` 的计划与归档索引。

### 什么情况下可以通过

| 阶段 | 必须满足的条件 | 可以承诺的范围 |
| --- | --- | --- |
| `research` | 计划完整，允许未测和失败 | 研究假设及已观察到的现象 |
| `candidate` | `implementation`、`verification` 通过 | 已实现并通过约定的数值检查，可继续评估 |
| `supported` | 再通过 `validation`、`performance`，迁移项另需 `compatibility`，并经负责人确认 | 只覆盖已验收的工况、规模和后端 |
| `retired` | 保留决策并撤出当前证据 | 仅供追溯 |

每组可有多个判据。`PENDING` 只表示等待本次运行。`NOT_RUN` 表示缺少判据或测量，`FAIL` 表示测量未达标，`STALE` 表示证据与当前登记内容不符。三者均不能代替 `PASS`。迁移对照可以验证预期改进，例如纠正错误的力矩符号。工具类能力可以采用独立的数据格式、几何或单位参照。

## 旧版如何保留

`dev` 采用独立的 Git 历史。可用以下命令在另一目录查看固定版本，避免把原工程和构建产物混入新树。

```bash
git worktree add --detach ../avwis-baseline 2b9d4413c785ee7bb4b8877df02ff2e39795fa28
```

`main` 后续有重要修复时，单独审查并更新 [基线](migration.toml)，复核受影响的证据。两个分支没有共同祖先，迁移通过选定行为和必要材料逐项进行。将来切换默认分支或整合仓库需要另作决定。

# AVWiS 单层不可压缩流求解器

[首次运行](#构建与首次运行) · [参数索引](PARAMETERS.md) · [项目首页](../README.md) · [算例结果](../_Docs/07_算例与计算结果.md) · [模块索引](../_Docs/01_模块详解.md) · [测试入口](tests/README.md)

一般非正交网格从 [avwis_general_flow](applications/flow/AVWiSGeneralFlow.cpp) 开始。默认算例是弯曲的周期通道，沿 x、z 周期，y 两壁静止无滑移。导入外部网格时，按算例指定边界。程序支持单相常密度流动，完整范围见[开发手册](../_Docs/README.md)。

## 选择程序

已有 VWiS 算例的用户可以先看[如何沿用 `test_` 和 `control.dat`](../_Docs/04_编译与运行.md#按旧版方式启动)。[启动脚本](applications/vwis_control.py)只转换能对应的启动参数，实际计算仍由下表中的程序执行。对比旧版时先核对末步下标、网格和载荷时刻。

| 可执行文件 | 输入与用途 | 直接相关的代码 |
| --- | --- | --- |
| `avwis_general_flow` | `avwis.*` 参数。一般曲线网格、动量和压力联合推进、CN 与 BDF2、LES | [流动算子](src/flow/)、[几何度量](src/geometry/) |
| `avwis_nasa_bump_channel` | 无前缀参数。低 K 入口、高 K 出口的曲线通道 | [通道驱动](applications/flow/bump/)、[直通道示例](examples/bump.in) |
| `avwis` | `inputs/*.in`。支持 `solve`、`case_*` 和 `benchmark_*`，用于笛卡尔、正交映射与特定弱剪切算例 | [驱动](applications/cartesian/)、[求解器](src/cartesian/)、[算例实现](applications/cartesian/cases/)、[基准](benchmarks/) |
| `avwis_ibm_flow` | `ibm.*` 参数。单层笛卡尔 IBM，固定体和运动体共存，支持受力平移、定轴转动、强弱耦合和联合重启 | [驱动](applications/ibm/)、[算法](src/ibm/)、[圆柱和转子算例](cases/ibm/README.md) |
| `avwis_actuator_flow` | `actuator.*` 参数。线、面、盘共用叶素与翼型，支持定速或变速叶尖修正、转轴反馈、涡量与 Q 输出、续算 | [驱动](applications/actuator/)、[气动与网格传力](src/actuator/)、[三个短算例](cases/actuator/README.md)、[NREL 5 MW 叶尖涡](cases/actuator/nrel5mw/README.md#观察叶尖涡) |
| `avwis_turbulent_channel` | 平板交错网格、三级 RK 与 Fourier 投影。MPI 按壁法向分层，CUDA 每进程一张卡，支持跨节点 | [驱动](applications/channel/mac/)、[计算与通信](src/channel/mac/)、[full512](cases/full512/) |
| `avwis_vwis_turbulent_channel` | 使用原 VWiS 面模板和原生增量投影的单进程通道 | [原生通道](applications/channel/native/) |
| `avwis_contracts` | 测试构建提供。接受 `contract_*`，也能处理旧脚本混用的生产模式 | [契约分派](tests/contracts/ContractMain.cpp)、[回归索引](tests/README.md) |

运行 IBM 或 FSI 时，先用 `avwis_ibm_flow --help` 查看参数写法，再按[受力圆柱三步示例](../_Docs/04_编译与运行.md#运行受力圆柱)生成表面、检查载荷和写入重启目录。`ibm.*` 输入只交给 `avwis_ibm_flow`。应用读取相对于运行目录的几何与重启路径。

两个通道的推进器、压力时间层和检查点语义各自独立。共用的闭合关系和路径检查在 [src/common](src/common/)。统计对比先看[双壁通道与 DNS](../_Docs/06_湍流通道与DNS验证.md)。

## 构建与首次运行

在 Linux 上，准备 C++17 编译器、CMake 3.20 或更新版本、Bash、Git 和 `flock`。在本目录运行以下命令。脚本默认下载 AMReX，核对标签及提交号，构建串行 CPU 版并安装两个小算例。已有串行 CPU 依赖时，可给脚本传入 `--amrex-dir /path/to/lib/cmake/AMReX`，或设置环境变量 `AMReX_DIR`。

```bash
./scripts/build_cpu.sh --no-tests --jobs 4
prefix="$PWD/build/cpu-bootstrap/install"
run=$(mktemp -d)
cd "$run"
"$prefix/bin/avwis_general_flow" "$prefix/share/avwis/examples/channel.in"
"$prefix/bin/avwis_nasa_bump_channel" "$prefix/share/avwis/examples/bump.in"
printf '结果目录 %s\n' "$run"
```

[第一个算例](examples/channel.in)从静止起步，沿 x 施加 0.01 的恒定加速度，在扭曲网格上推进四步。查看 `flow.json` 中的 `status` 和末步散度，用 ParaView 打开 **`flow-vtk/flow.pvts`**。索引与同目录的分块文件要一起保留。[第二个算例](examples/bump.in)在内置直通道上验证进出口，推进三步。查看 `bump.json` 中的 `inlet_flux` 和 `outlet_flux`。两个报告完成时均有 `"status":"COMPLETED"`。重跑时换一个空目录，避免与前一次输出冲突。

要算自己的问题，先查[程序与参数对照](PARAMETERS.md)。例如在上面的运行目录中执行以下命令，可以给出均匀初速，再独立保存一组场。

```bash
"$prefix/bin/avwis_general_flow" "$prefix/share/avwis/examples/channel.in" \
  avwis.initial_condition=uniform 'avwis.initial_velocity=0.1 0 0' \
  avwis.report_file=uniform.json avwis.vtk_dir=uniform-vtk
```

## 单独取出求解器

默认构建所需的源码、测试和示例都在 `amrex_port` 中。要从已提交的版本导出独立源码包，在仓库根目录执行下面的命令。归档使用当前提交，工作区中尚未提交的改动不会进入压缩包。

```bash
git archive --format=tar.gz --prefix=avwis/ -o avwis.tar.gz HEAD:CFD/vwis2.0/amrex_port
```

解压后从 `avwis/` 运行上面的构建脚本。可选 PETSc 原程序对照需要相邻的 `vwis2.0/` 源码，开发手册和历史图表留在原仓库。

## 已有依赖与多进程构建

在源码目录用 `cpu`、`mpi` 或 `cuda` 预设匹配已安装的 AMReX。下面以 CPU MPI 为例，启用测试还需要 Python 3 和 NumPy。CUDA 构建按目标设备增设 `-DCMAKE_CUDA_ARCHITECTURES`。安装时可用 `--prefix` 指定位置。

```bash
cmake --preset mpi -DAMReX_DIR=/path/to/lib/cmake/AMReX
cmake --build --preset mpi -j 4
ctest --preset mpi
cmake --install build/mpi --prefix "$PWD/build/mpi/install"
```

生产构建默认使用[锁定的 AMReX 26.04](amrex_version.lock)。依赖需要 3D、双精度及线性求解器。按[编译与运行](../_Docs/04_编译与运行.md)准备 `AVWIS_SOURCE`、`AVWIS_BUILD` 与 `AMReX_DIR`。每种后端和构建配置单独建目录，输出写入独立运行目录。

| CMake 选项 | 默认值 | 影响 |
| --- | --- | --- |
| `BUILD_TESTING` | ON | 启用 CTest、`avwis_contracts` 及验证驱动。关闭后仍提供进出口通道 |
| `AVWIS_ENABLE_WARNINGS` | OFF | 为生产目标启用编译器告警。自动构建脚本接受 `--warnings` |
| `AVWIS_BUILD_CHANNEL` | ON | 在双精度 CPU 或 CUDA 构建中提供两种通道程序。设为 OFF 可省去两套专用驱动和它们的运行测试 |
| `AVWIS_BUILD_IBM` | ON | 构建双精度 CPU 或 CUDA 浸入边界和致动模型程序。开启测试且 CPU 依赖支持 EB 时，另有独立的 EB 圆柱对照 |
| `AVWIS_IBM_TENSOR_PRESSURE` | 随 AMReX 的 CUDA 开关 | 为 CUDA 构建链接 cuBLAS，允许[单块致动风轮](cases/actuator/nrel5mw/README.md#比较叶尖涡的网格差异)选用张量积直接解。运行时默认仍用 CG |
| `AVWIS_TEST_CHANNEL_GPUS` | 0 | MPI + CUDA 下取 0 关闭分布式通道测试，取 ≥ 2 的整数指定测试卡数。生产运行由 MPI 进程数决定 |
| `AVWIS_ENABLE_BOOMERAMG` | OFF | 仅 CPU MPI，可选 HYPRE。单进程的 `normal_ldlt` 依赖另外检测的 Eigen3 |
| `AVWIS_ENABLE_LEGACY_SNES_COMPARISON`、`AVWIS_ENABLE_LEGACY_GRID_COMPARISON` | OFF | 可选的原 PETSc 对照，需要额外依赖，见[复演说明](tests/legacy_replay/README.md) |

只构建通用求解器时，在专用构建目录使用下面的 CPU 示例。

```bash
cmake -S "${AVWIS_SOURCE:?}" -B "${AVWIS_BUILD:?}" \
  -DAMReX_DIR="${AMReX_DIR:?}" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DAVWIS_BUILD_CHANNEL=OFF
cmake --build "$AVWIS_BUILD" --parallel 4 --target avwis_general_flow
run=$(mktemp -d "${AVWIS_RUN_ROOT:?}/flow.XXXXXXXX")
cd "$run"
"$AVWIS_BUILD/avwis_general_flow" avwis.steps=4 avwis.report_file=report.json \
  avwis.field_file=fields.csv avwis.verify_rollback=1
```

上例完成后打开 `report.json`。应有 `status=COMPLETED`、`initial_step=0`，且 `series` 的最后一项为第 4 步。先核对 `solver_max_divergence` 和 `pressure_residual_l2`，再按[数据流说明](../_Docs/02_数据流与求解流程.md)检查 `time` 和 `pressure_time`。本例请求回滚探测，通过后应有 `rollback_verified=true`。未请求探测或重启后没有推进时，该字段为 `false`。

通用驱动的报告、场和新检查点须使用独立路径，且要与重启目录、网格和拓扑输入分开。启动时会检查同名、符号链接、已有硬链接和上下级目录冲突。直接写入的场文件也拒绝覆盖已有多个硬链接的普通文件。

七个生产程序都接受 `-h` 和 `--help`。程序在推进前检查各自参数范围内未使用的键，默认报错退出。`avwis` 同时检查 `avwisbcs.*`。致动模型始终检查 `actuator.*` 和误传的 `ibm.*` 参数。其余程序可在对应前缀下设置 `strict_unused=0`，此时只给出警告。测试程序 `avwis_contracts` 的 `contract_*` 模式允许回调读取参数，结束时默认警告，指定 `avwis.strict_unused=1` 后改为报错。

需要修改实现时，先查[模块表](../_Docs/01_模块详解.md)。[顶层 CMake](CMakeLists.txt) 管理依赖和通用入口，[cmake](cmake/) 按功能组织流动、通道、CUDA 和测试注册。早期阶段的长篇记录可在 [a8fbe70 版使用说明](https://github.com/WangZW928/HPC_matters/blob/a8fbe7089228333de08b20c1240cb67cfdc9f48e/CFD/vwis2.0/amrex_port/README.md)查阅。

## 原 VWiS 时间积分与重启

`avwis_general_flow` 的时间选项使用 `avwis.` 前缀，`avwis_nasa_bump_channel` 使用同名的无前缀选项。

| `time_scheme` | 压力与出口 | `nonlinear_solver` |
| --- | --- | --- |
| `coupled_cn`（默认） | 全压力，步中时刻。NASA 使用高 K 定压出口。 | `picard`（默认）、`anderson` |
| `vwis_cn` | 原生压力增量，步中时刻。NASA 使用四号出口。 | `newton_gmres`（显式选格式时默认）、`picard` |
| `vwis_bdf2` | 首步用原生 CN，之后在新时间端点记录压力。NASA 使用四号出口。 | `newton_gmres`（默认）、`picard` |

沿用 NASA 旧参数 `vwis_stencil=1 vwis_incremental=1` 时使用原生 CN 和 Picard。显式启用原生格式会选用 VWiS 度量。若同时给出旧开关，它们须与新选项一致。两种原生格式使用固定 `dt`，支持 `st=1`（也接受旧拼法 `St=1`）。CFL 诊断值 `cfl_dt` 和最小物理尺度 `min_spacing` 随步输出。Newton–GMRES 使用 `krylov_restart` 和 `max_linear_iterations`，全压力 Anderson 使用 `anderson_depth`，适用于 `energy_constraint=0`。旧 NASA 的 CN 离散功审计仅支持 CN 格式。

```sh
"$AVWIS_BUILD/avwis_general_flow" avwis.time_scheme=vwis_bdf2 avwis.steps=4 \
  avwis.stop_after=2 avwis.checkpoint_file=warped-chk avwis.report_file=first.json
"$AVWIS_BUILD/avwis_general_flow" avwis.time_scheme=vwis_bdf2 avwis.steps=4 \
  avwis.restart_file=warped-chk avwis.max_grid_size=3 avwis.report_file=second.json
```

NASA 完整网格示例使用四号出口预生成的 `grid.dat` 与 `initial_faces.dat`。对已有检查点使用相同网格和时间参数，并用 `restart_file` 代替 `initial_faces`。从原程序导出的零填充入口重启可显式指定 `vwis_zero_padded_restart=1`。按物理入口构造首步用 `0`。对只需零填充高 K 出口与上下 J 壁交角的原生启动，可同时设置 `vwis_zero_padded_restart=0 vwis_zero_padded_outlet_corners=1`。该选项只作用于首步旧动量项。

```sh
"$AVWIS_BUILD/avwis_nasa_bump_channel" grid=grid.dat initial_faces=initial_faces.dat \
  time_scheme=vwis_bdf2 dt=4e-5 viscosity=1e-6 steps=4 \
  pressure_preconditioner=geometric_mg vwis_zero_padded_restart=0 \
  relative_tolerance=1e-12 absolute_tolerance=1e-15 \
  pressure_relative_tolerance=1e-11 pressure_absolute_tolerance=1e-12 \
  report=channel.json compact_report=1 checkpoint_file=channel-chk
```

`steps` 是从零开始计数的绝对终点，`stop_after` 是本次运行的绝对停止步。报告记录 `initial_step`。每个已接收步包含实际 `time_scheme`、`time_coefficient`、`pressure_time`、非线性与线性迭代诊断。BDF2 序列的首步记录 `vwis_cn` 和系数 1，后续步记录 `vwis_bdf2` 和系数 1.5。NASA 非紧凑报告保留对照所需的预测通量、旧动量项、压力增量与出口各阶段数据。紧凑报告包含起点状态行，续算时该行对应检查点的已接收步。BDF2 与分段通道的紧凑报告使用 `compact-v2`。失败在日志中给出失败步与原因，完整 JSON 报告仅在成功完成本段后发布。

检查点存储有效单元与面、固定时间步及已接收压力时刻。有入口的原生续算还需要上一速度端点，BDF2 从首步起还需要上一通量端点。载入时核验网格、边界、时间格式和数据完整性，可改变分盒及 MPI 进程数。生产 `pressure_sample_time` 使用相邻的实际压力时刻插值，BDF2 启动段的第一对时刻为 `dt/2` 和 `2*dt`。生产 CSV 的 BDF2 当前压力列名为 `P_accepted`，CN 的步中压力列为 `P_half`。两者均使用 `P_aligned` 输出采样压力。

```sh
ctest --test-dir "$AVWIS_BUILD" --no-tests=error -R 'avwis_(general_restart_audit|vwis_time_restart_audit)' --output-on-failure
```

完整网格的紧凑报告可用独立审计核验。运行时设置正整数 `snapshot_interval`，保留起点、首步、周期快照和最后两步。下面的命令核验从零开始的四号出口 BDF2 运行，要求首步使用 CN，之后使用 BDF2 端点时钟，并重建快照的面通量守恒、壁面条件和压力降。

```sh
python3 -B "$AVWIS_SOURCE"/tests/vwis_time_series_audit.py \
  --inputs prepared-45x21-type4 --report channel-series.json --output channel-audit.json \
  --scheme vwis_bdf2 --solver newton_gmres --steps 1001 --dt 4e-5 \
  --ranks 1 --backend cpu --expect-zero-outlet-corners
```

完整网格重启比较使用非紧凑报告，对齐续算与同读端连续解的每个压力时刻及预测、动量和出口阶段。每次执行创建新的证据目录，保留逐段原始报告、退出码及各字段最差误差。读端 `--backend` 默认为 `cpu`，也可选 `cuda`。写端默认继承读端的后端和压力预条件。后端、压力预条件、进程数及分盒均一致时，逐字段使用 `1e-12` 门槛。跨配置比较沿用压力类字段 `1e-6`、其余字段 `1e-9` 的门槛。两种比较均以参考 L2 范数和 `1e-4` 中较大的一项作分母。

先把 `CPU_BUILD` 和 `CUDA_BUILD` 指向相应测试构建目录。下面以 CPU 写入 45×21 网格的首步检查点，再用 MPI+CUDA 及不同分盒续算。89×41 网格可改为 `--split 10`。单进程 CUDA 读端使用对应的 CUDA 可执行文件，省略 MPI 启动参数。重复比较可用 `--continuous-report` 复用本脚本生成的连续解，审计会核对报告摘要、网格、初值和读端配置。

```sh
python3 -B "$AVWIS_SOURCE"/tests/vwis_time_physical_restart.py --inputs prepared-45x21-type4 \
  --writer-exe "$CPU_BUILD/avwis_nasa_bump_channel" --writer-ranks 1 --writer-box-size 13 \
  --writer-backend cpu --writer-preconditioner normal_ldlt \
  --reader-exe "$CUDA_BUILD/avwis_nasa_bump_channel" --backend cuda --ranks 2 \
  --mpi-exec mpiexec --box-size 16 --preconditioner geometric_mg \
  --scheme vwis_bdf2 --dt 4e-5 --steps 21 --split 1 --work restart-audits
```

### 三维原生时间精度回归

默认曲面周期通道固定为 12³ 单元，原生 CN 和 BDF2 各用五档步长推进到 `T=.04`。回归比较端点速度、积分面通量以及 `.03` 处去均值的 `P_aligned`，要求每组三个连续减半档的观测阶均在 1.90–2.10。CN 在相邻实际压力中点之间插值，BDF2 先用 CN 启动，再取采样时刻的压力端点。每次执行创建新的输出子目录，记录各档命令、原始解及估阶摘要。

```sh
python3 -B "$AVWIS_SOURCE"/tests/vwis_time_refinement.py --exe "$AVWIS_BUILD/avwis_general_flow" --work time-refinement
```

`--levels 3` 仅计算前三档。CPU 默认使用 `normal_ldlt`。无 Eigen 时可选 `--preconditioner geometric_mg`。CUDA 可用 `--backend cuda`，MPI 可用 `--mpi-exec mpiexec --ranks 2`。使用 `normal_ldlt` 的三档精度回归需要串行 CPU、Eigen3 和 NumPy。两种隐式 LES 的独立回归无需 Eigen3。

平滑曲线通道上，两种隐式 LES 均可做[九档时间加密](../_Docs/verification/LES闭合与时间精度.md#九档时间加密与求解容差)。指定 `--les-time implicit --les-wall mixing_length --levels 9 --nonlinear-atol 1e-17`。最后一项仅收紧本次加密试验的动量绝对容差。

## 双壁湍流通道

`avwis_turbulent_channel` 从独立扰动计算三维湍流。`avwis_vwis_turbulent_channel` 可从已发展的面通量启动原生 CN 和 BDF2。两种路径分别输出壁面剪应力和时间序列。原生平板通道可用 `wall_damping=van_driest` 在已知驱动尺度下对比近壁阻尼，默认 `none`。交错通道的[一维能谱](tests/turbulent_channel_spectrum.py)可从多个同域检查点提取。对照 HDF5 参考谱需要 h5py。网格、重启命令、Lee–Moser 数据下载、统计时长、误差与绘图见[湍流通道与 DNS 验证](../_Docs/06_湍流通道与DNS验证.md)。

[full512 的网格、物理量与采样周期](cases/full512/inputs)可直接传给 MAC 驱动。可用进程数为 1 到壁法向单元数，允许不均分。续算时可以改变卡数和节点数。参阅[检查点和通信选项](../_Docs/06_湍流通道与DNS验证.md#多卡与跨节点续算)及[强弱扩展方法与结果](../_Docs/05_可移植性与GPU优化分析.md#多卡强弱扩展)。

## Smagorinsky 与动态 LES

在积分面通量推进器中，可对 `coupled_cn`、`vwis_cn` 或 `vwis_bdf2` 启用单相常密度 LES。`avwis_general_flow` 使用 `avwis.` 前缀，`avwis_nasa_bump_channel` 使用无前缀的同名选项。

| 选项 | 默认值 | 含义 |
| --- | --- | --- |
| `les_model` | `none` | `smagorinsky` 对应原 `-les 1`，`dynamic` 对应原 `-les 2`。 |
| `les_time` | `frozen` | `implicit` 在每次试探中重算闭合，适用于常数和动态模型。 |
| `les_wall` | `none` | `mixing_length` 限制近壁模型长度，并令无滑移壁面上的亚格子牵引为零。 |
| `les_cs2` | `0.01` | 常系数模型直接使用的无量纲 Cₛ²。 |
| `les_max_cs2` | `0.5` | 动态 Cₛ² 的无量纲上界，下界为零。 |
| `les_epsilon` | `1e-7` | 动态系数分母中的正则项，与 Germano 张量自收缩 M:M 同量纲。 |
| `les_filter` | `full` | `full` 使用三维 Simpson 测试滤波。`ik` 使用 I–K 平面滤波，网格滤波宽度为 $\Delta$ 时，测试滤波宽度为 $\sqrt[3]{5}\,\Delta$。 |
| `les_average` | `local` | `local` 使用邻域统计，原生高 K 四号出口使用 K 向三点统计。`i`、`j`、`k` 和 `ik` 分别对指定逻辑方向等权汇总原始 Germano 收缩。 |

`les_cs2` 和 `les_max_cs2` 须为有限非负数，`les_epsilon` 须为有限正数。仅 `smagorinsky` 接受非默认的 `les_cs2`，仅 `dynamic` 接受非默认的上限、正则项、滤波和平均选项。动态滤波与平均方向可独立选择。时间平均、Lagrangian 模型、IBM 和壁函数超出此实现范围。相容单元中点、全域动能约束、`audit_energy_budget` 和旧通道 `audit_discrete_work` 与 LES 互斥。

每一步从已接受的旧积分面通量重构笛卡尔速度，采用该时间层的物理边界和重启填充值，再计算 `eddy_viscosity`。VWiS 模板按原程序的面向量表达式重构速度，并用 VWiS 单元度量的 Jacobian 体积计算滤波宽度。标准格式使用物理单元体积。默认 `les_time=frozen` 在整步内固定涡黏性。`les_time=implicit` 按每次试探速度更新闭合。原生 BDF2 的首步按 CN 启动。无滑移贴体网格可选 `les_wall=mixing_length`，见[计算规则](../_Docs/03_关键算法.md#隐式更新与壁距限制)。LES 检查点记录模型及全部参数，接受改变分盒和进程数的续算，并要求 LES 配置一致。LES 检查点同时记录 VWiS 面向量重构约定，代数模型在续算首步从已存状态及历史重建。关闭 LES 的检查点沿用原格式。

```sh
"$AVWIS_BUILD/avwis_general_flow" avwis.time_scheme=coupled_cn avwis.nonlinear_solver=anderson \
  avwis.les_model=dynamic avwis.les_filter=full avwis.les_average=i \
  avwis.steps=4 avwis.report_file=les.json

"$AVWIS_BUILD/avwis_nasa_bump_channel" analytic_fixture=1 time_scheme=vwis_bdf2 \
  dt=2e-4 viscosity=0.01 steps=3 les_model=smagorinsky les_cs2=0.01 \
  pressure_preconditioner=geometric_mg report=channel-les.json
```

启用时，报告顶层的 `les` 保存实际配置。每个已接收步的 `les.time` 为模型求值的入步速度时刻。`cs2_min/max` 和 `eddy_viscosity_min/max` 汇总有效单元。`modeled_dissipation` 是物理体积积分 Σ V νₜ |S|²。`discrete_work` 是旧速度与保守 SGS 面牵引散度的离散收缩，等于 `interior_work + boundary_work`，舍入闭合误差记录为 `work_residual`。`interior_work` 含物理边界的半单元修正，`boundary_work` 用单元和虚单元的面平均速度计算，`outlet_work` 是其中的出口贡献。耗散和功均按常密度归一化，采用输入网格和速度的单位。

生产驱动可用 `avwis.les_statistics=0` 关闭逐步 LES 标量。NASA 紧凑报告保留逐步 LES 标量及常规流动快照。`wall_viscous_force` 和 `wall_shear_force` 只计分子黏性，亚格子面力另读完整报告的 `les.traction_j`。完整报告还提供旧端点单元场 `cs2`、`eddy_viscosity`、`strain_magnitude`、`stress` 和三个方向的 `traction_i/j/k`，动态模型另有未平均的 `lm`、`mm`。`stress` 为正的动量应力 2 νₜ S，分量顺序为 `xx,xy,xz,yy,yz,zz`。面牵引按正逻辑方向积分，每方向包含两端面。所有字段以分量为最外层，空间按 K、J、I 排列，I 最快。失败步的状态、历史和 LES 诊断保持在最近已接收的版本。

```sh
ctest --test-dir "$AVWIS_BUILD" --no-tests=error -R avwis_les_flow_audit --output-on-failure
```

[运行手册](../_Docs/verification/LES闭合与时间精度.md#大涡模拟)给出两种模型的三维初值与开口通道算例、[PETSc 对照](../_Docs/verification/LES闭合与时间精度.md#原生-les-逐场对照)、[时间加密](../_Docs/verification/LES闭合与时间精度.md#启用-les-后的时间精度)及[跨布局重启](../_Docs/verification/LES近壁与重启.md#真实曲线网格的-les-重启)。冻结模式在该测试中趋近一阶，[隐式模式](../_Docs/verification/LES闭合与时间精度.md#隐式-les-与近壁限制)对速度、通量和压力分别检验二阶。

### 强拉伸网格的压力增量

`vwis_cn` 和 `vwis_bdf2` 的单场压力增量在舍入尺度停滞时，可在剩余迭代预算内保留一次精炼的高低分量。常规成功步不增加输出字段。补偿步报告 `pressure_compensated_increment=true`、原限值 `pressure_residual_limit`、被拒绝的单场范数 `pressure_single_residual_l2` 和通过的组合范数 `pressure_residual_l2`。完整通道阶段报告用 `phi`、`phi_low` 保存两部分。检查点始终保存已接受的单元压力及面通量。参见[算法](../_Docs/03_关键算法.md#双分量压力增量)和[原生对照](../_Docs/verification/LES近壁与重启.md#双分量压力增量验证)。

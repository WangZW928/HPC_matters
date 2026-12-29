# 回归索引

[程序和构建开关](../README.md) · [回归结果与判读](../../_Docs/04_编译与运行.md#回归结果与判读) · [专项实验记录](../../_Docs/verification/README.md) · [物理算例](../../_Docs/07_算例与计算结果.md)

从远程计算节点运行，先按[构建指南](../../_Docs/04_编译与运行.md)配置一个 `BUILD_TESTING=ON` 的目录。测试程序由 CMake 根据 AMReX 后端和可选依赖注册。用 `ctest --test-dir "$AVWIS_BUILD" -N` 查看当前清单。

| 检查对象 | 实现 | 可用的 CTest 筛选表达式 |
| --- | --- | --- |
| 旧版命令的步数、程序选择与非法选项 | [control.dat 参数检查](test_vwis_control.py)，只预览命令。另见[五组 MPI 实算对照](../../_Docs/04_编译与运行.md#两种启动方式的实算对照) | `^avwis_control_options$` |
| 六个入口、输入拒绝、物理初值和体力、VTK、表面转换和截面 | [ApplicationTests.cmake](../cmake/ApplicationTests.cmake) | `^avwis_(input_\|flow_data\|flow_output\|bump_driver\|convert_surface\|extract_plane)` |
| 笛卡尔场、边界、投影、C3、时间推进 | [contracts](contracts/)、[CartesianTests.cmake](../cmake/CartesianTests.cmake) | `^avwis_(base_runtime_contract\|p[34568]_\|c3_\|m2_)` |
| 度量、压力、多重网格、通量与动量 | [curvilinear](curvilinear/)、[CurvilinearTests.cmake](../cmake/CurvilinearTests.cmake) | `^avwis_(p5_metric_\|general_\|compatible_\|vwis_incremental_)` |
| 实网格、分块和旧版数值对照 | [legacy_grid](legacy_grid/)、[multiblock](multiblock/)、[legacy_replay](legacy_replay/README.md)、[legacy_snes](legacy_snes/) | `^avwis_(legacy_\|multiblock_\|nasa_bump_)` |
| CN、BDF2、LES 与模型开关 | [FlowAudits.cmake](../cmake/FlowAudits.cmake)、[时间重启](vwis_time_restart_audit.py) | `^avwis_(vwis_time_\|les_\|native_)` |
| 两类通道、统计与频谱 | [Channel.cmake](../cmake/Channel.cmake)、[跨进程数重启](turbulent_channel_mpi.py) | `^avwis_(vwis_)?turbulent_channel_` |
| 浸入边界、静止及振荡圆柱、可选 EB | [ibm](ibm/)、[IBM.cmake](../cmake/IBM.cmake)、[完整轨迹及跨后端比较](../cases/ibm/README.md) | `^avwis_ibm_` |

## 运行小范围回归

```bash
cd "${AVWIS_SOURCE:?}"
bash tests/static_contract_check.sh
ctest --test-dir "${AVWIS_BUILD:?}" --no-tests=error --output-on-failure \
  -R '^avwis_(base_runtime_contract|general_restart_audit|les_contract)$'
```

静态检查覆盖关键输入和生产代码对测试头的依赖。编译、MPI 通信、数值误差和重启一致性分别由构建与运行测试核验。单张 GPU 上先串行运行 CUDA 测试，避免并发占卡影响算例自身的超时。两个 MPI 进程共用一张卡不能验证跨设备通信。

## 浸入边界回归

[致动模型](../cases/actuator/README.md)有八项通用检查。构建 `avwis_ibm_checks` 后，用 `ctest --test-dir "$AVWIS_BUILD" -R '^avwis_ibm_actuator_' --output-on-failure --no-tests=error` 单独核对气动力、网格传力、体力推进、应用、叶素动量、NREL 风轮、涡量和变转速叶尖修正。

启用 `AVWIS_IBM_TENSOR_PRESSURE` 的 CUDA 构建还应执行 `ctest --test-dir "$AVWIS_BUILD" -R '^avwis_ibm_(tensor_pressure|actuator_tensor)$' --output-on-failure --no-tests=error`。前者用独立差分模板构造右端项，后者对照三种风轮的 CG 结果，核查续算和失败处理。给 [actuator_tensor_audit.py](ibm/actuator_tensor_audit.py) 指定 `--exe "$AVWIS_BUILD/avwis_actuator_flow" --work-root "$AVWIS_RUN_ROOT" --fields`，还可用 NumPy 逐格核对末场 11 个分量。

[网格收敛分析](ibm/actuator_convergence.py)需要 NumPy 和 SciPy。`--self-test` 覆盖共同截面插值、涡量符号、相位折回、弱信号、非等比加密及混用输入时的报错。[四档网格示例](../cases/actuator/nrel5mw/README.md#比较叶尖涡的网格差异)给出运行方法。

带 NumPy 的[逐格验证和跨后端续算](../../_Docs/verification/三种致动模型与转轴反馈.md#复算方法)另行执行。[actuator_reference.py](ibm/actuator_reference.py) 的 `--fields` 核对网格合力、轴矩及功，[actuator_tip_audit.py](ibm/actuator_tip_audit.py) 的 `--fields` 从速度重算涡量与 Q。[actuator_restart.py](ibm/actuator_restart.py) 选 `--nrel --wake` 可同时检查限幅输运、展向细分、随转速变动的叶尖修正与跨后端续算。[厚叶片场](ibm/rotor_vortex.py)和[致动模型环带分析](ibm/actuator_vortex.py)各自支持 `--self-test`。参见[叶尖涡与变转速反馈](../../_Docs/verification/叶尖涡与变转速反馈.md)和[文献对照](../../_Docs/verification/NREL五兆瓦风轮与叶尖修正.md)。

日常回归和物理验收分开进行。[设计复核](../../_Docs/verification/IBM设计与代码风格复核.md)列出后端、进程数和旧版检查点对照。另可复算[等比网格阻力](../../_Docs/verification/浸入边界载荷加密.md#扩大加密范围后阻力差是否下降)、[换向步六阶段动量](../../_Docs/verification/平移圆柱动量与功.md#如何复算)和[六周期振子](../../_Docs/verification/IBM与FSI移植记录.md#受力圆柱的六周期响应)。

`avwis_ibm_checks` 负责构建可执行文件。下面先列出本次配置已注册的用例，再用 CTest 运行。只看最短的入门验证时，可把最后一行的正则改成 `^avwis_ibm_(cylinder|fsi|rotor|structure)$`。

~~~bash
cmake --build "$AVWIS_BUILD" --parallel 4 --target avwis_ibm_checks
ctest --test-dir "$AVWIS_BUILD" -N -R '^avwis_ibm_'
ctest --test-dir "$AVWIS_BUILD" -R '^avwis_ibm_' --output-on-failure --no-tests=error
~~~

CPU 的 EB 构建另测截断单元。圆柱短测含静止 3 步和振荡 16 步。完整周期和跨后端试验见[圆柱说明](../cases/ibm/README.md#圆柱完整回归)。四进程核对可在已分配的节点上用 `mpiexec -n 4 "$AVWIS_BUILD/avwis_ibm_loads"`。Python 入口如 `fsi_audit.py` 由脚本接收 `--ranks 4`，脚本自身只启动一次。

CMake 用配置时的 `Python3_EXECUTABLE` 尝试导入 NumPy。缺少它时，`swept_volume`、`swept_projection`、`swept_history` 和依赖数组计算的其他 IBM 检查不注册。要补跑这部分，指定有 NumPy 的解释器后重新配置。`--no-tests=error` 只防止筛选结果为空，核对具体覆盖范围要看 `-N` 清单。

| 目的 | CTest 名称 | 复测范围 |
| --- | --- | --- |
| 线性压力与力矩 | `avwis_ibm_pressure_loads` | 同一三棱柱的连续体、网格阶梯体和实际取压位置。三档网格各测两种压力零点 |
| 批量采样和遮挡 | `avwis_ibm_loads`、`avwis_ibm_multibody` | 两个完整批次与尾段、同体与独立物体的遮挡、多周期平移、超长路径、不可分辨的位移和多进程空采样 |
| [启动与重启](ibm/fsi_audit.py) | `avwis_ibm_fsi`、`avwis_ibm_tandem` | 检查两种结构解法、初始载荷、逐体参考面积与列顺序、方程余量、拒绝续算后未创建输出及路径冲突 |
| [面元历史恢复](legacy_replay/SURFACE_STATS.md#从静止体联合检查点续算) | `avwis_ibm_surface_restart` | 检查第 0 和第 2 步接续、损坏输入、同分块与换分块结果。跨后端另传 `--resume-exe` |
| [反力反馈](ibm/reaction_fsi_audit.py) | `avwis_ibm_reaction_fsi` | 检查强弱耦合用力时刻、BDF2 功、八格切换、初步与中途续算及冲突选项 |
| [转轴反馈](ibm/rotor_feedback.py) | `avwis_ibm_rotor_feedback` | 核对两种力矩的取值时刻、轴系功、反转、保持初速、续算与输入拒绝 |
| [转轴强耦合](ibm/rotor_implicit.py) | `avwis_ibm_rotor_implicit` | 比较固定与 Aitken 松弛的试算次数，核对接受步转矩、轴功、迭代耗尽及换分块续算。串行 CPU 另用[二分法](ibm/ShaftReference.cpp)检验首次释放的角速度 |
| [转子表面采样](ibm/rotor_sampling.py) | `avwis_ibm_rotor_sampling` | 有 NumPy 的串行 CPU 构建逐场核对三档采样距离、逐叶片力矩与功，检查越界参数和跨距离续算。另可指定 `--ranks 4 --width 72` |
| [近壁面通量增量](ibm/rotor_budget.py) | `avwis_ibm_rotor_increment` | 用 NumPy 从两步原场独立重建镜像速度、通量增量与松弛，按固壁、新开和持续连通三类面逐项核算 |
| [偏心轴压力矩](ibm/RotorPressure.cpp) | `avwis_ibm_rotor_pressure` | 三档网格上核对解析压力矩、阶梯壁面求积和压力常数平移 |
| [旋转圆柱剪切矩](ibm/RotatingShear.cpp) | `avwis_ibm_rotating_shear` | 用给定的切向速度场和圆柱解析阻力矩检查三档网格、三档采样及两种剪切重构，另核对反转和共转 |
| [圆柱从静止起转](ibm/RotatingSpinup.cpp) | `avwis_ibm_rotating_spinup` | 转速从零平滑增大。在相同的几何和网格上分别用计算速度和解析速度求取黏性矩，检查静止初场、散度与末阶段取矩 |
| [独立转轴外矩](ibm/shaft_applied.py) | `avwis_ibm_shaft_applied` | 保持期、正负外矩、轴功、两种反馈、零值与重启兼容性。串行 CPU 另用独立二分法核对释放首步 |
| [原版定速节点运动](ibm/rotor_vwis.py) | `avwis_ibm_rotor_vwis` | 三轴位姿、偏心、正反转、零转速、初始载荷、换分块续算和模式拒绝 |
| [前后两步平均矩](ibm/shaft_quadrature.py) | `avwis_ibm_shaft_quadrature` | 表面与反力矩、恒定外矩、释放前后续算、拒绝步与默认兼容。串行 CPU 另核对二分根 |
| [流体角冲量](ibm/rotor_budget.py) | `avwis_ibm_rotor_budget` | 有 NumPy 的串行 CPU 构建从相邻检查点和掩码重算各项。独立脚本也支持四进程 MPI 和单卡 CUDA |
| [轴向离散反力](ibm/axial_reaction.py) | `avwis_ibm_axial_reaction` | 有 NumPy 的串行 CPU 构建只测 32 格的静止、正反向与冲量。全窗误差趋势需另跑三档 |
| [轴向剪切解析力](../../_Docs/verification/轴向剪切载荷与功.md) | `avwis_ibm_exact_load_fast` | 有 NumPy 的串行 CPU 构建检查两档。完整三档从头运行 `exact_load.py`，省略 `--quick` |
| [运动圆柱的动量与功](../../_Docs/verification/平移圆柱动量与功.md) | `avwis_ibm_step_budget` | 有 NumPy 的串行 CPU 构建重算 64 步档。可用 `--fields` 复查 MPI 或 GPU 保留的 128 步档 |
| [静止体涡黏度和壁应力](legacy_replay/REGULAR_WALL_CN.md) | `avwis_ibm_regular_wall_restart` | 检查摩擦速度、换分块、配置及损坏文件。原版四步轨迹需另备 PETSc 观测数据 |

[反力的完整复算](../../_Docs/verification/平移反力与结构反馈.md#复算)包括两档掩码切换、检查点反算、三档解析剪切和六周期振子响应。`step_budget_audit.py --require-reaction` 拒绝缺少反力列的归档。早期只含面元载荷的文件可以省略此参数回放。`fsi_switch_restart.py --reaction --open-sweep` 需要 NumPy，先在 CPU 保存第 2 步，再在 MPI 经过切换步，最后在 CUDA 续算到第 6 步。

[转子验证](../../_Docs/verification/转子角冲量与轴功.md#复算)包括 [CPU、MPI 与 CUDA 联合续算](ibm/rotor_restart.py)和[三档起转及两档整圈统计](ibm/rotor_torque_study.py)。两者按需单独运行。默认的 `rotor_budget.py` 在慢速旋转中同时检查开闭单元和掩码保持不变的时间步。用 `--feedback --omega 0.5` 可从带初速的转轴复验离散反力矩。

[转轴强耦合复算](../../_Docs/verification/转轴强耦合与面约束分解.md#复算)给出新的脚本参数。`rotor_restart.py --implicit --persistent` 同时改变后端和分块，比较转轴状态与全场。`rotor_torque_study.py --release-against` 读取已有增量历史，按相同的释放时刻和步长对照两种反馈时序。

[采样距离和松弛的复算](../../_Docs/verification/转子采样距离与转轴松弛.md#复算)用 `rotor_torque_study.py --revolution 72 480` 读取单圈。生成轨迹时可另加 `--load-offset`。起转对照用 `--release-against` 加 `--aitken`。联合续算用 `rotor_restart.py --implicit --persistent --aitken --load-offset 1.25`。

[起转圆柱与轴功复算](../../_Docs/verification/旋转剪切与外加轴矩.md#复算)用 [spinup_audit.py](ibm/spinup_audit.py) 核对圆柱历史，整圈用 `rotor_torque_study.py --revolution 72 480 --shear-stages`。生成轨迹时可加 `--quadratic`。[rotor_stage_audit.py](ibm/rotor_stage_audit.py) 读取相邻检查点和同一步的掩码，用 NumPy 独立复算四个阶段的黏性矩。

[定速和受力转轴复算](../../_Docs/verification/VWiS风轮运动与转轴时序.md#复算)用 [rotor_vwis_study.py](ibm/rotor_vwis_study.py)检查成对的整圈和起转轨迹，用 [rotor_span.py](ibm/rotor_span.py)读取逐步检查点、掩码和 CSV。跨后端重启脚本可加 `--implicit --trapezoidal` 核对上一接受步的流体矩。原版方程对照见[旋转函数回放](legacy_replay/ROTATION_REPLAY.md)。

[逐叶片分解](ibm/rotor_face_split.py)读取 `rotor_budget.py` 保存的逐步原场，核对持续连通面的两项速度修正。[表面积分](ibm/rotor_surface_split.py)从同一目录的压力、速度和三角形重建逐片力矩。用 `--range 1:10 --range 161:170` 可核对两个窗口。需要保留各窗口前一步的检查点与 CSV。 可重复传入 `--offset`，在同一批原场上分别积分。脚本只用检查点记录的实际采样距离核对 CSV。

## MAC 通道的分布式验收

`avwis_turbulent_channel_mpi` 在 CPU MPI 构建中默认使用 3 个进程。MPI + CUDA 构建用 `-DAVWIS_TEST_CHANNEL_GPUS=P` 注册，P 为至少 2 的整数。只分配一张卡时，在 CTest 中加 `-E '^avwis_turbulent_channel_mpi$'`。下面的独立检查假设已经分配一个节点的 4 张卡，允许 Open MPI 分别启动 3、4 个进程。

~~~bash
python3 -B "$AVWIS_SOURCE/tests/turbulent_channel_mpi.py" \
  --exe "$AVWIS_BUILD/avwis_turbulent_channel" --backend CUDA \
  --ranks 4 --other-ranks 3 --nodes 1 --mpi-exec mpirun \
  --work "$(mktemp -d "${AVWIS_WORK:?}/mac-audit.XXXXXXXX")"
~~~

测试检查壁法向分层、设备 UUID、采样窗口、动量收支、完整检查点及错误输入。单卡与多卡两个方向都要通过。`--other-ranks` 另测两种并行布局之间的双向重启。更改通信方式或跨节点部署前，先读[启动与约束](../../_Docs/06_湍流通道与DNS验证.md#多卡与跨节点续算)。计时另用[扩展脚本](../benchmarks/channel_scaling.py)。

## 旧输入和脚本

使用 `avwis` 运行 `solve`、`case_*`、`benchmark_*`。使用 `avwis_contracts` 运行 `contract_*`。后者也能执行生产模式，便于逐步迁移只接受一个 `--exe` 的脚本。可在一次性的运行目录中为原来依赖 `avwis` 命令名的脚本保留兼容入口。

```bash
run=$(mktemp -d "${AVWIS_RUN_ROOT:?}/compat.XXXXXXXX")
cd "$run"
ln -s "$AVWIS_BUILD/avwis_contracts" avwis
./avwis "$AVWIS_SOURCE/inputs/p1_contract.in"
./avwis "$AVWIS_SOURCE/inputs/p1_smoke.in"
```

## 增加测试

通用进程组超时与日志捕获使用 [audit_process.py](audit_process.py)，同构的测试注册使用 [TestHelpers.cmake](../cmake/TestHelpers.cmake)。独立参考公式、网格与边界约定、单位和误差门槛留在对应审计中。新增用例应在独立运行目录写输出，拒绝输入的测试同时核对退出码、原因和原始文件完整性。

[原程序对照](legacy_replay/README.md)涉及额外的网格、PETSc 或预生成数据。离线 Python 样本通过只说明比较器工作正常。判定真实算例时要核对实际执行的两端程序、配置和输出。

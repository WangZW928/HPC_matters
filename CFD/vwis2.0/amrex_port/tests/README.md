# 回归索引

[程序和构建开关](../README.md) · [回归结果与判读](../../_Docs/04_编译与运行.md#回归结果与判读) · [专项实验记录](../../_Docs/verification/README.md) · [物理算例](../../_Docs/07_算例与计算结果.md)

从远程计算节点运行，先按[构建指南](../../_Docs/04_编译与运行.md)配置一个 `BUILD_TESTING=ON` 的目录。测试程序由 CMake 根据 AMReX 后端和可选依赖注册。用 `ctest --test-dir "$AVWIS_BUILD" -N` 查看当前清单。

| 检查对象 | 实现 | 可用的 CTest 筛选表达式 |
| --- | --- | --- |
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

`ctest --test-dir "$AVWIS_BUILD" -R '^avwis_ibm_' --output-on-failure --no-tests=error` 运行几何、插值、投影、推进、载荷和圆柱短测。CPU 的 EB 构建另测截断单元。短测为静止 3 步和振荡 16 步。跨后端或完整周期检查按[圆柱说明](../cases/ibm/README.md)运行 [cylinder_audit.py](ibm/cylinder_audit.py)。

| 目的 | CTest 名称 | 复测范围 |
| --- | --- | --- |
| [面元历史恢复](legacy_replay/SURFACE_STATS.md#从静止体联合检查点续算) | `avwis_ibm_surface_restart` | 检查第 0 和第 2 步接续、损坏输入、同分块与换分块结果。跨后端另传 `--resume-exe` |
| [轴向剪切解析力](../../_Docs/verification/轴向剪切载荷与功.md) | `avwis_ibm_exact_load_fast` | 有 NumPy 的串行 CPU 构建检查两档。完整三档从头运行 `exact_load.py`，省略 `--quick` |
| [运动圆柱的动量与功](../../_Docs/verification/平移圆柱动量与功.md) | `avwis_ibm_step_budget` | 有 NumPy 的串行 CPU 构建重算 64 步档。可用 `--fields` 复查 MPI 或 GPU 保留的 128 步档 |
| [静止体涡黏度和壁应力](legacy_replay/REGULAR_WALL_CN.md) | `avwis_ibm_regular_wall_restart` | 检查摩擦速度、换分块、配置及损坏文件。原版四步轨迹需另备 PETSc 观测数据 |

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

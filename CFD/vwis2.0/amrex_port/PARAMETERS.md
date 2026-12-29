# AVWiS 运行参数索引

[构建与首次运行](README.md#构建与首次运行) · [扭曲通道输入](examples/channel.in) · [进出口输入](examples/bump.in) · [浸入圆柱](cases/ibm/README.md)

运行格式是 `程序 [输入文件] [键=值 ...]`。命令行放在文件后面，同名键以最后一次赋值为准。文件内向量写成 `avwis.n_cell = 8 8 8`，命令行用单引号把整个赋值括起来。路径相对于启动目录解析。每次运行都建议使用空目录。

下表及各节省略了第二列指定的前缀。例如一般曲线网格用 `avwis.steps=4`，进出口通道用 `steps=4`。七个程序都支持 `-h`、`--help`。推进前默认拒绝本程序参数范围内未使用的键。致动模型始终启用检查，其余程序可设 `strict_unused=0` 改为警告。无前缀程序检查不带点的键，带前缀程序检查其负责的命名空间。AMReX 自身的参数由库处理。

| 程序 | 前缀 | 网格与分盒 | 步数 | 输出 | 保存与续算 |
| --- | --- | --- | --- | --- | --- |
| `avwis_general_flow` | `avwis.` | `n_cell`、`max_grid_size` | `steps` | `report_file`、`vtk_dir`、`field_file` | `checkpoint_file`、`restart_file` |
| `avwis_nasa_bump_channel` | 无 | `grid`、`box_size` | `steps` | `report`、`vtk_dir` | `checkpoint_file`、`restart_file` |
| `avwis` | `avwis.`，边界用 `avwisbcs.` | `n_cell`、`max_grid_size` | `run_steps` | `metadata_file`、`plot_dir` | `checkpoint_file`、`restart_file`，单进程 CPU |
| `avwis_ibm_flow` | `ibm.` | `n_cell`、`max_grid_size` | `steps` | `output`、`plot_dir` | `checkpoint`、`restart` |
| `avwis_actuator_flow` | `actuator.` | `n_cell`、`max_grid_size` | `steps` | `output`、`plot_dir` | `checkpoint`、`restart` |
| `avwis_turbulent_channel` | 无 | `nx`、`ny`、`nz`，按 y 分层 | `steps` | `report`、`samples` | `checkpoint`、`restart` |
| `avwis_vwis_turbulent_channel` | 无 | 从检查点读，`box_size` 分盒 | `steps` | `report` | `checkpoint_file`、`restart_file` |

## 一般曲线网格

`avwis_general_flow` 默认用内置扭曲通道，网格为 `6 6 6`，每盒每方向最多 4 个单元。计算 8 步，`dt=0.01`，运动黏度 `viscosity=0.01`。默认报告为 `general_flow.json`。下列参数加 `avwis.`。

| 设置 | 取值与约束 |
| --- | --- |
| `n_cell`、`max_grid_size` | 三方向各至少 3 个单元。导入网格时从文件读尺寸，若同时给出 `n_cell` 则须一致。 |
| `grid_file`、`grid_format`、`grid_topology`、`characteristic_length` | 外部网格支持 `text`、`native_binary`、`xyz`、`plot3d_text` 和 `plot3d_fortran`。默认 `text`，参考长度默认为 1。多块拼接另给拓扑文件。 |
| `periodic`、`velocity_boundary` | 默认周期标志为 `1 0 1`。六面按 x 低、高，y 低、高，z 低、高排列。周期方向两端都填 `periodic`，其余面填 `slip` 或 `no_slip`，默认静止无滑移。导入网格须显式给出两项。 |
| `initial_condition`、`initial_velocity` | 默认 `periodic_vortex`。静止用 `zero`。均匀流用 `uniform` 并给三个物理速度分量，单独给速度也会选均匀流。按面通量推进时，初速须与不透流壁相容。续算时省去这两项。 |
| `body_force` | 三个物理方向的恒定加速度，默认全零。续算须保持一致。 |
| `steps`、`stop_after`、`checkpoint_file`、`restart_file` | `steps` 是目标步号。提前停止须给新检查点目录。续算时保持网格、边界、时间格式和物理参数一致，可以更改分盒。 |
| `vtk_dir`、`field_file`、`pressure_sample_time` | VTK 目录须不存在。打开 `flow.pvts` 读取物理节点和单元速度、压力。CSV 保留逻辑索引和原列序，按 z 分片汇总。默认采样末步压力，指定时刻须在已计算压力层之间。 |
| `report_file`、`verify_rollback`、`les_statistics` | 分别控制 JSON 报告、失败步回滚自检和逐步 LES 统计。自检默认关闭，统计默认开启。 |

例如，一组沿 x 流动、y 两面滑移、x 和 z 周期的输入可写成

```ini
avwis.periodic = 1 0 1
avwis.velocity_boundary = periodic periodic slip slip periodic periodic
avwis.initial_velocity = 0.1 0 0
avwis.body_force = 0.01 0 0
avwis.steps = 4
avwis.vtk_dir = flow-vtk
```

## 曲线网格的时间格式和求解选项

本节的时间格式、迭代控制和 LES 参数也供进出口通道使用，去掉 `avwis.` 即可。原生平板通道只用其中的增量格式。以下组合在开始计算前就能确定。

| 选择 | 可以搭配 | 限制 |
| --- | --- | --- |
| `time_scheme=coupled_cn` | 默认 `nonlinear_solver=picard`，可选 `anderson` 并设 `anderson_depth` | 全压力在步中点。Anderson 要求关闭全域动能约束。 |
| `time_scheme=vwis_cn` 或 `vwis_bdf2` | 显式选原生格式时默认 `newton_gmres`，也可用 `picard`。牛顿法接受 `krylov_restart` 和 `max_linear_iterations` | 固定 `dt`，仅支持 `st=1` 或旧名 `St=1`。BDF2 用 CN 启动，第二步起压力在新端点。 |
| 一般网格的 `local_conservation=1` | `coupled_cn`、`picard`，可用 `max_initial_projection_energy_loss` 限定初始投影的相对动能损失，范围为 0 到 1 | 从单元速度投影起步。关闭 `energy_constraint`、LES 和非零体力。 |
| 一般网格的原生格式、LES 或非零体力 | 用积分面通量推进 | `local_conservation`、`energy_constraint` 和 `audit_energy_budget` 均置 0。 |

- 动量迭代用 `relative_tolerance`、`absolute_tolerance` 和 `max_iterations`。一般网格和原生平板通道另接受 `divergence_tolerance`。
- 压力求解用 `pressure_relative_tolerance`、`pressure_absolute_tolerance`、`pressure_max_iterations`。曲线网格的 `pressure_preconditioner` 支持 `diagonal`、`geometric_mg`，还可按构建选用单进程 Eigen3 的 `normal_ldlt` 或 CPU MPI 的 `boomer_amg`。
- `les_model` 取 `none`、`smagorinsky` 或 `dynamic`。常系数用 `les_cs2`，动态模型用 `les_max_cs2`、`les_epsilon`、`les_filter`、`les_average`。时间处理由 `les_time` 选择，近壁处理由 `les_wall` 选择。[各选项的默认值和平均方向](README.md#smagorinsky-与动态-les)见程序说明。
- `vwis_zero_padded_restart` 控制原生格式启动时旧动量项的边界填值。重启文件中的物理速度时刻与压力时刻可能不同，读场时分别核对 `TimeValue` 和 `pressure_time`。

## 带进出口的通道

`avwis_nasa_bump_channel` 使用无前缀参数。必填 `dt`、`viscosity`、`steps` 和 `report`。使用内置网格时设 `analytic_fixture=1`。导入网格时用 `grid`，首次运行还要给 `initial_faces`，续算时改用 `restart_file`。入口在低 K 侧，`inlet_velocity` 指定正的轴向速度，默认为 1。导入面通量须与入口和网格相容。

`box_size` 默认为 16。`stop_after`、`checkpoint_file` 和 `vtk_dir` 的用法同一般网格。建议大网格使用 `compact_report=1`，需要快照再设 `snapshot_interval`。完整报告包含逐点场，体积随网格增长。旧输入可用 `vwis_stencil` 和 `vwis_incremental`。同时给出 `time_scheme` 时，旧开关须与格式一致。仅填充出口壁角可用 `vwis_zero_padded_outlet_corners=1`，须启用原生格式且 `vwis_zero_padded_restart=0`。`audit_discrete_work` 限 CN、紧凑报告、VWiS 模板且未开启 LES 的算例。

## 笛卡尔与映射网格

`avwis` 必须给出 `avwis.mode`。常规计算选 `solve`。专用算例为 `case_lid_cavity`、`case_mapped_pressure_wave`、`case_nonlinear_taylor_green`。基准为 `benchmark_cartesian`、`benchmark_cartesian_mms`、`benchmark_physical_channel`、`benchmark_mapped_channel_reference`。

| 前缀 | 键与用法 |
| --- | --- |
| `avwis.` | `n_cell` 默认 `16 16 16`，`max_grid_size=32`，`nghost=2`。用 `is_periodic` 指定三个方向。`solve` 的笛卡尔恒等映射可用 `prob_lo`、`prob_hi` 指定三维物理范围，默认单位立方体。 |
| `avwis.` | `dt`、`run_steps`、`viscosity`、`body_force`、`final_time`、`projection_time_coefficient`。各模式使用的终止条件和投影系数不同。`solve` 默认推进 0 步。 |
| `avwis.` | `time_integrator=explicit_euler` 使用 `viscous_operator=component_laplacian`。`implicit_trapezoidal` 使用 `symmetric_stress`，可设 `implicit_max_iterations`。初场 `initial_condition` 默认 `zero`。解析 `periodic_vortex` 只适用于从头启动的隐式单位域求解。 |
| `avwis.` | `coordinates`、`mapping.type`、`mapping.scale`、`mapping.stretch`、`mapping.epsilon`、`projection.operator`、`projection.max_iterations`、`projection.diagonal_max_iterations`。特殊剪切映射还使用 `state_contract`、`pressure_contract`、`failure_contract`。见[压力波输入](inputs/mapped_pressure_wave.in)。 |
| `avwisbcs.` | 开启物理边界用 `enabled=1`，`geometry` 可取 `cartesian` 或 `mapped_orthogonal`。`lo`、`hi` 各三个名称，取 `noslip`、`moving_wall`、`slip`、`symmetry`、`inflow`、`outflow`，周期方向写 `""`。同一面只选名称或 `legacy_codes` 之一。 |
| `avwisbcs.` | `moving_wall_velocity`、`pressure`、`inlet_profile`、`inlet_target_flux`、`profile_offset`、`profile_slope_0`、`profile_slope_1`、`constrain_outlet_flux`。 |
| `avwis.` | `metadata_file`、`field_file`、`plane_file`、`history_file`、`centerline_file` 按算例选择。`solve` 支持 `checkpoint_file`、`restart_file`、`c3_pressure_plot`。恒等笛卡尔映射的 `plot_dir` 写末步 AMReX Plotfile，压力含义见随附的 `AVWiSFields.txt`。 |

方腔、部分逐点采样和笛卡尔重启需要单进程 CPU。映射算例沿用各自的物理域。旧 `vwis.`、`vwisbcs.` 前缀仅用于兼容旧输入，新增输入请使用表内前缀。

## 浸入边界

`avwis_ibm_flow` 使用 `ibm.`。普通单圆柱算例填写 `surface`、`output`、`prob_lo`、`prob_hi`、`n_cell`、`moment_center`、`steps`、`dt` 和 `reference_area`。用 `max_grid_size` 分盒。x 方向进出流，y 方向滑移，z 方向周期。`inlet_velocity` 默认 1，`viscosity` 默认 0.01。

静止物体可设 `stationary_increment`。正弦平移需给三分量 `motion_amplitude` 和正的 `motion_period`。投影由 `projection_tolerance`、`projection_max_iterations` 控制。`shear_scheme` 取 `linear_fit` 或 `quadratic`。输出 Plotfile 须同时指定 `plot_dir` 和正的 `plot_interval`。CPU 工具 `avwis_extract_plane 目录 层号 输出.csv` 可从单层 Plotfile 导出水平截面。闭合物面使用 ASCII AVS UCD，见 [STL 和 OBJ 转换方法](cases/ibm/README.md#圆柱输入和几何)。

`steps` 为绝对目标步号。用 `checkpoint` 保存联合检查点，续算时指定 `restart`，并为输出使用新路径。多体算例用 `bodies` 列出名称，再用 `ibm.<名称>.surface` 和 `ibm.<名称>.output` 分别设置物面和载荷文件。运动参数见[受力平移与重启](cases/ibm/README.md#受力平移与重启)、[串列双圆柱](cases/ibm/README.md#串列双圆柱)和[三叶片转子](cases/ibm/README.md#三叶片转子)。

## 风轮致动模型

`avwis_actuator_flow` 使用 `actuator.`。可从[致动线](cases/actuator/line.in)、[致动面](cases/actuator/surface.in)或[致动盘](cases/actuator/disk.in)选择一份输入。网格由 `prob_lo`、`prob_hi`、`n_cell` 和 `max_grid_size` 定义。用 `dt`、`steps` 推进，`center`、`radius` 和 `omega` 设置转轴位置、半径和角速度。转轴反馈、翼型表、检查点和涡量输出见[风轮算例](cases/actuator/README.md)。

## 两个平板通道入口

两个程序都使用无前缀参数。它们的检查点用途和压力时间层不同。

- `avwis_turbulent_channel` 用 `nx ny nz`、`lx lz`、`stretch` 定义网格。`retau`、`cs`、`laminar`、`perturbation`、`seed` 控制物理参数和初场。用 `dt`、`steps` 推进。稳定性检查用 `guard_interval`、`cfl_limit`、`diffusion_limit`、`divergence_limit`。统计与输出用 `spinup`、`sample_interval`、`integrate_budget`、`print_interval`、`report`、`samples`。重启用 `checkpoint`、`checkpoint_interval`、`restart`。每个 CUDA 进程绑定一张卡，`channel_gpus` 可核对卡数。`channel_gpu_aware_mpi` 和 `channel_shared_pinned` 不能同时开启。见 [full512 短测](cases/full512/README.md)。
- `avwis_vwis_turbulent_channel` 限单进程。从 MAC 导入时给 `initial_checkpoint` 和 `dt`，已有原生检查点时给 `restart_file`。其余控制包括 `steps`、`stop_after`、`checkpoint_file`、`box_size`、`sample_interval`、`progress_interval`、`report`。时间格式取 `vwis_cn` 或 `vwis_bdf2`，共用上面的非线性迭代、压力和 LES 参数。要求 `les_time=implicit`、`les_wall=mixing_length`。`wall_damping` 取 `none` 或 `van_driest`，阻尼常数固定为 26，不能设置 `wall_damping_a_plus`。

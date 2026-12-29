# 浸入圆柱的两个算例

[程序索引](../../README.md) · [算法与验证记录](../../../_Docs/09_浸入边界法.md) · [结果解读](../../../_Docs/07_算例与计算结果.md#静止与振荡圆柱)

用同一份闭合三角面分别运行[静止圆柱](static_cylinder.in)和[横向振荡圆柱](oscillating_cylinder.in)。前者检查对称性与边界通量。后者在一个周期内让固体反复覆盖和露出网格单元，检查动边界、压力投影和力矩的配合。

## 在计算节点运行

先按[远程构建指南](../../../_Docs/04_编译与运行.md#在远程计算节点运行)设置 `AVWIS_SOURCE`、`AVWIS_BUILD`、`AVWIS_RUN_ROOT` 和 `AMReX_DIR`，完成 CMake 配置。选择三维、双精度 CPU、MPI 或 CUDA 构建。`AVWIS_BUILD_IBM=ON` 是默认选项。单独构建应用无需 EB 或 `BUILD_TESTING`。

~~~bash
cmake --build "$AVWIS_BUILD" --parallel 4 --target avwis_ibm_flow
case_dir="$AVWIS_SOURCE/cases/ibm"
exe="$AVWIS_BUILD/avwis_ibm_flow"
out=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-cylinder.XXXXXXXX")
cd "$out"
python3 -B "$case_dir/make_cylinder.py" cylinder.ucd
"$exe" "$case_dir/static_cylinder.in"
"$exe" "$case_dir/oscillating_cylinder.in" ibm.plot_interval=16 ibm.plot_dir=cycle
tail -n 1 static_cylinder.csv
tail -n 1 oscillating_cylinder.csv
~~~

路径相对于运行目录解析。生成器、CSV 和绘图目录均拒绝覆盖已有结果。每次重跑使用新目录或更换输出名。MPI 构建可在分配的资源内给命令加 `mpirun -n 3`。CUDA 多进程要求每个本地进程绑定一张不同的可见卡。先核实调度器的设备映射，再选择进程数。

## 输入和几何

自备物面时，可用安装目录下的 `bin/avwis_convert_surface model.stl body.ucd`，然后指定 `ibm.surface=body.ucd`。也可以在源码目录运行 `python3 scripts/convert_surface.py model.obj body.ucd`。转换器需要 Python 3.9 或更新版本，接受 ASCII 或二进制 STL 和三角面 OBJ。它保留坐标单位和三角形绕序，检查闭合性与相邻面方向，拒绝覆盖已有文件。转换前请检查自交、外法向和尺度。

[生成器](make_cylinder.py)输出 130 个顶点、256 个三角形，横截面为外接半径 0.5 的正 64 边形。两个端盖在 `z = -2` 和 `z = 2.5`，计算域只截取中间 0.5 的跨度。端盖不参与这两个算例的载荷积分。

| `ibm.` 参数 | 本例取值 | 约定 |
| --- | --- | --- |
| `surface`、`output` | `cylinder.ucd`、各自的 CSV | ASCII AVS UCD 三角面，闭合且无自交。输入与输出使用不同文件 |
| `prob_lo`、`prob_hi` | `-2 -2 0`、`4 2 0.5` | x 低端均匀来流，高端零压力。y 两侧滑移，z 周期 |
| `n_cell`、`max_grid_size` | `48 32 4`、`16` | 三方向步长均为 0.125。改变分盒不改变物理分辨率 |
| `inlet_velocity`、`viscosity` | `1`、`0.01` | 单位密度，按来流与直径定义的雷诺数为 100 |
| `dt`、`steps` | `0.005`，静止 12 步或运动 64 步 | 第 0 行来自初始化投影。改变网格或速度后需重新选择显式步长 |
| `motion_amplitude`、`motion_period` | 静止时省略，运动时 `0 0.18 0`、`0.32` | 以参考表面为零位移，正弦平移，壁速取时间导数。每步每个方向位移不超过一个网格间距 |
| `moment_center`、`reference_area` | `0 0 0.25`、`0.5` | 力矩参考点随物体平移。参考面积取直径乘跨度 |
| `projection_tolerance`、`projection_max_iterations` | `1.e-10`、`1000` | 复算流体单元最大绝对散度。超限退出，失败步不写入 CSV |
| `plot_interval`、`plot_dir` | 上例命令行给出 `16`、`cycle` | 同时指定正整数间隔与新目录。省略两者时只写 CSV |

换用自己的表面时，点和单元编号应各自唯一，单元类型为 `tri`。每个连通面片应为可定向流形。表面必须在网格上分辨出固体与近壁流体。与 x、y 外边界至少隔一个单元，还须给载荷的两层法向采样和三线性插值留足流体空间。跨越整个 z 周期的物体应在周期两侧匹配，端盖在运动期间须严格留在域外。短于周期的物体可穿越周期接缝。多个连通部分共用一次平移和一个合载荷。

## 可选的载荷与定壁更新

- `ibm.shear_scheme=quadratic` 用壁速和两层流体速度拟合二次多项式。默认 `linear_fit` 保持原剪切力算法。此项只改变载荷计算。
- `ibm.stationary_increment=1` 在固定几何上按镜像速度增量更新强制层面通量，并按流向单元通过时间松弛。默认关闭。此项会改变流场，不能用于运动算例。

[载荷加密与长时对照](../../../_Docs/verification/浸入边界载荷加密.md)列出复测命令及适用范围。实验选项尚未通过真实圆柱载荷的空间收敛检查。

## 读输出

- `step,time` 给出初始化及每个接受步。`position_*` 是当前力矩参考点，`velocity_*` 是物体速度。振荡初始位移为零，此时横向速度最大。
- `fluid,forced,solid` 分别计数普通流体、近壁流体和固体，三者之和为 6144。`newly_covered,newly_revealed` 是相邻步的转换次数。`fallback_stencils` 汇总镜像点和露出恢复中未使用三点模板的次数。
- `projection_iterations,initial_divergence,divergence` 记录迭代数和投影前后的最大流体散度。`wall_flux_error` 是流固交界网格面上相对壁速的最大绝对体积通量误差。`inlet_flux,outlet_flux` 同取正 x 方向。
- `pressure_force_*`、`viscous_force_*` 和两组 `*_moment_*` 为流体施加给物体的力和力矩。`Cd,Cl` 用总力的 x、y 分量除以 `0.5 * inlet_velocity² * reference_area`。`wetted_area` 是实际参与积分的三角面面积。
- `cycle/plt00000` 到 `cycle/plt00064` 是五个 AMReX 单层 Plotfile，依次包含 `u,v,w,p,ib_tag,div`。始终包括初态与末态。`ib_tag=3` 为固体，可在查看流体散度时屏蔽。绘图文件不含续算历史。

## 完整回归

启用 `BUILD_TESTING=ON`，按构建指南编译测试目标后运行短测。以下完整检查使用 Python 3 标准库和实际可执行程序，输出独立目录。短测只跑 3 步静止和 16 步振荡，完整检查跑 12 步和 64 步。

~~~bash
ctest --test-dir "$AVWIS_BUILD" -R '^avwis_ibm_' --no-tests=error --output-on-failure
audit="$AVWIS_SOURCE/tests/ibm/cylinder_audit.py"
work=$(mktemp -d "$AVWIS_RUN_ROOT/ibm-audit.XXXXXXXX")
python3 -B "$audit" --exe "$AVWIS_BUILD/avwis_ibm_flow" --work "$work/reference"
~~~

以上一步的单进程结果为参考。在分配了至少三个 CPU 进程的计算节点上，让 `MPI_BUILD` 指向 MPI 构建目录。可用 `--mpi-exec` 指定启动器，用 `--mpi-numproc-flag=-np` 指定进程数选项。

~~~bash
python3 -B "$audit" --exe "$MPI_BUILD/avwis_ibm_flow" --ranks 3 \
  --work "$work/mpi3" --compare "$work/reference"
~~~

[检查脚本](../../tests/ibm/cylinder_audit.py)独立用正多边形半平面计算掩码，核对每步力、流量、对称性和运动，还检查改变力矩中心、错误配置、拒绝覆盖、压力不收敛及绘图帧。比较已有完整结果时可只传 `--work` 和 `--compare`，此时不重新运行程序。

要对照 EB，用独立 CPU 安装前缀和构建目录，按[重建依赖](../../../_Docs/04_编译与运行.md#重建依赖或迁移到新机器)将 `-DAMReX_EB=OFF` 改成 `-DAMReX_EB=ON`。在该 AVWiS 构建中执行 `ctest --test-dir "$AVWIS_BUILD" -R '^avwis_ibm_eb_reference$' -V --no-tests=error`。测试会自行生成同一圆柱并比较两种几何和压力载荷。

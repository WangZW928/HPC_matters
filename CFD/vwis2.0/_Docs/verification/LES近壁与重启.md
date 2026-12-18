# 强拉伸壁层、压力舍入与 LES 重启

[专项验证](README.md) · [编译与运行](../04_编译与运行.md) · [算例与计算结果](../07_算例与计算结果.md)

先核对高拉伸网格上压力增量的真残差，再比较长程动态 LES 与短时压降。运行以下历史脚本需要先按[原生 LES 逐场对照](LES闭合与时间精度.md#原生-les-逐场对照)准备观察构建、网格、初场与输出目录。

[细网格与压力舍入](#细网格与压力舍入) · [双分量压力增量验证](#双分量压力增量验证) · [长程动态 LES 对照](#长程动态-les-对照) · [强拉伸壁层的千步检查](#强拉伸壁层的千步检查) · [相同物理时刻的步长敏感性](#相同物理时刻的步长敏感性) · [壁距限制对瞬态压降的影响](#壁距限制对瞬态压降的影响) · [真实曲线网格的 LES 重启](#真实曲线网格的-les-重启)

> **复测条件**　文中的 `/data/avwis-env`、`/data/avwis-refactor` 与 `activate.sh` 属于历史环境。按[环境与输入](README.md#环境与输入)确认当前构建、数据和输出位置。

## 细网格与压力舍入

89×41 的五步对照将 `grid`、`inputs` 一起切换到 `official-89x41` 和 `89x41-type4`。两种模型均使用通道原初值、`--dt 1e-5` 和 `--native-pressure-relative-target 2e-12`。常数模型保留 45×21 对照的 SNES 参数。动态模型省去 `--les-3d-seed`，使用观察构建默认的 SNES 目标。两种时间格式都用 CPU、`box_size=16`、`geometric_mg` 和原始 Neumann 右端。四组共 20 步，速度、面通量、去常数压力和压降最大相对误差分别为 2.71e-15、4.30e-16、7.48e-9、9.11e-9。最大亚格子应力相对误差为 7.24e-12。动态模型的最大涡黏性约为 0.02058。

加入原生脚本的离散旋度扰动后，在同一 89×41 网格、同一步长，动态 BDF2 五步的去常数压力与压降最大相对差分别为 5.06e-9 和 4.69e-9。将原生 SNES 绝对目标从默认的 $10^{-9}$ 再收紧至 $10^{-10}$，CN 和 BDF2 的部分时间步会返回负收敛原因。此类轨迹不进入配对汇总。

下表记录 `ada7049` 中**单个双精度数存储压力增量**时的真残差失败。下节给出相同条件下保留精炼低位的结果。三例都用原生脚本的三维扰动、动态模型、CPU、`box_size=16` 和 `geometric_mg`。近壁占比是低、高 J 侧各四层单元对积分残差平方和的贡献。

| 网格与格式 | $\Delta t$ | 失败步 | 真残差 $L_2$ | 原上限 | 近壁占比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 45×21 BDF2 | 2e-5 | 3 | 2.2682e-12 | 2.1603e-12 | 93.3% |
| 89×41 CN | 1e-5 | 2 | 1.0456e-12 | 8.4331e-13 | 74.4% |
| 89×41 CN | 2e-5 | 2 | 1.8945e-12 | 1.2523e-12 | 72.7% |

以第二行为例，导出失败时的单元增量、六个面的度量和右端，独立组装完整面算子后，逐单元残差与求解器一致。在扩展精度下沿 J 做一次线松弛，按体积去均值后用全算子复算，残差为 $2.26\times10^{-13}$。将同一候选写回单个双精度数再复算，残差升到 $1.94\times10^{-12}$。这说明近壁压力差的舍入能决定本次验收结果，但不能证明所有双精度候选都无法满足上限。第一行在 CPU 三进程 `box_size=12` 和两进程共享单卡 `box_size=16` 也超限。

## 双分量压力增量验证

沿用上表的网格、算例和停止条件。[双分量增量](../03_关键算法.md#双分量压力增量)只在单场求解停滞且还有预算时使用。对 CPU 单进程，原来三次失败以及继续推进后的一次补偿，得到下列积分残差 $L_2$ 范数。

| 网格与格式 | $\Delta t$ | 步 | 被拒绝的单场 | 原上限 | 接受的双分量 | 存档独立复算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 45×21 BDF2 | 2e-5 | 3 | 2.2682e-12 | 2.1603e-12 | 1.3131e-14 | 1.3038e-14 |
| 89×41 CN | 1e-5 | 2 | 1.0456e-12 | 8.4331e-13 | 2.0707e-15 | 2.1332e-15 |
| 89×41 CN | 2e-5 | 2 | 1.8945e-12 | 1.2523e-12 | 9.9154e-15 | 9.9622e-15 |
| 89×41 CN | 2e-5 | 3 | 1.8982e-12 | 1.1919e-12 | 3.0288e-15 | 3.2092e-15 |

在完整通道阶段报告中，`phi` 和 `phi_low` 分别是通过验收的增量高、低分量。`pressure_single_residual_l2` 来自先前被拒绝的单场候选，不能用 `phi` 单独重算。`pressure_residual_limit` 是原上限，`pressure_residual_l2` 是接受的组合残差。仅补偿步带 `pressure_compensated_increment=true`。紧凑报告保留这些标量，省略增量场。

[独立复算](../../amrex_port/tests/legacy_replay/native_pressure_increment.py)从存档节点重建面度量，核对两分量归一化、体积加权均值、单元压力更新和修正通量。先检查投影前的质量相容性，再按推进器相同的规则扣除舍入常数。保存扣除前、后的两种残差。扣除后的复算值必须独立通过原上限，舍入估计只用于比较两次计算。

四种后端分别以 45×21 的 21 步和两个 89×41 的五步复演。CPU、CUDA 及两进程共享一张 RTX 3090 的 MPI+CUDA 取 `box_size=16`，三进程 CPU MPI 取 12。12 组共 124 步全部通过，其中 15 步用了补偿。补偿步的最大独立复算残差为原上限的 0.984%。单进程 CUDA 在 45×21 上用单场候选就达到了原上限。对照原 VWiS，速度、面通量、去常数压力、压降和亚格子应力的最大相对差依次为 8.24e-15、1.10e-15、5.48e-9、5.56e-9 和 6.99e-11。

另外在 89×41 上分别跑 CN、BDF2。步长 5e-6、3e-5、4e-5 各跑五步，2e-5 跑 21 步。8 组共 72 步，最大相对压降差 1.45e-8。4e-5 的 CN 单列为原生压力绝对目标 5e-12、相对目标 1e-12 的对照，其余使用 1e-11 和 2e-12。所有对照均保留原 HYPRE 右端。

以下命令沿用[原生 LES 观察构建](LES闭合与时间精度.md#原生-les-逐场对照)的 `src`、`run`、`replay`、`AVWIS_BUILD` 变量和两个可执行文件。`run` 应为本次验证目录。两档网格均使用原生脚本的三维离散旋度扰动、全滤波和局部动态系数。

~~~bash
root=/data/avwis-env
for spec in '45x21 bdf2 2e-5 21 1e-10' '89x41 cn 1e-5 5 1e-9' '89x41 cn 2e-5 5 1e-9'; do
  read -r mesh s dt steps snes <<< "$spec"
  stem=vwis_cn_projected_inlet_stage_trace
  if [ "$s" = bdf2 ]; then
    stem=vwis_bdf2_projected_inlet_diagnostic_stage_trace
  fi
  case_dir="$run/increment-$mesh-$s-$dt-$steps"
  python3 -B "$replay/native_time.py" run --work "$case_dir" \
    --native "$run/observe-$s/${stem}_les" \
    --grid "$root/g9/grids/official-$mesh/bump3dgrid.p3dfmt" \
    --inputs "$root/p01/runs/full/inputs/$mesh-type4" \
    --time-scheme "vwis_$s" --advances "$steps" --dt "$dt" \
    --les-model dynamic --les-3d-seed --native-les-mffd-error 1e-9 \
    --native-les-snes-absolute-target "$snes" --native-les-snes-relative-target 1e-13 \
    --native-pressure-absolute-target 1e-11 --native-pressure-relative-target 2e-12 &&
  python3 -B "$replay/native_time.py" audit --work "$case_dir" \
    --amrex "$AVWIS_BUILD/avwis_nasa_bump_channel" \
    --backend cpu --ranks 1 --output "$case_dir-cpu" \
    --extra pressure_preconditioner=geometric_mg --extra box_size=16 || exit 1
done
~~~

把 45×21 BDF2 的压力迭代上限从 357 改为 356，第 3 步以 `IterationLimit` 返回，没有发布报告和检查点。上限 357 时，最后一次试验通过。另将 89×41 无 LES 的 CN 压力相对、绝对容差分别收紧到 1e-14、1e-15，首步触发补偿。实际压力功与利用已发布压力独立复算的功相差 4.44e-16，低于原判据 1.73e-14。以上迭代数只对应这一构建和布局。

## 长程动态 LES 对照

将上节的 `steps` 在 45×21 上改为 1001，在 89×41 上改为 101。使用相同的离散旋度扰动。长算例的原生运行和 AMReX 对照可各加 `--timeout 7200`。下表按同一步的原生解归一化，压力先去体积均值。三组均为单进程 CPU，几何多重网格只建一次。

| 网格、格式与步长 | 对照步数 | 速度相对 $L_2$ | 面通量相对 $L_2$ | 压力相对 $L_2$ | 压降相对差 | 应力相对 $L_2$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 45×21 BDF2，2e-5 | 1001 | 3.42e-14 | 3.97e-14 | 2.23e-8 | 2.66e-8 | 3.60e-12 |
| 89×41 CN，1e-5 | 101 | 5.27e-15 | 1.09e-15 | 2.04e-8 | 2.02e-8 | 5.55e-11 |
| 89×41 CN，2e-5 | 101 | 1.09e-14 | 1.22e-15 | 1.09e-8 | 1.18e-8 | 2.79e-11 |

**两种原生求解精度须分开记录。** 45×21 使用上节参数。89×41 两行均将 `--native-les-snes-absolute-target` 和 `--native-les-mffd-error` 设为 `1e-10`。原 HYPRE 右端、压力容差和 AMReX 控制保持不变。每档对比时固定原来的 AMReX 整段输出及其 SHA-256，仅重新运行 PETSc 并对整个序列调用同一套逐场检查。

89×41 在上述两个参数均为 1e-9 时，步长 1e-5 和 2e-5 分别从第 74 和 47 步出现局部 $C_s^2$ 超限。按原生峰值归一化的最大误差分别为 1.96e-8、1.51e-7，超过 1e-8。第二档最后三步的旧动量率与亚格子项也超限。两条旧轨迹单独保留。每档各抽取 30 步，用同一独立算子分别计算两边已接受速度场上的动态系数。各自与本程序的最大绝对差小于 4.5e-13，独立算子也复现了两条速度轨迹间的系数差。收紧原生求解后，两档的峰值归一化误差分别降至 1.39e-9、5.93e-9，全部 202 步通过。

45×21 第 3 步使用补偿。逐步完整报告和紧凑报告共有 11011 项 LES 标量，以及七个推进后快照的 35 个速度、压力与面通量数组，均逐值相等。另在两档网格上测试补偿后写入检查点再更换分盒。单进程写出、四进程读取的 45×21 BDF2 用例中，写入段第 3 步需要低分量，四进程连续参考不需要。恢复后仍通过组合增量和端点检查。共 8 组补偿后重启，覆盖 48 个时间步、1776 项比较。压力增量和端点压力的最大归一化差分别为 1.24e-8 和 2.55e-10。

## 强拉伸壁层的千步检查

用上节相同的初始面通量，在 AMReX 上各推进 1001 步。对照原程序的时间窗限定在上节所列步数内。这里的 `initial_faces.dat` 取自各自的 `case_dir/native` 目录。下例选用 89×41 的 CN。改用 45×21 时同时切换步长、时间格式和输入目录。

~~~bash
mesh=89x41
dt=2e-5
method=vwis_cn
inputs="$root/p01/runs/full/inputs/$mesh-type4"
case "$mesh/$method" in
  89x41/vwis_cn)   seed="$run/increment-$mesh-cn-$dt-5/native/initial_faces.dat" ;;
  45x21/vwis_bdf2) seed="$run/increment-$mesh-bdf2-$dt-21/native/initial_faces.dat" ;;
  *) exit 1 ;;
esac
out="$run/long-$mesh-$method-$dt"
mkdir "$out" || exit 1
"$AVWIS_BUILD/avwis_nasa_bump_channel" grid="$inputs/grid.dat" \
  initial_faces="$seed" box_size=16 steps=1001 dt="$dt" viscosity=1e-6 \
  time_scheme="$method" nonlinear_solver=newton_gmres \
  vwis_stencil=1 vwis_zero_padded_restart=0 vwis_zero_padded_outlet_corners=1 \
  les_model=dynamic pressure_preconditioner=geometric_mg \
  relative_tolerance=1e-13 absolute_tolerance=1e-15 \
  pressure_relative_tolerance=1e-12 pressure_absolute_tolerance=1e-13 \
  compact_report=1 snapshot_interval=200 checkpoint_file="$out/chk" report="$out/run.json" &&
python3 -B "$src/tests/vwis_time_series_audit.py" --inputs "$inputs" \
  --report "$out/run.json" --output "$out/audit.json" --scheme "$method" \
  --solver newton_gmres --steps 1001 --dt "$dt" --backend cpu --ranks 1 \
  --expect-zero-outlet-corners --les-model dynamic --les-seed "$seed"
~~~

| 网格与格式 | $\Delta t$ | 补偿步 | 最大散度 | 动能相对变化 $(K_f-K_0)/K_0$ | 末步压降 |
| --- | ---: | --- | ---: | ---: | ---: |
| 45×21 BDF2 | 2e-5 | 3 | 2.633e-11 | −2.7482e-6 | 0.0456471 |
| 89×41 CN | 1e-5 | 2 | 2.059e-11 | +2.1317e-6 | 0.0502414 |
| 89×41 CN | 2e-5 | 2、3 | 4.604e-11 | +2.7320e-6 | 0.0424986 |

每条轨迹完成 1001 次投影，构建一次几何多重网格并复用 1000 次。最大质量不平衡为 3.56e-15，最大亚格子功闭合误差为 8.89e-15。每步亚格子净功均为负。开口通道还存在压力功和进出口能量输运。两档 CN 的末时刻不同，表中末步压降不用于判断时间精度。

## 相同物理时刻的步长敏感性

在 89×41 的动态 LES 算例上，以 4e-5、2e-5、1e-5 三档步长运行 CN。补跑最粗一档时沿用上节 2e-5 的 `seed`，另设输出目录，指定 `steps=201 dt=4e-5 snapshot_interval=100`，审计参数也改为 `--steps 201 --dt 4e-5`。三档初始面通量文件的 SHA-256 相同。

每格列出粗档与中档、中档与细档的相对差，分母取该对中较细一档的范数或绝对值。速度用体积加权 $L_2$，面通量用 $L_2$，周期公共面只计一次。压降由相邻两个半步线性插值到速度时刻。亚格子功和耗散取以该时刻为起点的下一步。

| 物理时刻 | 速度 | 面通量 | 压降 | 亚格子功 | 模型耗散 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.004 | 2.66e-4 → 5.04e-5 | 1.42e-5 → 8.68e-6 | 11.01% → 3.89% | 19.54% → 6.61% | 0.381% → 0.358% |
| 0.008 | 2.19e-4 → 4.82e-5 | 1.20e-5 → 8.59e-6 | 6.44% → 1.85% | 12.75% → 3.37% | 0.297% → 0.308% |

用两次加密的压降绝对差之比取 $\log_2$，两个时刻的表观阶分别为 1.44 和 1.77。后一个时刻的耗散差略有增大，尚无统一的渐近阶。上表衡量 AMReX 对时间步长的敏感性。与原程序的误差按[相同步长、相同时间层](#长程动态-les-对照)另算。

## 壁距限制对瞬态压降的影响

沿用上表的 89×41 初态和解算容差，重复三档 CN。依次取 `steps=201,401,801`，`snapshot_interval=100,200,400`。每个速度端点后多走一步，用相邻两个半步压力插值。三组初始面通量 SHA-256 均为 `2cdf5439436349ea1c402b5b93b78dce87d3eb6dc95f27354bee090bfc88b4d6`。这份初态与千步稳定性检查的离散旋度种子分开保存。

| 设置与时刻 | 粗档压降 | 中档压降 | 细档压降 | 相邻两档相对差 |
| --- | ---: | ---: | ---: | ---: |
| 冻结且未限壁距，0.004 | 0.055895129 | 0.062810617 | 0.065353954 | 1.101e-1 → 3.892e-2 |
| 冻结且未限壁距，0.008 | 0.048885978 | 0.052248882 | 0.053235878 | 6.436e-2 → 1.854e-2 |
| 冻结且限壁距，0.004 | 0.022987310 | 0.022987277 | 0.022987263 | 1.462e-6 → 6.018e-7 |
| 冻结且限壁距，0.008 | 0.021471508 | 0.021471484 | 0.021471473 | 1.118e-6 → 5.187e-7 |
| 隐式且限壁距，0.004 | 0.022987296 | 0.022987269 | 0.022987259 | 1.157e-6 → 4.437e-7 |
| 隐式且限壁距，0.008 | 0.021471495 | 0.021471478 | 0.021471470 | 8.178e-7 → 3.680e-7 |

对照中间两行可见，仅加入壁距限制已使压降的步长敏感性大幅降低，压降幅值也改变了。进一步启用隐式更新后，压降的相邻差还有所减小。两个时刻的速度与通量都维持约一阶。这里没有该网格的物理压降真值，不能由步长敏感性推断物理准确度。只开隐式更新、保留未限制的壁面模型时，三档步长均在第 1 步报告 `LinearFailure`，压力求解次数为 0。步长 `1e-5` 时把线性迭代上限从 200 提到 600 仍失败。强拉伸无滑移壁优先采用 `les_time=implicit les_wall=mixing_length`。

**壁面定位。** 在同一旧端点提取低、高 J 两侧共 1408 个壁面的流体侧速度 $u_c$、镜像速度 $u_g$ 以及正逻辑方向的积分亚格子牵引 $T_f$。记低壁 $\sigma=-1$、高壁 $\sigma=1$。流体侧单元获得的面力功分解为

$$
\sigma u_c\cdot T_f
=\tfrac{\sigma}{2}(u_c-u_g)\cdot T_f
+\tfrac{\sigma}{2}(u_c+u_g)\cdot T_f.
$$

第一项属于壁相邻的半个单元。第二项是物理壁面功，静止无滑移壁满足 $u_g=-u_c$，所以为零。未限制时，第一项在低、高两壁分别为 −4.050831 和 −0.062534，合计占旧端点全部亚格子离散功 −4.118271 的 99.88%。限制后两壁亚格子牵引为零，全部亚格子离散功为 −0.004539。两次全域最大涡黏性都约为 0.02058。仅检查最大值无法识别薄层中的应力集中。

## 默认选项的兼容性

以 `0921a3b` 为基线，45×21 凸起网格取相同的三维扰动、步长 $10^{-5}$、CN 和 BDF2。分别省略 LES、选择常数模型及动态模型，保持原有的默认时间和壁面处理。每个组合运行 7 步，比较 6 个场快照，以及各步的非线性残差、散度、模型功和耗散。CPU 与双进程 MPI 共 12 对，排除计时字段后报告逐值相同。CUDA 和双进程 MPI+CUDA 共 12 对，速度、面通量、压力和模型功的最大相对差依次为 5.64e-15、3.01e-14、3.31e-10 和 3.13e-13。压力上限为 1e-6，其他物理量为 1e-9。

## 关闭模型的回归

以引入 LES 前的 `af7a176` 为基准。在 CPU、MPI、CUDA、MPI+CUDA 各取五条轨迹，分别省略模型参数和显式设置 `les_model=none`。共 40 条轨迹、208 步。另用五组 v1 或 v2 检查点在 CPU 恢复 16 步。排除预条件器计时和重启带来的缓存计数差异后，物理场、阶段量和已接受的时间历史均与基准一致。27 份场数据 CSV 逐字节一致。

单独复算旧端点模型时，在 45×21 上对四个后端各取 12 条三步轨迹。固定已接受端点的涡黏性，独立组装隐式方程的最大缺陷为 $4.62\times10^{-15}$。故意改用试探速度重算涡黏性后，缺陷至少为 $2.94\times10^{-8}$。这个反例用于核验 `les_time=frozen`。`les_time=implicit` 要求在每个试探状态重算闭合。

## 真实曲线网格的 LES 重启

[重启审计](../../amrex_port/tests/vwis_time_physical_restart.py)在同一物理时钟上运行写入段、续算段和连续参考。开启 LES 时，须同时给出模型和[三维种子](LES闭合与时间精度.md#三维扰动与千步演化)。脚本将模型参数、初值哈希、网格和求解器设置写入运行记录。读取旧的连续报告时也会验证这些条件。例中由三个 MPI 进程写，四个进程读取，第一步 CN 启动后立即保存历史。

~~~bash
(
  source /data/avwis-env/activate.sh mpi
  python3 -B "$src/tests/vwis_time_physical_restart.py" \
    --inputs "$inputs" --les-seed "$run/seed.dat" --les-model dynamic \
    --reader-exe "$AVWIS_BUILD/avwis_nasa_bump_channel" \
    --backend cpu --box-size 17 --mpi-exec mpiexec --ranks 4 \
    --mpi-args="--bind-to none" --writer-ranks 3 --writer-box-size 13 \
    --scheme vwis_bdf2 --dt 4e-5 --steps 7 --split 1 \
    --preconditioner geometric_mg --work "$run/restart"
)
~~~

每步核验一次模型时钟、系数极值和场形状。由旧速度及三个方向的面牵引独立求和复算离散功，由单元涡黏性、应变率和物理体积复算耗散。对照写入段和续算段的 18 组流场及阶段量，另核对常数模型的 17 项或动态模型的 19 项诊断。更换分盒时，模型场的差值范数除以 $\max(10^{-4},\|x_{\rm ref}\|_2)$，上限为 $10^{-9}$。离散功另考虑内部功和边界功的量级。

在 45×21 和 89×41 两档上选取六组配置，覆盖常数、动态、I–K 滤波以及沿 I 或 I–K 平均的系数。三进程 MPI 写入，分别由单进程 CPU、四进程 MPI、单卡 CUDA 和两进程共享单卡的 MPI+CUDA 读取，共 24 组。先与读端连续运行比较，再把写入段与恢复段拼接，与同一条单进程 CPU 参考轨迹逐步核对。152 个时间步、5512 项比较全部通过。速度及面通量、压力、LES 量的最大归一化差分别为 2.41e-14、2.20e-10、1.96e-12。压力增量的最大归一化差为 1.56e-8，低于跨布局压力类量的 1e-6 限值。

## 本轮回归范围

以下两批计数对应当时的 LES 版本。较新的结构调整与多卡测试见[编译与运行](../04_编译与运行.md#回归结果与判读)。

在双精度锁定环境中，CPU 124 项、MPI 146 项和启用 HYPRE 的 MPI 149 项 CTest 全部通过。禁用 Eigen 的 ASan/UBSan 构建另跑 7 项 LES 与通道测试，全部通过。离线 Python 测试为 171 项，其中 7 项核验能谱提取、波数截断和输入一致性。使用固定版本的 DNS 剖面另跑 25 项。该版已完成下述 CUDA 专项检查，单卡 CUDA 和 MPI+CUDA 全套 CTest 尚未复跑。生产算例的时间步数与各个测试程序的计数分别报告。

使用 `compute-sanitizer --tool memcheck --error-exitcode 91 --leak-check full` 分别检查 `avwis_les_contract`、`avwis_turbulent_channel_contract`、交错通道的 5 步和原生通道的 2 步。后两项使用 $19\times18\times13$ 的非整齐网格，原生采用动态模型、BDF2 和多盒布局。原生 2 步先以默认模式检查，再在引入 Van Driest 的版本上开启阻尼重复整套检查。两轮的四项均为 0 个错误、0 字节泄漏。

复跑 Python 测试时，从 `amrex_port` 目录执行下方三条离线发现命令。下载并校验[两份 DNS 文件](../06_湍流通道与DNS验证.md#复现流程)后，另外执行以下命令。`work` 沿用通道算例的目录。

~~~bash
python3 -B tests/turbulent_channel_dns_test.py "$work/dns"
python3 -B tests/vwis_turbulent_channel_dns_test.py "$work/dns"
~~~

### 引入隐式 LES 前的回归

在当时各构建目录分别运行 `ctest --test-dir "$AVWIS_BUILD" --output-on-failure --no-tests=error`。CPU 114 项、MPI 137 项、CUDA 98 项、MPI+CUDA 128 项，共 477 项全部通过，无跳过。MPI+CUDA 的多个进程共享一张 RTX 3090。另有 24 项 HYPRE、20 项禁用 Eigen、20 项 ASan/UBSan 专项测试通过。CUDA 的 LES 与压力求解测试通过 Compute Sanitizer 的 memcheck。

当时在 `amrex_port` 目录执行下列三条命令，112 项 Python 测试全部通过。另有 9 组静态检查通过。定压与四号出口各构造 28 份损坏报告，审计全部拒绝。

~~~bash
python3 -B -m unittest discover -s tests -p 'test_*.py'
python3 -B -m unittest discover -s tests -p '*_test.py'
python3 -B -m unittest discover -s tests/legacy_replay -p '*_test.py'
~~~

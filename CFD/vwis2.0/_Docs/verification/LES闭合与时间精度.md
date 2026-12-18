# LES 闭合、逐场对照与时间精度

[专项验证](README.md) · [编译与运行](../04_编译与运行.md) · [算例与计算结果](../07_算例与计算结果.md)

原程序对照使用旧端点冻结的涡黏性。时间精度实验固定空间网格，在每次非线性试探中重新计算闭合。两组结果对应不同算法，比较时先核对时间策略、滤波、平均方向和壁面选项。

[快速检查](#快速检查) · [三维扰动与千步演化](#三维扰动与千步演化) · [原生 LES 逐场对照](#原生-les-逐场对照) · [原生 LES 对照结果](#原生-les-对照结果) · [启用 LES 后的时间精度](#启用-les-后的时间精度) · [隐式 LES 与近壁限制](#隐式-les-与近壁限制) · [九档时间加密与求解容差](#九档时间加密与求解容差)

> **复测条件**　文中的 `/data/avwis-env`、`/data/avwis-refactor` 与 `activate.sh` 属于历史环境。按[环境与输入](README.md#环境与输入)确认当前构建、数据和输出位置。

## 大涡模拟

[模型选项](../../amrex_port/README.md#smagorinsky-与动态-les)适用于 `avwis_general_flow` 和 `avwis_nasa_bump_channel`。前者的每个选项加 `avwis.` 前缀，后者直接写参数名。默认 `les_model=none`。原生复演采用旧端点冻结，改善时间精度时见[隐式 LES 与近壁限制](#隐式-les-与近壁限制)。完整公式见[亚格子应力与离散功](../03_关键算法.md#亚格子应力与离散功)，旧端点、重启与失败处理见[数据流](../02_数据流与求解流程.md#les-在一次隐式推进中的位置)。

### 快速检查

在并行云的锁定环境中运行。新工作目录用于存放本次输出。AMReX 的 CPU、MPI 和 CUDA 构建分别激活，MPI+CUDA 的环境见[多重网格说明](压力与局部守恒.md#分布式几何多重网格)。

~~~bash
cd /data/avwis-env
source ./activate.sh cpu
src=/data/avwis-refactor/CFD/vwis2.0/amrex_port
run=$(mktemp -d "$PWD/les-check.XXXXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cmake --build "$AVWIS_BUILD" -j2 --target avwis_general_flow \
  avwis_nasa_bump_channel avwis_les_contract
ctest --test-dir "$AVWIS_BUILD" --no-tests=error --output-on-failure \
  -R '^avwis_les_'
"$AVWIS_BUILD/avwis_general_flow" \
  "avwis.n_cell=12 12 12" avwis.max_grid_size=6 \
  avwis.time_scheme=vwis_bdf2 avwis.nonlinear_solver=newton_gmres \
  avwis.pressure_preconditioner=geometric_mg \
  avwis.les_model=dynamic avwis.les_filter=full avwis.les_average=i \
  avwis.viscosity=.01 avwis.dt=.005 avwis.steps=6 \
  avwis.report_file="$run/flow.json" avwis.field_file="$run/flow.csv"
~~~

常数模型用 `les_model=smagorinsky les_cs2=0.01`。动态模型可独立选择 `les_filter=full|ik` 和 `les_average=local|i|j|k|ik`。`les_max_cs2=0.5` 与 `les_epsilon=1e-7` 是动态模型的默认值。`les_statistics=0` 仅用于生产驱动，省去报告中的逐步 LES 标量。启用 LES 时不要同时请求 `local_conservation`、`energy_constraint`、`audit_energy_budget` 或 `audit_discrete_work`。

### 三维扰动与千步演化

使用完整、未抽样的 NASA 45×21 凸起网格和五个跨向节点。以下输入由前文的完整网格准备步骤生成。[三维初值脚本](../../amrex_port/tests/vwis_les_seed.py)将边上的势取离散旋度，加到有向积分面通量上。核对跨向周期缝、无滑移壁、入口与出口、各截面流量和单元散度。输出文件名须为新路径。两个模型都从相同的扰动场启动。

~~~bash
inputs=/data/avwis-env/p01/runs/full/inputs/45x21-type4
python3 -B "$src/tests/vwis_les_seed.py" --inputs "$inputs" \
  --output "$run/seed.dat"
for model in smagorinsky dynamic; do
  if [ "$model" = dynamic ]; then
    dt=4e-5
    interval=100
  else
    dt=1e-6
    interval=200
  fi
  for scheme in vwis_cn vwis_bdf2; do
    dest="$run/$scheme-$model"
    mkdir "$dest"
    "$AVWIS_BUILD/avwis_nasa_bump_channel" \
      grid="$inputs/grid.dat" initial_faces="$run/seed.dat" box_size=16 \
      time_scheme="$scheme" nonlinear_solver=newton_gmres vwis_stencil=1 \
      vwis_zero_padded_restart=0 vwis_zero_padded_outlet_corners=1 \
      pressure_preconditioner=geometric_mg \
      relative_tolerance=1e-13 absolute_tolerance=1e-15 \
      pressure_relative_tolerance=1e-12 pressure_absolute_tolerance=1e-13 \
      les_model="$model" viscosity=1e-6 steps=1001 dt="$dt" \
      compact_report=1 snapshot_interval="$interval" \
      report="$dest/run.json" checkpoint_file="$dest/chk" &&
    python3 -B "$src/tests/vwis_time_series_audit.py" \
      --inputs "$inputs" --report "$dest/run.json" --output "$dest/audit.json" \
      --scheme "$scheme" --solver newton_gmres --steps 1001 --dt "$dt" \
      --backend cpu --ranks 1 --expect-zero-outlet-corners \
      --les-model "$model" --les-seed "$run/seed.dat" || exit 1
  done
done
~~~

CPU 的四条轨迹各构建一次压力预条件器并复用 1000 次。逐步质量不平衡的绝对值不超过 $3.56\times10^{-15}$，亚格子应力的离散功闭合误差不超过 $5.12\times10^{-13}$。每一步的亚格子力净功均为负。紧凑报告中的 `wall_viscous_force` 和 `wall_shear_force` 仍是分子黏性估计。要取亚格子面力，应读完整报告中的 `les.traction_j`，并核对其旧时间层。

| 闭合 | 时间格式 | $\Delta t$ | 最大散度 | 总动能相对初值变化 | 末步压降 |
| --- | --- | ---: | ---: | ---: | ---: |
| 常数 | CN | 1e-6 | 4.32e-10 | +0.05085% | 20.3881 |
| 常数 | BDF2 | 1e-6 | 4.27e-11 | +0.05064% | 20.8822 |
| 动态 | CN | 4e-5 | 4.62e-11 | −0.001152% | 0.0587114 |
| 动态 | BDF2 | 4e-5 | 2.46e-11 | −0.001105% | 0.0586062 |

这是开口通道。动能变化含入口、出口与压力做功。两种模型的终止时刻分别为 0.001001 和 0.04004，表中末步压降不可直接用来估计模型间误差。CN 和 BDF2 的压力时刻也有半步差。常数模型在拉伸的近壁层很敏感，$\Delta t=10^{-5}$ 的 CN 在第 142 步线性求解失败，BDF2 在第 202 步的最大散度为 $1.093\times10^{-9}$，超过 $10^{-9}$。这些步骤均未接受。表内步长仅适用于本次核验，不能据此推断充分发展湍流的网格无关统计。

在另一组 12³ 无外部通量的弯曲周期通道上，$\Delta t=0.005$、$\nu=0.01$ 的四个组合分别推进 1001 步。动能单调下降，最大散度 $6.82\times10^{-16}$，亚格子功闭合误差小于 $3.39\times10^{-21}$。

### 原生 LES 逐场对照

按[原生观察构建](../../amrex_port/tests/legacy_replay/README.md#native-les-and-sgs-traction-replay)从 CN 与诊断 BDF2 的时间复演构建生成两个观察程序。保留 PETSc SNES、HYPRE、原入口诊断和真实四号出口。这里的 21 步用原生压力原始右端，未启用单独的右端去均值诊断。以下示例使用服务器保留的时间复演基构建，`build` 指向新目录。

~~~bash
replay="$src/tests/legacy_replay"
base=/data/avwis-env/p01/runs/time/rebuilt
grid=/data/avwis-env/g9/grids/official-45x21/bump3dgrid.p3dfmt
source /data/avwis-env/p6/petsc/activate.sh
for s in cn bdf2; do
  build="$run/observe-$s"
  stem=vwis_cn_projected_inlet_stage_trace
  if [ "$s" = bdf2 ]; then
    stem=vwis_bdf2_projected_inlet_diagnostic_stage_trace
  fi
  python3 -B "$replay/native_les_build.py" \
    --base "$base/$s-full/$stem" --build "$build" --jobs 2 || exit 1
  for model in smagorinsky dynamic; do
    case_dir="$run/native-$s-$model"
    if [ "$model" = smagorinsky ]; then
      extra=(--dt 1e-5 --native-pressure-relative-target 1e-12
             --native-les-snes-relative-target 3e-15)
    else
      extra=(--dt 4e-5 --native-pressure-relative-target 2e-12
             --native-les-snes-relative-target 1e-13 --les-3d-seed)
    fi
    python3 -B "$replay/native_time.py" run --native "$build/${stem}_les" \
      --grid "$grid" --inputs "$inputs" --work "$case_dir" \
      --time-scheme "vwis_$s" --les-model "$model" --advances 21 \
      --native-les-mffd-error 1e-9 --native-les-snes-absolute-target 1e-10 \
      --native-pressure-absolute-target 1e-11 "${extra[@]}" &&
    python3 -B "$replay/native_time.py" audit --work "$case_dir" \
      --amrex "$AVWIS_BUILD/avwis_nasa_bump_channel" \
      --output "$case_dir-cpu" --backend cpu --ranks 1 \
      --extra pressure_preconditioner=geometric_mg --extra box_size=16 || exit 1
  done
done
~~~

常数模型采用原通道初值。动态模型使用原生对照脚本的三维扰动，和上节长期试验的扰动分别生成、各自配对。原入口修正、HYPRE 粗层设置与 BDF2 的启用范围沿用[时间对照](原生时间推进.md#原程序时间推进对照)。观察构建还初始化未启用的探针指针，移除无效的未初始化权重读取，并记录控制项、构建补丁和场文件的 SHA-256。原 VWiS 工作树保持不变。

单看求解器返回码不足以验收。初测约 $2\times10^{-15}$ 的面通量差在首层壁面附近可造成约 $2\times10^{-10}$ 的速度差。将两组已接受的状态送进同一个独立动量算子，复现了旧动量率超限。上面的参数收紧了原生非线性和线性停止条件。比较时仍要求旧动量率相对误差不超过 $10^{-9}$。模型场同时检查相对 $L_2$ 和按原生峰值归一化的最大误差，门槛均为 $10^{-8}$。对于零参考场要求零误差。

### 原生 LES 对照结果

45×21 网格共四条原生轨迹，每条 21 步。每条轨迹分别与单进程 CPU、三进程 MPI、单卡 CUDA 及两进程 MPI+CUDA 对齐。MPI 使用 `box_size=12`，其余三种使用 16。MPI+CUDA 的两个进程共享同一张 RTX 3090。四条原生轨迹共 84 步，合计 336 个配对时间步。下表取所有配对时间步中的最大误差。除压降和最后一行外，均为相对 $L_2$ 范数。

| 比较量 | 最大误差 |
| --- | ---: |
| 单元笛卡尔速度 | 5.61e-14 |
| 有向面通量 | 1.34e-14 |
| 去除常数后的压力 | 4.47e-9 |
| 压降相对差 | 4.35e-9 |
| 旧动量率 | 6.44e-10 |
| 旧压力梯度 | 1.56e-9 |
| 预测面通量 | 2.73e-13 |
| 动态系数 $C_s^2$ | 1.59e-11 |
| 涡黏性 | 1.63e-10 |
| 单元亚格子应力 | 5.28e-10 |
| 三个方向的亚格子面牵引 | 6.44e-10 |
| 各模型场按原生峰值归一化的最大绝对误差 | 1.75e-9 |

两端的最大散度分别为 $4.63\times10^{-10}$（原生）和 $4.08\times10^{-10}$（AMReX）。AMReX 报告的压力真残差与该步上限之比最高为 0.996853。原生亚格子应力对照使用旧端点，压力按对应时间层比较。上表验证两种离散实现的一致性，未给出湍流统计量的实验误差。

### 启用 LES 后的时间精度

在固定的 $12^3$ 三维曲线网格上，取 $\nu=0.01$。分别用 8、16、32、64、128、256、512、1024、2048 步推进到 $t=0.04$。速度和通量比较末态，压力统一取 $t=0.03$，其中 CN 用相邻两个半时间层插值。脚本核对每一步的求解状态、模型求值时刻、功闭合和边界条件。

~~~bash
for model in smagorinsky dynamic; do
  python3 -B "$src/tests/vwis_time_refinement.py" \
    --exe "$AVWIS_BUILD/avwis_general_flow" \
    --work "$run/refine-$model" --backend cpu \
    --les-model "$model" --preconditioner geometric_mg --timeout 420 || exit 1
done
~~~

令 $d_N$ 为 $N$ 步和 $2N$ 步的同一物理场之差的均方根。九档均须有限，相邻差严格递减且大于最粗档该场均方根的 $512\,\epsilon_{\rm mach}$ 倍。脚本输出全部七个 $\log_2(d_N/d_{2N})$，仅对最后一组 512、1024、2048 步检验 $[0.8,1.2]$。CPU 双精度结果如下。

| 闭合 | 时间格式 | 速度 | 面通量 | 压力 |
| --- | --- | ---: | ---: | ---: |
| 常数 | CN | 1.0258 | 1.0248 | 1.0266 |
| 常数 | BDF2 | 1.0268 | 1.0257 | 1.0083 |
| 动态 | CN | 1.0994 | 1.0948 | 1.0236 |
| 动态 | BDF2 | 1.0910 | 1.0851 | 0.9950 |

**使用默认的旧端点冻结时，两种闭合的整步观测阶都趋近一阶。** 原 VWiS 在已接受的旧速度上计算涡黏性，并在随后的隐式迭代中保持不变。由此产生的时间滞后在细步长下占主导。关闭 LES 时仍使用原有的三档或五档二阶判据。无 LES 的 8 至 128 步基准观测阶为 1.9915–2.0077。

### 隐式 LES 与近壁限制

`les_time` 和 `les_wall` 可分别选择。原程序复演保留默认组合。选择下表的非默认项时，检查点使用 v4。读取端必须选择相同的两项设置。关闭 LES 时不要设置这两个参数。

| 选项 | 默认行为 | 可选行为 |
| --- | --- | --- |
| `les_time` | `frozen` 复用旧速度的涡黏性 | `implicit` 按当前试探速度重算闭合 |
| `les_wall` | `none` 沿用内侧涡黏性 | `mixing_length` 按[投影壁距](../03_关键算法.md#隐式更新与壁距限制)限制模型长度，无滑移壁上的亚格子面力为零 |

在上文的锁定环境中，按同样的 $12^3$ 网格、总时间 0.04 和压力采样时刻 0.03，使用 8、16、32、64、128 步复算。每一组三档的相邻差都须可分辨，速度、通量和压力的观测阶各自须在 $[1.90,2.10]$ 内。这里用[真实非线性残差](../../amrex_port/tests/vwis_time_refinement.py)核查每个接受步。

~~~bash
for model in smagorinsky dynamic; do
  python3 -B "$src/tests/vwis_time_refinement.py" \
    --exe "$AVWIS_BUILD/avwis_general_flow" --work "$run/implicit-$model" \
    --backend cpu --preconditioner geometric_mg --levels 5 \
    --les-model "$model" --les-time implicit --les-wall mixing_length || exit 1
done
~~~

| 闭合 | 格式 | 速度 | 面通量 | 对齐压力 |
| --- | --- | ---: | ---: | ---: |
| 常数 | CN | 2.00187 | 2.00187 | 2.00076 |
| 常数 | BDF2 | 1.99759 | 1.99776 | 2.00133 |
| 动态 | CN | 2.00183 | 2.00184 | 2.00076 |
| 动态 | BDF2 | 1.99753 | 1.99771 | 2.00132 |

表内为 32、64、128 步的 CPU 结果。CPU、双进程 MPI、单卡 CUDA 都运行五档，全部三组观测阶介于 1.9908 和 2.0078 之间。MPI+CUDA 双进程共享单卡，使用 8、16、32 步也通过同一判据。单独启用 `les_time=implicit` 的 CPU 加密同样通过。平滑曲线通道上的时间阶不能直接外推到有入口、四号出口及强拉伸壁层的非稳态过程。

复验近壁稳定性时沿用[三维扰动](#三维扰动与千步演化)和同一 45×21 网格。将常数模型的 `dt` 改为 `1e-5`，运行命令加入 `les_time=implicit les_wall=mixing_length`，审计命令相应加入 `--les-time implicit --les-wall mixing_length`，另选输出目录。对照时保留相同初始通量、非线性和压力容差、散度上限 $10^{-9}$ 及迭代预算。

| 常数模型，步长 1e-5 | CN | BDF2 |
| --- | --- | --- |
| 原程序冻结方式，无壁距限制 | 第 142 步线性求解失败 | 第 202 步散度 1.093e-9，拒绝提交 |
| 只限壁距，仍在旧端点冻结 | 501 步通过 | 501 步通过 |
| 隐式更新并限制壁距 | 1001 步通过 | 1001 步通过 |

只开壁距限制的两条轨迹都越过了旧版失败步。两项均启用时，两条千步轨迹的最大散度都不超过 3.35e-12。这个试验改变了近壁闭合，不能用逐场复演原程序的误差衡量它。

动态模型在 45×21 网格取 `dt=4e-5`，隐式更新和壁距限制同时开启。CN 与 BDF2 各 1001 步、8 个快照通过独立审计，最大散度均在 $1.11\times10^{-11}$ 以内。跨后端的 7 步重启在 CPU→MPI、MPI→CPU、MPI→CUDA、CUDA→MPI+CUDA、MPI+CUDA→CPU、CUDA→MPI 六个方向上换布局通过，包含第 1 步之后的 BDF2 恢复。

进一步在 89×41 网格用同一离散旋度构造方法重新生成初态。两种模型均取 `dt=1e-5`、`snapshot_interval=200`，其余求解设置与 45×21 一致。下列四条 CPU 轨迹各运行 1001 步，逐步审核所有接受条件，并核对每条轨迹的 8 个快照。

| 闭合 | 时间格式 | 最大散度 | 最大动量非线性残差 $L_2$ |
| --- | --- | ---: | ---: |
| 常数 | CN | 4.09e-11 | 9.86e-16 |
| 常数 | BDF2 | 4.09e-11 | 9.93e-16 |
| 动态 | CN | 3.32e-11 | 9.68e-16 |
| 动态 | BDF2 | 3.32e-11 | 9.98e-16 |

两档网格的八条轨迹合计 8008 步。上表检验开口边界和薄壁层中的数值稳定性。在无入口、无出口的双壁周期通道上检验长时统计量时，使用[独立的 DNS 验证流程](../06_湍流通道与DNS验证.md)。

### 九档时间加密与求解容差

为分开壁距和时间处理的影响，固定 `les_wall=mixing_length`，对两种时间处理使用相同的 $12^3$ 网格、初态、输出时刻和求解容差。同样取 8 到 2048 步的九档。积分面通量的 RMS 约为 $1.65\times10^{-4}$，单位和量级与速度不同。两组都采用上文九档 LES 的逐场相对分辨下限。冻结时按规定验收最后一组三档，隐式时依次检验全部七组三档。以下命令仅收紧非线性动量求解的绝对容差，原有压力和散度阈值保持不变。

~~~bash
for model in smagorinsky dynamic; do
  for treatment in frozen implicit; do
    python3 -B "$src/tests/vwis_time_refinement.py" \
      --exe "$AVWIS_BUILD/avwis_general_flow" --backend cpu \
      --work "$run/nine-$model-$treatment" --preconditioner geometric_mg \
      --levels 9 --les-model "$model" --les-wall mixing_length \
      --les-time "$treatment" --nonlinear-atol 1e-17 --timeout 600 || exit 1
  done
done
~~~

下表取 CPU 的 512、1024、2048 步。每格按“冻结 → 隐式”排列。改变时间处理之外，所有条件一致。

| 闭合 | 格式 | 速度 | 面通量 | 对齐压力 |
| --- | --- | ---: | ---: | ---: |
| 常数 | CN | 1.02262 → 2.00011 | 1.02179 → 2.00011 | 1.02351 → 2.00009 |
| 常数 | BDF2 | 1.02254 → 1.99984 | 1.02168 → 1.99985 | 1.00410 → 2.00008 |
| 动态 | CN | 1.09316 → 2.00011 | 1.08954 → 2.00011 | 1.03293 → 2.00004 |
| 动态 | BDF2 | 1.08183 → 1.99984 | 1.07725 → 1.99985 | 1.00622 → 1.99982 |

两种模型、两种时间格式、三个物理场与七组三档合计 84 个隐式观测阶，范围为 1.99089–2.00767。最小的相邻差仍为该场分辨下限的 753 倍以上。独立按长双精度读取 72 份场文件，复核压力去均值、面通量去重、压力采样时刻、求解容差及观测阶，与脚本的最大阶数差小于 $5.2\times10^{-9}$。

**容差敏感性。** 保留原动量绝对容差 $10^{-15}$，常数和动态模型的 BDF2 压力最末组三档分别只有 1.85489 和 1.85473 阶。以常数模型为例，512 步每步 Newton 迭代 3 次，1024 步降为 2 次，平均动量残差从 $7.47\times10^{-19}$ 升至 $3.48\times10^{-16}$。单独把压力绝对容差从 $10^{-16}$ 收紧到 $10^{-18}$，压力仍为 1.85493 阶。保持原压力容差，改为收紧动量求解，最细三档的压力恢复二阶。此处的 $10^{-17}$ 用于这个小网格的高精度加密试验。大网格应根据残差定义、流量尺度与舍入误差另作评估。

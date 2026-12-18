# 06　湍流通道与 DNS 验证

[开发手册](README.md) · [六条轨迹统计表](figures/full512/profiles/channel-summary.csv) · [流场图集](figures/full512/README.md) · [算例解读](07_算例与计算结果.md#湍流通道与-dns)

**四条交错网格轨迹通过了本项目的 DNS 对照。** 同尺寸周期域中，`full512` 的流量偏低 1.135%。两条原生 CN 轨迹都满足生产统计条件，其中加入 Van Driest 阻尼后流量仍低 5.55%，超过 5% 的限值。两类结果来自不同的离散与时间推进。

- 查数据可直接看[采样与判据](#统计及验收)、[小周期域](#小周期域)、[同 DNS 尺寸的周期域](#与-dns-同尺寸的周期域)、[原生时间阶与长时统计](#原生通道时间和物理统计)。
- 复现实验先看[准备步骤](#复现流程)，再按需选择[交错网格](#交错网格运行)、[多卡续算](#多卡与跨节点续算)、[采集能谱](#近壁一维能谱)或[原生对照](#原生-vwis-运行)。闭合的实现见[构建和隐式 LES](verification/LES闭合与时间精度.md#隐式-les-与近壁限制) · [模型与壁距](03_关键算法.md#隐式更新与壁距限制)。

## 两条计算路径

这里检验两件事。给定压强梯度后，通道流能否维持湍动并满足动量收支？直接用原生 VWiS 离散推进时，速度和雷诺应力与公开 DNS 有多大差异？

| 路径 | 求解器和模型 | 可以检验的量 |
| --- | --- | --- |
| [交错网格通道](../amrex_port/applications/channel/mac/AVWiSTurbulentChannel.cpp) | AMReX 分层 MAC，三级低存储 RK，每级更新 Smagorinsky 应力并投影。CUDA 用 cuFFT 解两个周期方向，再逐波数解壁法向三对角系统。CPU 用直接 DFT 核对小网格 | 独立发展三维湍流，按实际 RK 权重核对每一层的通量和储存项 |
| [原生 VWiS 通道](../amrex_port/applications/channel/native/VWiSTurbulentChannel.cpp) | 在同一物理网格上，把交错速度乘面面积，交给 [`advance_vwis_incremental_flow`](../amrex_port/src/flow/AVWiSGeneralAdvance.cpp)。采用 Newton–GMRES、几何多重网格预条件、CN 或 CN 启动的 BDF2。隐式更新常数或动态闭合 | 独立核验导入、隐式推进、压力时间层、重启、亚格子功和原生动量收支 |

两条路径都使用双精度。两种程序均由 `AVWIS_BUILD_CHANNEL=ON` 构建，可关闭 `BUILD_TESTING`。运行 CTest 需要启用测试。交错网格驱动器支持单进程、同节点多卡和跨节点推进。网格与运行设置见 [full512](../amrex_port/cases/full512/)。原生通道使用单进程，可分成多个 AMReX 盒。这里的原生指移植后的 VWiS 模板及时间积分。旧 PETSc 程序的复演见[独立算例](verification/原生时间推进.md#原程序时间推进对照)。专用通道上的时间阶、吞吐和统计量均只属于该路径。

### 物理设置

通道下壁 $y=0$，上壁 $y=2\delta$，$x,z$ 分别沿流向和展向，均周期。双壁静止无滑移。取 $\delta=\rho=1$，用恒定体力加速度 $g=1$ 表示 $-\partial_x p/\rho$。驱动定义的摩擦速度 $u_{\tau,d}=\sqrt{g\delta}=1$，黏性系数 $\nu=1/182.088$。不强制给定体积流量，$U_b$ 由计算得到。壁法向节点为

$$
y_j/\delta=1+\tanh\!\left[s(2j/N_y-1)\right]/\tanh(s),\quad s=1.8.
$$

[初始化](../amrex_port/src/channel/mac/AVWiSChannelMomentum.cpp)采用光滑拼接的 Reichardt 均速和离散旋度扰动，随机种子 42。三个方向均参与演化。模型常数 $C_s=0.1$ 对应原生参数 `les_cs2=0.01`。两条路径共用[混合长度上限](../amrex_port/src/common/AVWiSLESClosure.H)。在无滑移壁上只保留分子牵引。DNS 数据仅供事后比较。

参考资料为 [Lee 与 Moser 的通道流数据库](https://turbulence.oden.utexas.edu/channel2015/content/Data_2015_0180.html)和[原文，JFM 774，395–415](https://doi.org/10.1017/jfm.2015.268)。网页的标称 $Re_\tau=180$ 对应文件头的实际值 182.088。DNS 的 $L_x/\delta=8\pi$、$L_z/\delta=3\pi$，网格为 $1024\times192\times512$，$U_b^+=1/0.0637309=15.690976$，$C_f=2/(U_b^+)^2=0.00812326$。小周期域的展向宽度和可容纳的流向长波均有限，应和同域加密、扩大计算域的结果一起判断。

## 复现流程

在已分配的远程计算节点上按[锁定环境](04_编译与运行.md)构建，启用 `BUILD_TESTING` 与 `AVWIS_BUILD_CHANNEL`。以下各节共用同一 Bash 会话的变量，长时算例按需求单独启动。小网格可用 CPU 核对，生产规模应使用 CUDA。Python 审计需要 NumPy，出图另需 Matplotlib。外部 DNS 文件留在运行目录，离线 CTest 不下载数据。

`AVWIS_SOURCE` 指向 `amrex_port`，`AVWIS_BUILD` 指向相应的构建目录，`AVWIS_WORK` 指向可持久保存结果的目录。三个路径均取绝对路径。出图时可用 `AVWIS_PLOT_PYTHON` 指定独立的 Python 解释器。`full512` 的数值审计使用 Python 3.9.13、NumPy 1.21.5 与 h5py 3.1.0。

~~~bash
set -eu
: "${AVWIS_BUILD:?set AVWIS_BUILD to the configured build directory}"
src="${AVWIS_SOURCE:?set AVWIS_SOURCE to amrex_port}"
work=$(mktemp -d "${AVWIS_WORK:?}/channel-check.XXXXXXXX")
mkdir "$work/dns"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
plot_python=${AVWIS_PLOT_PYTHON:-python3}
cmake --build "$AVWIS_BUILD" -j2 --target avwis_turbulent_channel \
  avwis_vwis_turbulent_channel avwis_turbulent_channel_contract
ctest --test-dir "$AVWIS_BUILD" -R '^avwis_(vwis_)?turbulent_channel_(contract|audit)$' \
  --no-tests=error --output-on-failure
for item in mean_prof vel_fluc_prof; do
  f="LM_Channel_0180_${item}.dat"
  curl --proto '=https' -fsSL \
    "https://turbulence.oden.utexas.edu/channel2015/data/$f" -o "$work/dns/$f"
done
~~~

[数据读取](../amrex_port/tests/turbulent_channel_dns.py)固定两份文件的 SHA-256，检查列数、坐标、符号、湍动能和参考雷诺数。文件不匹配时先核查数据库版本。未通过校验的参考数据不能给出对照结论。

### 交错网格运行

全新计算使用本节的 `run_channel_grid`。延续已有轨迹时，跳过对应网格的启动命令，改用[多卡与跨节点续算](#多卡与跨节点续算)。需要能谱时，启动前先看[采集方法](#近壁一维能谱)。

每隔 $0.05\,\delta/u_{\tau,d}$ 记录原始统计矩。先舍弃 20 个外层时间单位，再采样 40 个。默认每 5 个单位保存一次可恢复的状态。本次 `full512` 为[提取能谱](#近壁一维能谱)每 1 个单位保存一次，采样间隔不变。`steps` 和 `spinup` 为从起点数的绝对步数。

~~~bash
run_channel_grid() {
  local label=$1 nx=$2 ny=$3 nz=$4 lx=$5 lz=$6 dt=$7 per_unit=$8
  local d="$work/$label" checkpoint_period=${9:-5}
  mkdir "$d"
  "$AVWIS_BUILD/avwis_turbulent_channel" \
    nx="$nx" ny="$ny" nz="$nz" lx="$lx" lz="$lz" stretch=1.8 \
    retau=182.088 cs=0.1 seed=42 perturbation=1 dt="$dt" \
    steps=$((60*per_unit)) spinup=$((20*per_unit)) \
    sample_interval=$((per_unit/20)) checkpoint_interval=$((checkpoint_period*per_unit)) \
    print_interval=2000 guard_interval=32 report="$d/run.json" \
    samples="$d/samples.jsonl" checkpoint="$d/flow.chk" \
    amrex.the_arena_init_size=268435456 >"$d/run.log" 2>&1
  python3 -B "$src/tests/turbulent_channel_dns.py" \
    --segment "$d/run.json" "$d/samples.jsonl" --dns-dir "$work/dns" \
    --output "$d/audit.json" --profiles "$d/profiles.csv" \
    --blocks 8 --require-agreement
}
~~~

以下是四种完整长算配置，每行可单独调用。**首次检查程序和进程绑定，请用 [32 步小试](../amrex_port/cases/full512/README.md#在计算节点短跑)。** 下方的命令会推进 120,000 或 192,000 步。做同域加密对照时需要对应的粗细两档。若需保存各帧能谱，`full512` 应直接从[采集示例](#近壁一维能谱)启动一次。

~~~text
run_channel_grid small96 96 64 64 6.283185307179586 3.141592653589793 0.0005 2000
run_channel_grid small128 128 96 96 6.283185307179586 3.141592653589793 0.0003125 3200
run_channel_grid full384 384 64 192 25.132741228718345 9.42477796076938 0.0005 2000
run_channel_grid full512 512 96 288 25.132741228718345 9.42477796076938 0.0003125 3200 1
~~~

[通道检查点](../amrex_port/src/channel/mac/AVWiSChannelCheckpoint.cpp)携带速度、采样位置和未完成窗口的 RK 通量和。用 `restart=上一段/flow.chk` 指向输入，`steps` 改为新的终点，提供新报告、检查点和采样文件路径。分段复核时，按时间顺序重复 `--segment 报告 采样文件`。不要在拼接时重复计算端点。

同域比较使用[加密审计](../amrex_port/tests/turbulent_channel_dns_refinement.py)。它在粗网格和细网格都覆盖的物理位置上比较两组误差。网格加密也改变 LES 滤波宽度，有限时段的误差比不能直接解释为空间阶。

~~~bash
cat > "$work/refinement.json" <<'JSON'
{
  "schema_version": 1,
  "dns_dir": "dns",
  "coarse": [["small96/run.json", "small96/samples.jsonl"]],
  "fine": [["small128/run.json", "small128/samples.jsonl"]]
}
JSON
python3 -B "$src/tests/turbulent_channel_dns_refinement.py" \
  --manifest "$work/refinement.json" --output "$work/refinement-audit.json"
"$plot_python" -B "$src/tests/plot_turbulent_channel.py" \
  --case fine "$work/small128/audit.json" "$work/small128/profiles.csv" \
  --case coarse "$work/small96/audit.json" "$work/small96/profiles.csv" \
  --dns-dir "$work/dns" --normalization drive --output "$work/profiles"
~~~

另加 `--near-wall` 可放大 $0\le y^+\le50$。LES 使用对应壁面尺度下的原始采样坐标，DNS 使用官方文件中的 $y^+$。均速图只在 $0\le y^+\le5$ 画出黏性底层关系 $U^+=y^+$。实测模式下同一物理高度在不同算例中对应的 $y^+$ 可能不同。报告里的误差比较仍在相同物理高度上进行。

对照与 DNS 同尺寸的周期域时，把上述清单和绘图参数中的 `small96`、`small128` 替换为 `full384`、`full512`，输出另取文件名。也可在单独构建目录配置 `-DAVWIS_CHANNEL_DNS_REFINEMENT_MANIFEST=绝对路径`，用 `avwis_turbulent_channel_dns_refinement` 复核已有采样。

下面在同尺寸周期域上绘制近壁图。另取 `--normalization measured` 复核实测壁面尺度。

~~~bash
"$plot_python" -B "$src/tests/plot_turbulent_channel.py" \
  --case "Fine LES" "$work/full512/audit.json" "$work/full512/profiles.csv" \
  --case "Coarse LES" "$work/full384/audit.json" "$work/full384/profiles.csv" \
  --dns-dir "$work/dns" --normalization drive --near-wall \
  --output "$work/near-wall"
~~~

### 多卡与跨节点续算

[交错网格驱动](../amrex_port/applications/channel/mac/AVWiSTurbulentChannel.cpp)从 MPI 进程数得到并行度。设 P 为进程数，要求 $1 \le P \le N_y$。每个进程至少有一层，每层保留完整周期平面。每个方向至少 4 个单元，当前 FFT 索引要求 $N_x N_y N_z \le 2^{31}-1$。CUDA 运行时每进程使用一张独立 GPU，可跨节点。`channel_gpus=P` 是可选的一致性检查。CPU MPI 省略该参数。

#### 运行与验收

[full512](../amrex_port/cases/full512/README.md) 包含一组 32 步启动和换卡数续算命令。下面的测试独立于正式算例，假设已按[构建说明](04_编译与运行.md)准备好带测试的 CUDA 构建，并已分配两个各有 4 张 GPU 的节点。Open MPI 通过分配获取主机列表，所有进程使用相同路径。切换到其他 MPI 实现时应替换映射选项。

~~~bash
python3 -B "$src/tests/turbulent_channel_mpi.py" \
  --exe "$AVWIS_BUILD/avwis_turbulent_channel" --backend CUDA \
  --ranks 8 --nodes 2 --other-ranks 4 --work "$work/mpi-audit" \
  --mpi-exec mpirun --mpi-preflag=--bind-to --mpi-preflag=none \
  --mpi-preflag=--map-by --mpi-preflag=ppr:4:node
~~~

[验收脚本](../amrex_port/tests/turbulent_channel_mpi.py)逐进程核对主机、设备 UUID 和半开区间。检查相邻区间衔接、设备独立及报告中的节点数。用不可整除的层数和薄分层检查布局，用第 14 步的中途状态检验第 10 到 16 步的采样积分。与单进程第 29 步参考解比较速度、填充层、所有面收支、采样和动量平衡，逐值绝对及相对容差均为 $2\times10^{-12}$。`--other-ranks Q` 要求 $2\le Q<P$，额外双向切换 P 和 Q。`--nodes` 约束 P 的实际节点数。

通过 CTest 运行基础验收时，配置 `-DAVWIS_TEST_CHANNEL_GPUS=8`，在相同规模的分配中使用 `ctest --test-dir "$AVWIS_BUILD" -R '^avwis_turbulent_channel_mpi$' --no-tests=error --output-on-failure`。需要约束节点数或跨布局时使用上面的脚本。

| `channel_shared_pinned` | `channel_gpu_aware_mpi` | 相邻层交换 |
| ---: | ---: | --- |
| 0 | 0 | 默认经页锁定主机缓冲区传输 |
| 1 | 0 | 同一节点内用共享页锁定窗口，跨节点边界沿用主机缓冲区 |
| 0 | 1 | 将设备指针交给支持 CUDA 的 MPI，实际通路由 MPI 运行时决定 |

两开关互斥，仅供多进程 CUDA 使用。共享窗口要求 `MPI_WIN_UNIFIED`、`cudaHostRegister` 和足够的锁页额度。选择该方式后，窗口初始化失败会终止作业。用 `--shared-pinned` 或 `--gpu-aware-mpi` 单独验收对应模式。性能结果见[强弱扩展](05_可移植性与GPU优化分析.md#多卡强弱扩展)。

#### 从已有流场收集统计量

从第 22400 步恢复到原定终点，`AVWIS_RESTART` 要指向已核验的文件，`AVWIS_RANKS` 与当前分配一致。此例从统计起点之前启动，单个输出段覆盖整个采样窗口。命令只定义函数。需要采集[近壁能谱](#近壁一维能谱)时，在下一节调用。

~~~bash
run_channel_restart() {
  local d="$work/full512" ranks="${AVWIS_RANKS:?}"
  test -r "${AVWIS_RESTART:?}"
  mkdir "$d"
  mpirun -np "$ranks" "$AVWIS_BUILD/avwis_turbulent_channel" \
    channel_gpus="$ranks" restart="$AVWIS_RESTART" \
    steps=192000 checkpoint_interval=3200 guard_interval=32 print_interval=800 \
    report="$d/run.json" samples="$d/samples.jsonl" checkpoint="$d/flow.chk" \
    amrex.the_arena_init_size=268435456 >"$d/run.log" 2>&1
  python3 -B "$src/tests/turbulent_channel_dns.py" \
    --segment "$d/run.json" "$d/samples.jsonl" --dns-dir "$work/dns" \
    --output "$d/audit.json" --profiles "$d/profiles.csv" --blocks 8 --require-agreement
}
~~~

#### 早期双卡对照

以下两次实验来自[双卡优化版](05_可移植性与GPU优化分析.md#同节点双卡性能)，用于说明已保存轨迹的来源。当前分布式验证单列在[编译与运行](04_编译与运行.md#多卡通道回归)。

发布前用单卡结果验证了三种传输配置。`full512` 从第 22,400 步恢复后推进 256 步，三组终态检查点均与单卡逐字节一致，数值诊断最大绝对差为 0。另用共享缓冲检查输出冲突。若写入进程发现采样文件已存在，双进程会报错退出，保留原文件，不生成成功报告。异常展开期间跳过需要对端参与的窗口释放，避免写入进程在通知其他进程终止前阻塞。

还从正式结果 `T=60`（第 192,000 步）在独立目录做了带统计的重启测试。单卡连续推进 256 步。双卡在第 192,128 步保存尚未完成的动量收支窗口，重启后于第 192,160 步输出唯一一条完整的 160 步采样，至第 192,256 步保留下一窗口的 96 步累积量。采样记录与终态检查点均与单卡逐字节一致，终态和采样诊断最大绝对差为 0，最大绝对散度约为 $1.00\times10^{-13}$。测试未向正式轨迹追加数据。

### 近壁一维能谱

下列代码会启动并跟踪一次长算。函数将新建 `$work/full512`。若该目录已存在，先检查之前的作业与输出。以下示例用于第 22,400 步检查点。新算例则将第一行的 `run_channel_restart &` 换成 `run_channel_grid full512 512 96 288 25.132741228718345 9.42477796076938 0.0003125 3200 1 &`，最后一个参数指定每个外层时间单位发布一次检查点。两者均在第 64,000 至 192,000 步每 3,200 步取一帧。

求解器通过原子替换发布检查点。下面的采集循环在同一文件系统上创建硬链接，复查步号后交给至多四个子进程校验和提取。成功写出每帧统计后才解除对应链接。按尚未处理的检查点个数预留空间，每份约 662 MiB。若全部 41 份同时保留，约需 26.5 GiB。仅凭末态无法恢复已错过的谱。

~~~bash
run_channel_restart &
solver=$!
d="$work/full512"
spectrum="$src/tests/turbulent_channel_spectrum.py"
if ! PYTHONPATH="$src/tests" python3 -B - "$d" "$solver" "$spectrum" <<'SPECTRA'
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from turbulent_channel_spectrum import CHECKPOINT_HEADER, checkpoint_header

directory = Path(sys.argv[1])
pid = int(sys.argv[2])
script = sys.argv[3]
current = directory / "flow.chk"

def read_step(path):
    with path.open("rb") as f:
        h = checkpoint_header(f.read(CHECKPOINT_HEADER.size), os.fstat(f.fileno()).st_size)
    return h["step"]

def extract(saved, n):
    output = directory / f"spectrum-{n:06d}.json"
    subprocess.run([sys.executable, "-B", script, "sample", "--checkpoint", str(saved),
                    "--output", str(output)], check=True)
    saved.unlink()

tasks = []
with ThreadPoolExecutor(max_workers=4) as workers:
    for n in range(64000, 192001, 3200):
        while True:
            try:
                if read_step(current) >= n:
                    break
            except FileNotFoundError:
                pass
            os.kill(pid, 0)
            time.sleep(1)
        saved = directory / f"capture-{n:06d}.chk"
        os.link(current, saved)
        if read_step(saved) != n:
            raise RuntimeError(f"missed frame {n}")
        tasks.append(workers.submit(extract, saved, n))
    for task in tasks:
        task.result()
SPECTRA
then
  wait "$solver" || true
  exit 1
fi
wait "$solver"
f=LM_Channel_0180_1d_energy_spectra.h5
curl --proto '=https' -fsSL \
  "https://turbulence.oden.utexas.edu/channel2015/data/$f" -o "$work/dns/$f"
frames=()
for snapshot in "$d"/spectrum-*.json; do frames+=(--snapshot "$snapshot"); done
"$plot_python" -B "$spectrum" compare --report "$d/run.json" \
  --samples "$d/samples.jsonl" "${frames[@]}" --dns-dir "$work/dns" \
  --output "$d/comparison.json"
~~~

单帧也可以执行 `python3 -B "$spectrum" sample --checkpoint "$d/flow.chk" --output "$d/frame.json"`。若读取和校验比检查点更新更久，应在每次发布后先保留该步的文件再逐帧处理。提取时只需 NumPy。对照时才需要 h5py 及[数据库的一维能谱](https://turbulence.oden.utexas.edu/channel2015/content/Data_2015_0180.html)。 每帧谱数据只保留各模态的能量，无法由此恢复条带的空间相位。制作[时间序列动画](figures/full512/motion/near.gif)须另存瞬时切片或各时刻的检查点。

### 原生平板通道的 Van Driest 对照

`les_wall=mixing_length` 将模型长度限制到 $\kappa d$ 以内。对 $C_s=0.1$ 的两档网格，比较 $C_s\Delta$ 和 $\kappa d$，发现上限都只约束每壁的第一层单元。用独立的壁面阻尼试验检验这一点对物理结果的影响。

原生平板通道可另设 `wall_damping=van_driest`。按[Van Driest 阻尼和滤波宽度公式](https://www.mdpi.com/2311-5521/6/1/24)，取 $A^+=26$、$\kappa=0.41$。在此固定压力梯度算例中，半通道高度和驱动摩擦速度都为 1。用到最近壁面的物理距离 $d$ 计算

$$
d^+ = d\,u_{\tau,d}/\nu,\qquad
D=1-\exp(-d^+/26),\qquad
\nu_t=\min\!\left(C\Delta^2,(\kappa d D)^2\right)|S|.
$$

在几何初始化时用 `-expm1(-d⁺/26)` 计算 $D$，将有效距离 $dD$ 传给已有的混合长度限制。物理网格、壁面剪应力公式和统计坐标仍按实际壁距计算。阻尼使用已知驱动，未从 DNS 剖面反求参数。交错通道、通用曲线网格以及未启用此选项的通道都保留各自原有的设置。

对常数模型，启用阻尼后粗档每壁有 4 层受限，细档为 6 层。以无限制时的 $C_s^2\Delta^2$ 为基准，粗档第一层的长度平方比从 0.2337 降至 0.000118，第二层从 1 降至 0.00983。不同轨迹的应变率会发生变化，这些比例只描述几何和模型系数决定的上限。

### 原生 VWiS 运行

从 `small96/flow.chk` 导入一个已经发展的流场。入口检查比较每层七个原始矩、壁面分子剪应力和全域散度。流向源项用 $g$ 乘有向面面积的 $x$ 分量构造。以零增量压力和新时钟起算，在切换离散后留出一段独立的适应时间。BDF2 首步用 CN，后续原生重启继承压力时刻和上一步面通量历史。

下面用原生 CN 和 BDF2 分段运行。`steps` 是原生总步数，`stop_after` 是本段终点。分段报告按时间顺序传给[原生审计](../amrex_port/tests/vwis_turbulent_channel_dns.py)。更换模型、步长或时间格式时从同一 MAC 流场另建目录起算。动态模型使用三维测试滤波，在流向和展向平面上平均。

~~~bash
run_native_grid() {
  local method=$2 model=$3 damping=$4 d="$work/$1"
  local exe="$AVWIS_BUILD/avwis_vwis_turbulent_channel"
  local step previous=0 stem
  local -a command closure segments=()
  case "$model" in
    smagorinsky) closure=(les_model=smagorinsky les_cs2=0.01) ;;
    dynamic) closure=(les_model=dynamic les_average=ik les_filter=full) ;;
    *) return 2 ;;
  esac
  mkdir "$d"
  for ((step=4000; step<=40000; step+=4000)); do
    stem="$d/part-$step"
    if (( previous == 0 )); then
      command=(initial_checkpoint="$work/small96/flow.chk" time_scheme="$method"
               dt=0.00125 "${closure[@]}" wall_damping="$damping"
               les_time=implicit les_wall=mixing_length)
    else
      command=(restart_file="$d/part-$previous.chk")
    fi
    "$exe" "${command[@]}" nonlinear_solver=newton_gmres \
      pressure_preconditioner=geometric_mg box_size=128 steps=40000 \
      stop_after="$step" sample_interval=40 progress_interval=100 \
      report="$stem.json" checkpoint_file="$stem.chk" \
      amrex.the_arena_init_size=2013265920 >"$stem.log" 2>&1
    segments+=(--segment "$stem.json")
    previous=$step
  done
  python3 -B "$src/tests/vwis_turbulent_channel_dns.py" "${segments[@]}" \
    --start-step 8000 --blocks 8 --dns-dir "$work/dns" \
    --output "$d/audit.json" --profiles "$d/profiles.csv" --require-production
  python3 -B - "$d/audit.json" <<'CHECK_NATIVE'
import json, sys
from pathlib import Path
report = json.loads(Path(sys.argv[1]).read_text())
print(sys.argv[1], "DNS agreement", report["dns_agreement"]["passed"])
CHECK_NATIVE
}
~~~

以下每行分别启动一条 40,000 步的原生轨迹。前两条对应[已归档的两组 CN 统计](#长时统计和原生动量收支)。后两条供改变时间积分或闭合模型时使用，未计入[六条轨迹统计表](figures/full512/profiles/channel-summary.csv)。

~~~text
run_native_grid cn96 vwis_cn smagorinsky none
run_native_grid van96 vwis_cn smagorinsky van_driest
run_native_grid bdf96 vwis_bdf2 smagorinsky van_driest
run_native_grid dynamic96 vwis_cn dynamic none
~~~

上述流程要求每条轨迹满足生产统计条件，同时打印其 DNS 对照结果。若还要在误差超限时返回非零退出码，把 `--require-production` 换为 `--require-agreement`。每条轨迹独立判定。

[原生检查点](../amrex_port/applications/channel/native/VWiSTurbulentChannelCheckpoint.cpp)是含 `Channel` 和 `State` 的目录。前者绑定物理网格、算例来源和积分配置，后者沿用原生状态与历史。`restart_file` 只接受原生检查点。它与交错网格的单文件 `flow.chk` 不能互换。默认 `wall_damping=none` 保留 v1 通道报告与外层契约。启用 Van Driest 时二者使用 v2，`State` 仍按通用 v4 存储并绑定通道契约。续算时自动继承阻尼选择。

### 原生时间加密

[时间加密脚本](../amrex_port/tests/vwis_turbulent_channel_time.py)从相同的 MAC 初场出发，每一级都重新导入。为直接读取 AMReX 26.04 的单盒 VisMF 场，`box_size` 取 128。每一级积分到 $T=0.01$。速度和压力用物理体积加权 RMS，面通量用去除周期重复面后的 RMS。脚本同时检查面的流量守恒和速度重构。CN 在终点保存检查点并续走一步，用前后的半步压力插值。BDF2 取终点压力。每个压力场都扣除体积平均。相邻三级差值的比取以 2 为底的对数，给出观测阶。

~~~bash
for model in smagorinsky dynamic; do
  python3 -B "$src/tests/vwis_turbulent_channel_time.py" \
    --exe "$AVWIS_BUILD/avwis_vwis_turbulent_channel" --backend cuda \
    --initial-checkpoint "$work/small96/flow.chk" --work "$work/time-$model" \
    --steps 8 16 32 64 128 --les-model "$model"
  python3 -B "$src/tests/vwis_turbulent_channel_time.py" \
    --exe "$AVWIS_BUILD/avwis_vwis_turbulent_channel" --backend cuda \
    --initial-checkpoint "$work/small96/flow.chk" --work "$work/strict-$model" \
    --steps 16 32 64 128 --les-model "$model" \
    --require-second-order --require-near-wall-second-order
done
~~~

默认输出每组差值、舍入阈值和观测阶。`--require-second-order` 要求每组三档的全域速度、面通量和压力观测阶都落在 $[1.9,2.1]$ 内。`--require-near-wall-second-order` 对近壁速度、压力和两壁逐点剪应力施加同样的限制。两个开关可独立使用。近壁区没有可用单元、差值接近舍入下限或观测阶超出区间时，近壁严格检查不通过。复验 Van Driest 对照时在两条命令上加 `--wall-damping van_driest`。长时间湍流轨迹会逐渐分离，所以下文另用长时统计量检验物理结果。

## 统计及验收

### 平均方法和壁面单位

先在每个 $xz$ 平面计算 $u,v,w,u^2,v^2,w^2,uv$ 七个原始矩，按实际时间间隔做梯形积分。将上半通道镜像到下半通道，$v,uv$ 为奇量，其他为偶量。合并之后再扣除均值，得到解析尺度的 RMS、$-\langle u'v'\rangle$ 和 $k=\sum_i\langle u_i'^2\rangle/2$。不向解析尺度协方差里加入亚格子应力。壁面剪应力、两侧差异和中心面的残差在折叠前单独核查。

实测摩擦速度 $u_{\tau,w}=\sqrt{(\bar\tau_{\rm lower}-\bar\tau_{\rm upper})/(2\rho)}$，上壁剪应力按正 $y$ 方向求导，取负号。$C_f=2u_{\tau,w}^2/U_b^2$。分别以 $u_{\tau,d}$、$u_{\tau,w}$ 无量纲化。用物理 $y/\delta$ 对齐 DNS，线性插值参考剖面。数据库最后一个点约为 0.99160，中心线处不外推。体积平均速度用全高网格积分。剖面误差只取参考数据覆盖的点

$$
E(q)=\sqrt{\frac{\sum_j \Delta y_j(q_j-q_{{\rm DNS},j})^2}
                       {\sum_j \Delta y_j q_{{\rm DNS},j}^2}} .
$$

#### 流量偏差来自哪些层

均速在壁面附近的误差会累积到通道内部。为找出哪些层之间的速度差与流量偏差有关，使用驱动壁面单位，把两壁镜像平均后的剖面从壁面向中心编号。令 $e_j=U^+_{\mathrm{LES},j}-U^+_{\mathrm{DNS},j}$，其中 DNS 插值到 LES 单元中心。$w_j=\Delta y_j/\delta$，$\eta_{j-1/2}$ 为该层靠壁面的坐标 $y/\delta$。两边在壁面无滑移，取 $e_{-1}=0$，则

$$
U^+_{b,\mathrm{LES}}-U^+_{b,\mathrm{DNS}}
=\sum_j(1-\eta_{j-1/2})(e_j-e_{j-1})
+\left(\sum_j w_j U^+_{\mathrm{DNS},j}-U^+_{b,\mathrm{DNS}}\right).
$$

首项由各层的误差增量累加，靠近壁面的增量权重更大。括号内单列插值与求积差。本次网格的全部中心都在 DNS 的覆盖范围内。用 `profiles.csv` 中的 `drive`、`U_plus` 行可复算。将 `dy` 从零累加到当前层之前的位置，乘以 182.088，按所得的面坐标分组。各区间含左端点，负数表示使流量偏低。这一恒等式定位了均速差累积的位置，不能单独归因于某一种应力。

### 动量检查

交错网格的储存量由首尾两次流向平面均速之差给出。输运量取每一步三个 RK 级实际使用的通量，权重依次为 $1/6,3/10,8/15$。定义 $\tau/\rho=\nu\,\partial_y U+\tau_{\rm SGS}/\rho-\langle uv\rangle_{\rm face}$，逐层检验

$$
\frac{U_j(t_b)-U_j(t_a)}{t_b-t_a}=
g+\frac{\overline{\tau}_{j+1/2}-\overline{\tau}_{j-1/2}}{\rho\,\Delta y_j}.
$$

按下、上半通道反射并取平均后，中心面总剪应力为零。记镜像均速为 $U_f$，令 $\eta=y/\delta$。在驱动壁面单位下，从中心面反向积分可得

$$
\frac{\overline{\tau}_f(\eta)}{\rho u_{\tau,d}^2}
=1-\eta-\int_\eta^1
\frac{U_f(\xi,t_b)-U_f(\xi,t_a)}{g(t_b-t_a)}\,d\xi .
$$

最后一项用首尾平面均速的差和物理层厚求和，可独立核验实际输运通量。在有限时间窗口内，平均速度仍可能变化。记录该项相对 DNS 总剪应力的加权范数和上式逐面的最大闭合残差，保留原始参考误差。

审计结果 `momentum_balance.finite_window_face_integral` 分列全高和镜像后的闭合差。CSV 中 `integrated_storage_plus` 是有符号的储存积分，`storage_adjusted_total_plus` 是上式右侧重建的总剪应力。`native_total_plus` 保留由实际 RK 通量计算的总剪应力。`dns_comparison.drive.finite_window_face_integral` 将各项范数除以共同位置的 DNS 总剪应力范数。

原生 VWiS 的流向动量按对偶体积离散。普通体积平均 $U_b$ 用于物理对照，对偶体积平均 $U_b^*$ 用于离散收支。内层 $\Delta y_j^*=(y_{c,j+1}-y_{c,j-1})/2$，首末层用相邻中心距，记 $H^*=\sum_j\Delta y_j^*$。周期面压力梯度求和为零。原生审计按实际时间系数逐步核算

$$
D_t U_b^*=g+\frac{\tau_{\rm upper}-\tau_{\rm lower}}{\rho H^*}.
$$

CN 取一阶差商和新旧壁切平均，BDF2 用三层向后差分和新端壁切。常规物理体积的收支偏差单独列出。原生报告没有 RK 各级的逐面输运量，逐面储存积分标为不适用。旧报告若缺少 MAC 初场导入时的诊断量，可以做短程分析，不能通过生产验收。

#### 能谱的方差归一化

每次在两壁各选最接近 $y^+=15$ 的单元层，以相邻流向面的速度均值重建 $u$。两层分别减去本层的瞬时平面均值。对每条流向或展向网格线作除以点数的离散 Fourier 变换，取模平方，再对另一个周期方向、两壁和时间求平均。时间积分沿用梯形权重。共轭模态合并一次，零模态和偶数点网格的 Nyquist 模态各保留一份。每个方向的谱和都应等于两壁平均的层内方差。单方向的零模态仍会包含另一方向上的变化。

DNS 的 `Euu_kx` 和 `Euu_kz` 为参考计算单位下的单边谱密度，文件未按摩擦速度平方归一化。分别乘 $\Delta k_x=1/4$ 或 $\Delta k_z=2/3$，除以 HDF5 文件中的 $u_\tau^2$，按物理壁距插到 LES 的位置。公共模态取 $0<n<N/2$，对应 $\lambda^+=Re_{\tau,d}L/(n\delta)$。用 $\sum_n|e_{n,\rm LES}-e_{n,\rm DNS}|/\sum_n e_{n,\rm DNS}$ 衡量公共模态的差异。这里的 $e_n$ 表示每阶对方差的贡献。两种求解的短波截断不同，且流向速度的面到中心平均会衰减流向短波。不能将频带差异全部归因于亚格子模型。

为单独检查波数与权重，CPU 使用 $33\times24\times28$ 小网格走 400 步，每 80 步保存一帧。从五帧的速度逐个循环位移求自相关，再作余弦求和，复核奇数流向、偶数展向与端点权重。同域粗档的末帧还用完整二维 Fourier 变换独立复核。对每个方向的正负波数合并后，各阶方差与一维程序的最大绝对差为 $8.88\times10^{-16}$。两项检查只验证统计方法。

### 判断一次对照是否有效

下表是本算例的工程验收条件。改变算例时需重新评估。`--require-production` 检查统计时长和物理稳定性，`--require-agreement` 还要求两套壁面单位都通过参考误差限制。短跑也能输出诊断表，但不会获得长时统计通过结论。

| 项目 | 核查方法 |
| --- | --- |
| 数值健康 | 检查步号、求解状态、离散收支及守恒。MAC 逐窗口逐层残差不超过 $2\times10^{-8}$，原生 VWiS 对偶动量残差不超过 $10^{-8}$，均以驱动加速度为单位 |
| 采样 | 每个求解器预热至少 10 个自身的外层时间单位，原生 VWiS 不能把 MAC 的演化时间计入自身预热。采样至少 20 个单位，至少 8 个等时块，每块至少 2 个单位和 16 个采样区间 |
| 漂移 | 前后半段 $U_b$ 相对差不超过 2%，体积平均解析湍动能与雷诺剪应力峰值相对差不超过 15% |
| 壁切 | 两壁各自与驱动的相对偏差、两壁间的不对称度均不超过 5% |
| 对照 | $U_b^+$ 相对差和 $U^+$ 剖面误差各不超过 5%。三个 RMS 和 $-\langle u'v'\rangle^+$ 各不超过 15% |

分块标准差反映这段轨迹的波动。相邻块可能相关，审计同时给出一阶滞后相关量，不能把标准差直接当作均值的置信区间。参见[湍流模拟的统计与离散误差评估](https://arxiv.org/abs/1311.0828)。

还可以用数据库的[均速标准差](https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_0180_mean_stdev.dat)和[二阶矩标准差](https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_0180_vel_fluc_stdev.dat)估计参考数据中的有限采样影响。在 DNS 的原始 96 个半通道坐标上，对标准差的平方和参考量的平方分别作梯形积分，再取比值的平方根。均速、雷诺剪应力、湍动能依次得到 0.103%、0.518%、0.351%。这是参考曲线上逐点标准差的相对量级。它不含 LES 的统计误差，也不用于修正下文的对照结果。

## 实测结果

### 分辨率与采样

两个周期域各取两档分辨率。表中网格数按流向、壁法向、展向排列。每档的两种周期长度共用相同的网格间距和步长。壁面单位取驱动摩擦速度。细档同时细化时间步长和 LES 滤波宽度。

| 档位 | $2\pi\times\pi$ 周期域 | $8\pi\times3\pi$ 周期域 | $\Delta x^+$ | 首层 $y_c^+$ | 中心 $\Delta y^+$ | $\Delta z^+$ | 时间步长 | 计划总步数 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 粗 | 96×64×64 | 384×64×192 | 11.918 | 0.591 | 10.807 | 8.938 | 0.0005 | 120000 |
| 细 | 128×96×96 | 512×96×288 | 8.938 | 0.387 | 7.209 | 5.959 | 0.0003125 | 192000 |

四条 MAC 轨迹各保留 1 个起始端点和 800 个采样区间。每 32 步以及在采样、输出和检查点时执行保护检查。最大散度和 CFL 取自已检查的时刻。小周期域首表给出体积平均速度的绝对相对误差和各自网格的剖面误差。完整周期域的流量偏差保留符号，加密对照则将剖面放到共同的物理位置。

### 小周期域

$L_x/\delta=2\pi$，$L_z/\delta=\pi$。两档均通过数值、统计及两种壁面单位下的 DNS 验收。下表按驱动和实测壁面单位分列。

| MAC 与壁面单位 | $U_b^+$ | $U^+$ | $u_{\rm rms}^+$ | $v_{\rm rms}^+$ | $w_{\rm rms}^+$ | $-\langle u'v'\rangle^+$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 粗，驱动 | 2.16% | 2.55% | 6.11% | 10.46% | 11.14% | 7.99% |
| 细，驱动 | 1.19% | 1.48% | 3.77% | 6.73% | 7.39% | 5.30% |
| 粗，实测 | 2.15% | 2.54% | 6.12% | 10.45% | 11.13% | 7.98% |
| 细，实测 | 0.80% | 1.25% | 3.92% | 6.45% | 7.08% | 4.81% |

在粗网格的相同位置上再比较一次。以驱动壁面单位计，细档流向均速、三分量 RMS 和雷诺剪应力误差依次为 1.50%、3.83%、6.76%、7.41%、5.35%，五项都比粗档低。解析湍动能误差从 9.23% 降至 5.82%。壁面约束使两壁的法向泄漏和亚格子面力均为零。

| MAC | $U_{b,d}^+$ | 8 块标准差 | 实测 $Re_\tau$ | $C_f$ | 下壁、上壁剪应力 | 最大散度 | 最大对流 CFL、扩散数 | 最大逐层收支残差 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| 粗 | 15.3522 | 0.0419 | 182.067 | 0.008484 | 0.99891、−1.00064 | 7.74e-14 | 0.478、0.220 | 6.45e-13 |
| 细 | 15.5049 | 0.0779 | 181.373 | 0.008254 | 0.99093、−0.99339 | 1.27e-13 | 0.373、0.249 | 6.38e-13 |

前后半段的流量、解析湍动能、雷诺剪应力峰值相对差分别为粗档的 0.16%、1.76%、2.14% 和细档的 0.72%、1.95%、0.02%。细档的平均速度仍有变化。用驱动单位对照 DNS，总剪应力误差从 0.21% 增至 1.01%。其中，按首尾速度独立积分的储存项范数从 0.18% 增至 0.94%，DNS 参考剪应力自身与直线相差约 0.14%。按双精度直接求和，两档镜像积分的最大逐面残差分别为 $8.88\times10^{-16}$ 和 $1.55\times10^{-15}$。用长双精度从中心向壁面独立累加，均小于 $2.1\times10^{-16}$。各项的范数不能直接相加。验收保留原始对照误差。

### 近壁区的误差

把中心落在 $0 < y^+\le50$ 的单元取出，仍按整层厚度加权，壁面单位采用驱动摩擦速度。`dns_comparison.drive.near_wall_profile_errors` 记录实际点数、坐标范围与各项相对误差。这里不改变全通道的验收判据。

| 小周期域 | 中心点数 | $U^+$ | $u_{\rm rms}^+$ | $v_{\rm rms}^+$ | $w_{\rm rms}^+$ | $-\langle u'v'\rangle^+$ | $k^+$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 粗 | 17 | 5.56% | 7.46% | 19.44% | 17.28% | 11.57% | 11.32% |
| 细 | 26 | 3.27% | 4.62% | 12.25% | 10.94% | 7.31% | 6.96% |

流向脉动峰值从粗档的 2.625 增至细档的 2.653，峰位从 $y^+=18.15$ 移到 $16.69$。DNS 的离散峰值为 2.672，峰位为 $14.62$。各峰位均取原始采样点。细档壁法向和展向的脉动仍偏低，在 $y^+\approx22.9$ 和 $11.6$ 附近分别低约 0.10 和 0.15。模型与分辨率对近壁脉动的影响还需结合更细网格判断。

### 与 DNS 同尺寸的周期域

[查看 full512 流场图集](figures/full512/README.md) · [近壁时间序列](figures/full512/motion/near.gif) · [壁法向扫描](figures/full512/motion/scan.gif) · [旋转查看三维涡结构](figures/full512/motion/orbit.gif)

这里沿用参考计算的 $L_x/\delta=8\pi$、$L_z/\delta=3\pi$。两种分辨率的平面面积都是小周期域的 12 倍，计算均从各自网格上的三维扰动起步。指定驱动确定目标摩擦雷诺数，实际流量、摩擦系数和速度统计量提供独立的对照。

`full512` 从原单卡检查点第 22,400 步（$T=7$）在同一节点的两张 A100 上续算到第 192,000 步（$T=60$）。两个进程各更新 48 层，共用一条轨迹。短程重启和[通信计时](05_可移植性与GPU优化分析.md#平板通道的投影与统计)通过后，正式计算使用页锁定主机缓冲。两档都在 $20\le T\le60$ 取得 801 个端点，覆盖 800 个统计区间。两档的动量收支、采样和两种壁面单位下的 DNS 检查均通过。

| 量 | `full384` | `full512` | Lee–Moser DNS |
| --- | ---: | ---: | ---: |
| 网格 | 384 × 64 × 192 | 512 × 96 × 288 | 1024 × 192 × 512 |
| $U_{b,d}^+$ | 15.2985 | 15.5129 | 15.6910 |
| 流量相对偏差 | −2.501% | −1.135% | — |
| 实测 $Re_\tau$ | 182.0882 | 182.0536 | 182.088 |
| 实测 $C_f$ | 0.008545 | 0.008308 | 0.008123 |
| $C_f$ 相对偏差 | +5.20% | +2.27% | — |
| 8 个等长时间块的 $U_{b,d}^+$ 标准差 | 0.0110 | 0.0137 | — |
| 最大散度 | $9.55\times10^{-14}$ | $1.38\times10^{-13}$ | — |
| 最大逐层动量收支残差 | $6.33\times10^{-13}$ | $6.48\times10^{-13}$ | — |

细档前后半段的流量、解析湍动能和雷诺剪应力峰值分别相差 0.045%、0.101% 和 0.163%。网格加密后流量偏差减小，时间块间的标准差略有上升。细档全局动量收支残差为 $1.11\times10^{-16}$，最大对流和扩散 CFL 分别为 0.349 和 0.234。

下表采用驱动壁面单位。将细档与 DNS 线性插值到两者都覆盖的粗档位置，按粗档层厚计算相对 $L_2$ 误差，不外推。时间步、网格间距和模型滤波宽度同时变化，两档结果只能反映联合加密的影响。 对 `full512`，直接在细网格上比较得到的均速剖面误差为 1.43%，见[统计表的读法](figures/full512/README.md#统计表的读法)。下表中的 1.45% 用于两档的同位置比较。

| 网格 | $U^+$ | $u_\mathrm{rms}^+$ | $v_\mathrm{rms}^+$ | $w_\mathrm{rms}^+$ | $-\langle u'v'\rangle^+$ | $k^+$ | 总剪应力 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `full384` | 2.82% | 5.45% | 10.19% | 9.74% | 7.74% | 10.40% | 0.145% |
| `full512` | 1.45% | 3.49% | 5.63% | 5.66% | 4.35% | 6.92% | 0.141% |

在各自的近壁网格点（$y^+\le50$）上，壁法向脉动的相对误差由 18.32% 降到 10.05%。展向脉动的误差由 14.85% 降到 8.51%。[全剖面对照](figures/full512/profiles/full-domain.png)与下图采用相同图例。蓝色实线为细档，橙色虚线为粗档，黑点为 DNS。阴影表示时间块间的一个标准差。

![近壁均速、三分量脉动、雷诺剪应力和总剪应力。加密后壁法向与展向脉动更接近 DNS，仍有低估。](figures/full512/profiles/near-wall.png)

#### 细档近壁能谱

[流向与展向预乘谱](figures/full512/analysis/near-wall-spectra.png)显示各空间尺度的贡献。

取距两壁 $y^+=14.871$ 的第 12、83 层（从零编号）。从 $T=20$ 到 $60$ 每隔 1 个单位提取一次瞬时流向速度。各层分别扣除本帧的平面均值，再平均两壁的谱，并对 41 帧作梯形时间平均。下表只比较双方共有且严格低于 LES Nyquist 波数的正模态。

| 方向 | 模态编号 | LES 方差和 | DNS 方差和 | 谱的相对 $L_1$ 误差 |
| --- | --- | ---: | ---: | ---: |
| 流向 | 1–255 | 6.0503 | 6.4613 | 6.39% |
| 展向 | 1–143 | 6.6663 | 7.0749 | 6.98% |

独立二维 FFT 对全部 41 帧复核，归并为一维谱后各模态方差的最大绝对差为 $1.33\times10^{-15}$，Parseval 等式最大残差为 $6.22\times10^{-15}$。两方向的共有波数范围内仍有能量低估。这里检验的是定时采样的空间谱，采样频率不足以追踪单个涡的时间演化。

### 原生通道时间和物理统计

在前述同一 $96\times64\times64$ 湍流初场上，将速度和压力的比较时刻都定为 $T=0.01$。原生验证在每级先核对导入前后的七个平面矩和分子壁切。两次独立导入分别核验归约误差不超过 $5\times10^{-12}$，网格、源状态标识、时间、物理量和输入文件摘要须一致。同一续算链还须逐值保留归约诊断。

#### 湍流初场下的时间阶

每组列出三个观测阶，依次对应 8、16、32 步，16、32、64 步和 32、64、128 步。第一组最粗的 $\Delta t=0.00125$，最后一组最细的 $\Delta t=0.000078125$。下表取单卡 CUDA 的计算值。

| 闭合与时间格式 | 速度 | 面通量 | 压力 |
| --- | --- | --- | --- |
| 常数 CN | 1.936、1.978、1.992 | 1.942、1.980、1.993 | 1.925、1.979、1.994 |
| 动态 CN | 1.936、1.978、1.992 | 1.942、1.980、1.993 | 1.925、1.979、1.994 |
| 常数 BDF2 | 1.811、1.923、1.967 | 1.806、1.921、1.966 | 1.883、1.966、1.990 |
| 动态 BDF2 | 1.812、1.924、1.967 | 1.806、1.921、1.966 | 1.883、1.966、1.990 |

两种闭合的 CN 都通过全部三组。BDF2 最粗一组的三个观测阶都低于 1.9，因此五档整体不能宣称通过严格二阶检查。独立复跑 16 到 128 步的四档，四种组合的全部 24 个观测阶取三位小数后为 1.921 到 1.994，`--require-second-order` 通过。重复运行的重叠档位给出相同的观测阶。此结论限于本初值、区间和步长。强非正交开口网格还受投影和物理边界影响，另见[步长敏感性](verification/LES近壁与重启.md#相同物理时刻的步长敏感性)。

#### 近壁速度、压力和壁切的时间误差

`methods` 下每种格式的 `near_wall` 记录受检层索引、所占总厚度、重建的两壁均值和观测阶。从每一级原生 `endpoint.chk/State` 读出 `Ucat` 和 `P`。CN 还读取续算检查点的 `P`。先对全场压力按上文对时和定标，再在两壁各取 $0<y^+\le50$ 的 17 层单元。速度、压力都按所选单元的物理体积计算相邻两档差场的 RMS。两壁流向剪应力按无滑移镜像关系逐点重建为 $2\nu u_1/\Delta y_1$ 和 $-2\nu u_{N_y}/\Delta y_{N_y}$。先核对各平面平均与报告一致，再在两壁的全部面上求相邻两档差场的 RMS，避免平面平均抵消局部误差。仍以相邻两组差值估算阶数。

| 闭合与时间格式 | 近壁速度 | 近壁压力 | 逐点壁切 |
| --- | --- | --- | --- |
| 常数 CN | 1.918、1.971、1.989 | 1.931、1.981、1.995 | 1.925、1.974、1.990 |
| 动态 CN | 1.918、1.972、1.989 | 1.932、1.981、1.995 | 1.923、1.973、1.990 |
| 常数 BDF2 | 1.830、1.933、1.972 | 1.888、1.967、1.990 | 1.865、1.956、1.984 |
| 动态 BDF2 | 1.830、1.933、1.972 | 1.888、1.967、1.990 | 1.955、1.983、1.994 |

上表也是 $96\times64\times64$ 上的短时自收敛。近壁时间阶接近二阶与近壁脉动统计的分辨率误差可以同时存在。

在相同初场上开启 Van Driest，另以 16、32、64、128 步做严格复验。四种组合共 24 个全域观测阶落在 1.921–1.994，24 个近壁观测阶落在 1.933–1.995。两个严格检查同时通过。以上区间按三位小数显示。

#### 后端与重启核对

不加 Van Driest 阻尼时，CPU 和 CUDA 用同一份湍流检查点、单盒、两种闭合和两种时间格式各走 5 档。对 20 对终点的完整数组，速度、唯一面通量和按物理时钟对齐的去均值压力相对 $L_2$ 差最大为 $9.20\times10^{-16}$、$1.34\times10^{-15}$ 和 $2.89\times10^{-13}$。这里的跨后端比较对扁平数组取欧氏范数，时间阶计算仍用上文的物理权重。对各步旧端点的离散亚格子功，最大相对差为 $2.02\times10^{-15}$。

启用 Van Driest 后，重复两种闭合与两种时间格式的 8、16、32 步对照。12 对终点的速度、通量、压力最大相对差分别为 $4.92\times10^{-16}$、$7.01\times10^{-16}$、$7.79\times10^{-14}$，各步旧端点亚格子功最大相对差为 $1.60\times10^{-15}$。

原生默认 CN 在 CUDA 单盒上写出第 4000 步的 v1 通道检查点。加入阻尼选项后，CPU 用 `box_size=32` 重排成 12 盒，并且从该检查点续算至第 4040 步。比较每一步的流量、两壁剪应力和亚格子量，另比对两端七个统计矩、动能和压力最大范数。以 $\max(1,\|q_{\rm CUDA}\|_2)$ 归一化，流量和压力最大范数的最大差分别为 $3.14\times10^{-15}$ 和 $1.79\times10^{-15}$。

同样从第 4000 步到 4040 步，带 Van Driest 的常数 CN 使用 v2 检查点，单卡一盒转为 CPU 12 盒。流量、两壁剪应力和压力最大范数的最大归一化差分别为 $3.65\times10^{-15}$、$8.84\times10^{-16}$ 和 $6.40\times10^{-16}$。逐步亚格子离散功最大归一化差为 $1.00\times10^{-15}$。

#### 长时统计和原生动量收支

每条粗档轨迹在同一份已充分发展的交错速度场上起步。令 $\Delta t=0.00125$，每 4000 步写出原生检查点，再从该检查点继续。第 8000 步结束预热，随后每 40 步采样一次，直到第 40000 步。原生时钟上的统计区间为 $10\le t\le 50$。七个平面矩使用 801 个端点，壁面剪应力使用该区间内每一步的数据。按 8 个等长时间块计算波动。以下用“常数”表示 $C_s=0.1$ 的 Smagorinsky，用“动态”表示三维测试滤波后在每个 $xz$ 平面求系数。所有原生轨迹均用 `les_time=implicit` 和 `les_wall=mixing_length`。

不加额外阻尼的常数 CN 是基线。其 $U_{b,d}^+=14.2938$，相对 DNS 低 8.90%，$U^+$ 剖面误差为 8.81%。按实测摩擦速度归一化，两项误差分别为 9.07%、8.98%。三分量脉动和雷诺剪应力通过相应的对照条件。这条轨迹满足生产统计条件，未通过 DNS 对照。

开启 Van Driest 后，$U_{b,d}^+$ 增至 14.8206。流量和流向均速误差降至 5.55% 和 5.58%，两项仍超出 5%。摩擦系数对 DNS 的相对正偏差从 20.95% 降至 12.56%。在 $0<y^+\le50$ 内，流向均速误差从 10.49% 降至 5.70%，流向脉动误差从 8.80% 降至 5.85%，壁法向和展向脉动误差分别从 9.83%、10.56% 增至 10.48%、11.21%。

![两条原生 CN 轨迹在近壁区的均速、三分量脉动、雷诺剪应力和解析湍动能](figures/channel-vwis-near-wall.png)

图中蓝线在混合长度上限的基础上启用 Van Driest，橙色虚线只用混合长度上限。黑点取自 Lee–Moser。色带表示同一轨迹 8 个时间块的一个标准差。两条轨迹均用驱动壁面单位。复现这张图可运行

~~~bash
"$plot_python" -B "$src/tests/plot_turbulent_channel.py" \
  --case "Cap + Van Driest" "$work/van96/audit.json" "$work/van96/profiles.csv" \
  --case "Cap only" "$work/cn96/audit.json" "$work/cn96/profiles.csv" \
  --dns-dir "$work/dns" --normalization drive --near-wall \
  --output "$work/channel-vwis-near-wall" --dpi 210
~~~

#### 阻尼改变了哪些层

用 801 个采样端点构造两份均速剖面，按[均速差的增量](#流量偏差来自哪些层)分解 $U_{b,d}^+$ 的有符号偏差。表头为各层起始面的 $y^+$。各列为速度增量对流量的贡献，最后一列是 DNS 插值和求积产生的差。

| 原生计算 | 总偏差 | $[0,5)$ | $[5,30)$ | $[30,50)$ | $[50,Re_\tau]$ | 求积差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 常数 CN | −1.3972 | −0.6745 | −0.6663 | −0.0116 | −0.0464 | 0.0016 |
| 常数 CN 加阻尼 | −0.8704 | −0.0676 | −0.6620 | −0.0439 | −0.0985 | 0.0016 |

在 $y^+<5$ 的部分，偏差减小了约 0.607。$5\le y^+<30$ 部分仍贡献约 −0.662，约占阻尼算例总偏差的 76%。加阻尼后，靠壁前几层的均速有所恢复，缓冲层仍贡献最大的流量偏差。

另取 $t=10,15,\ldots,45$ 的 8 个完整速度场，在两壁对称位置平均。由 `Ucat` 和网格间距重建每个单元的应变率与涡黏性。对每个内部面，将两侧涡黏性的均值乘以原生面牵引，按速度跳量复算面功，并在全部周期面中仅计一次接缝。以下为八帧算术平均值，壁面归一化采用驱动剪应力。

| 原生常数 CN | $\nu_t/\nu$ 在 $y^+=1.84$ | $\nu_t/\nu$ 在 $y^+=4.77$ | $\tau_{\rm SGS}^+$ 在 $y^+=2.50$ | 面剪应力峰值、峰位 $y^+$ |
| --- | ---: | ---: | ---: | ---: |
| 只限混合长度 | 0.2231 | 0.2289 | 0.1940 | 0.1940、2.50 |
| 加 Van Driest | 0.0026 | 0.0876 | 0.0132 | 0.1548、7.37 |

两条轨迹在无滑移壁上的亚格子牵引都是零。与下一步报告中的旧端点诊断比较，涡黏性极值和模型耗散的最大相对差为 $2.25\times10^{-14}$，离散面功的最大相对差小于 $5\times10^{-16}$。独立复算覆盖八帧，不能把这个采样频率用于替代整段平面统计。

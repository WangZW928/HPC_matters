# 公共算子的精度和整步基准

先从双精度快照复算动量项、流率、压力和时间误差。再关闭场输出，用同一程序测量完整推进。这样可以区分算错、压力迭代增加和每次迭代变慢。首轮结果见[本机记录](baseline.md)。这些检查用于研究阶段的复测，不设置机器通用的性能门槛。

## 如何复测

在仓库根目录准备 Linux、Python 3.11 以上版本、NumPy 和 h5py。按[构建说明](../../DEVELOPMENT.md#并行-hdf5-与续算)分别生成启用 HDF5 的三维 FP64 Release 程序。以下变量指向各自的**构建目录**。MPI 使用单节点 Open MPI 及与之匹配的并行 HDF5，串行与单卡使用串行 HDF5。无相应设备时删去该后端的参数，只报告实际运行的组合。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
mkdir -p runs
out=$(mktemp -d "$PWD/runs/operators.XXXXXX")
testdir=tests/performance
apps=(--serial "$SERIAL/avwis" --mpi "$MPI/avwis" --cuda "$CUDA/avwis")
python3 "$testdir/collect.py" accuracy "$out/accuracy" "${apps[@]}" --cpus 0,1
python3 "$testdir/analyze.py" "$out/accuracy" > "$out/accuracy.json"
python3 "$testdir/collect.py" endpoints "$out/endpoints" "${apps[@]}" --cpus 0,1
python3 "$testdir/analyze.py" "$out/endpoints" > "$out/endpoints.json"
python3 "$testdir/collect.py" steps "$out/steps" "${apps[@]}" --cpus 0,1
python3 "$testdir/analyze.py" "$out/steps" > "$out/steps.json"
python3 -m unittest discover -s "$testdir" -v
```

`--cpus` 指定串行进程与 GPU 主机线程可用的逻辑 CPU，应按 `lscpu -e=CPU,CORE` 选择同一物理核的线程。MPI 按核绑定，固定使用 `ob1` 和 `self,vader`。不要同时运行其他基准。另在各构建目录运行 `ctest --test-dir "$SERIAL" -V -R '^channel(_mpi)?$' --no-tests=error`，保留[梯度注入试验](../integration/check_channel.py)的逐网格迭代次数。

[采集脚本](collect.py)只创建新目录。归档中包含输入、命令、程序摘要、环境、逐步日志和精度试验的场文件。采集前确认二进制来自当前提交并核对编译选项。脚本记录 Git 版本及二进制摘要，无法从可执行文件反证其构建来源。复算时只需在相同版本运行 [analyze.py](analyze.py)，它核对输入与原始文件摘要、后端、步号、两个时钟、容差、有限性及压力迭代。缺步或出现拒步时保留原始目录，不能只取成功步计时。

## 如何分开几种误差

[独立计算](reference.py)按 `k,j,i` 读入文件，从单元低端面及相邻高端面的有向体积流率计算逐格净流出量。周期方向把末端高面映射到零号面，壁面保留两端。最大绝对散度取净流出量除以单元体积后的无穷范数。另检查全域净流出量、零均值压力、中心速度重构和沿 z 方向的离散体力积分。后端差异按同一位置的原始场逐项比较，单独报告。

**动量和时间推进。** 用[周期输入](../../cases/runtime/vortex)改选 `shear`，取 $u=1$、$v=\sin(kx)$、$k=2\pi$、$\nu=0.01$。均匀的轴向加速度不影响横向剪切。以一步显式 Euler 的 $(v^1-v^0)/\Delta t$ 复算横向动量右端。在 $16^3,32^3,64^3$ 上分别投影到余弦和正弦，对照对流系数 $-k$ 与扩散系数 $-\nu k^2$。两项之和再计算整个场的均方根误差。

固定 $16^3$，积分到 $T=0.032$，分 8、16、32 步。中心差分算子的特征值为

$$
\lambda_h=-\mathrm i N\sin(k/N)-4\nu N^2\sin^2(k/(2N)).
$$

用 $\operatorname{Im} \exp(\mathrm i kx+\lambda_h T)$ 检查 Euler 时间误差，排除空间截断误差。再对照 $\operatorname{Im}[\exp(\mathrm i kx)(1+\Delta t\lambda_h)^m]$ 单独检查离散更新。

**周期涡与压力。** 令 $A(t)=\exp(-2\nu k^2t)$，解析解为

$$
(u,v)=A(t)(\sin(kx)\cos(ky),-\cos(kx)\sin(ky)),\qquad
p=\tfrac14 A(t_p)^2[\cos(2kx)+\cos(2ky)] .
$$

网格依次为 $16^3,32^3,64^3$，在 $T=0.001$ 比较第 1、4、16 步。速度取步末值，非增量压力取文件所标记的 $t_p=T-\Delta t/2$。面速度由流率除以面积得到。面上和中心的横向分量分别在各自的物理坐标对照，合成两个分量的 $L_2$ 范数。压力按单元中心计算。这里 $\Delta t\propto h^2$，只能据此判断联合加密的误差，压力时间阶仍需另测。另用已有试点检查三向离散压力梯度能否被投影消除。

**静止壁与流量。** [拉伸通道](../../cases/laminar_channel/inputs)按 $8\times N_y\times8$ 加密到 $N_y=16,32,64$。独立重建 $y=\eta+0.35\sin(2\pi\eta)/(2\pi)$，在第 100 步按体积加权对照 $w=6y(1-y)$。逐截面积分轴向流率，与 1 比较。两壁由零壁值和最近两层的平面均速拟合二次多项式，沿正 y 的黏性导数应分别为 $+0.06$ 和 $-0.06$。

每对相邻误差计算 $\log_2(E_h/E_{h/2})$。研究脚本以 1.9 检查空间及联合加密，以 0.9 检查 Euler 时间加密。最大散度限值为 $5\times10^{-11}$，全域净流出量和压力均值的绝对限值均为 $5\times10^{-12}$。沿用现有试点的通道流量、壁面导数和投影检查。以上条件只用于定位回归。

## 如何比较性能

每组按不同后端轮换启动顺序，独立启动三次。每次取 `dt=0.001`、13 个已接受步、MLMG 零初猜、相对残差限值 $10^{-12}$，最多 200 次迭代。预热 3 步，在第 4 至 13 步保留逐步诊断，关闭快照和检查点。固定的三组对照分别回答以下问题。

- 周期涡从 $32^3$ 加密到 $64^3$，Box 边长上限同为 16，压力迭代和吞吐如何变化？
- 在 $64^3$ 上把 Box 边长上限由 16 调到 32，Box 数由 64 个降到 8 个。相同工作量下，耗时和内存如何变化？
- 在 $64^3$、Box 边长 16 上换成剪切流，零右端会跳过 MLMG 迭代。这个对照保留预测、散度检查、状态刷新及诊断。两种流场的差值不能直接当作求解器独占时间。

[计时起止](../../src/simulation/Run.cpp)覆盖试算、动量、投影、共享面同步、速度重构、质量检查、接受和末尾设备同步。取各进程本地用时的最大值，不含建网、首步前准备、计时结果归约、内存统计归约和日志打印。脚本另测从启动进程到退出的墙钟时间，含预热及启动器开销。两种时间不能直接相减来估算初始化。

`endpoints` 用相同的网格、分区、步长和迭代设置另跑一次，在第 13 步写快照，不取计时值。各算例以所选的第一个后端为参照，优先取串行。两种分盒的 $64^3$ 周期涡均与 Box 边长 16 的参照比较。检查两份汇总中的提交号、各后端程序摘要是否一致，再使用 `steps` 的计时结果。

后端一致时也可能共同偏离解析解。脚本要求涡的压力与解析压力模态内积为正，可识别压力反号。仍须复核 `velocity_l2`、`face_l2` 和 `pressure_l2` 的绝对大小，尤其要留意幅值发生变化而符号不变的情况。第 13 步没有单设正式误差阈值。

每次先对 10 步取算术平均，三次均值的中位数作为基准，保留三次原值。若同一组两次记录的启动时间和原始日志摘要均相同，重算时拒绝该组。P95 取合并 30 步从小到大第 29 个样本。吞吐取全域单元数除以基准时间。内存峰值从进程启动起累计，报告各进程中最大的 FAB 与 Linux RSS，不等于总内存或整卡显存。MPI 加速比使用同一 MPI 程序的单进程耗时作分子。

## 如何核对数据移动

[可选计数](traffic.py)仅用于 Linux、CMake Unix Makefiles、GNU 链接器、每进程一个主机执行线程的本地构建。只在可信构建目录上运行。脚本复用原链接命令及目标文件，在新目录生成单独的计数程序。MPI 版用 PMPI，CUDA 版使用运行时函数的链接包装，CUDA 头文件默认取自 `/usr/local/cuda/include`，可设置 `CUDA_HOME`。

```bash
python3 tests/performance/traffic.py "$out/traffic" --mpi "$MPI" --cuda "$CUDA"
```

[计数范围](Traffic.cpp)包括多进程通信域上的 `MPI_Allreduce`、发往其他进程的 `MPI_Isend` 及其有效载荷、`cudaLaunchKernel`、`cudaStreamSynchronize` 和 `cudaMemcpyAsync` 的调用与请求字节。分别运行 4、5、6 步，保留两组相邻总数之差。若差值不相同，`varying` 标出该项，不能把它当作固定的每步增量。记录的是 API 调用，不能推出链路总字节、设备实际等待时间或关键路径占比。计数程序的耗时不纳入整步基准。

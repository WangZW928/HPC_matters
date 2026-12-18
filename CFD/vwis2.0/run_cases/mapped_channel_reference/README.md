# 正交拉伸网格上的 Poiseuille 流 · C8-G1

[算例目录](../README.md) · [算例与计算结果](../../_Docs/07_算例与计算结果.md#拉伸网格上的平板层流) · [基准实现](../../amrex_port/benchmarks/MappedChannelReferenceCase.cpp) · [作图记录](raw/figure_manifest.json)

从解析稳态剖面出发，壁法向网格每加密一倍，速度误差约降至四分之一，壁面剪应力误差下降得慢一些。下面两幅图给出两种检查方法。

## 解析剖面保持得怎样

流动沿 **z** 方向，x、z 周期，$y=0,1$ 两壁静止无滑移。网格为 $8\times N_y\times8$，只有 y 方向作正交拉伸，参数为 0.35。取 $\nu=0.01$，恒定体力加速度 $g_z=0.12$ 代表单位密度下的平均压力梯度驱动。此时

$$
w(y)=\frac{g_z}{2\nu}y(1-y)=6y(1-y),\qquad
Q=\int_0^1 w(y)\,dy=1,\qquad
\nu\,w'(0)=-\nu\,w'(1)=0.06.
$$

![三档流向速度与解析抛物线几乎重合，右侧对数坐标显示单元中心的绝对误差随加密降低。](figures/profiles.png)

*曲线连接单元中心采样点，误差使用各自的物理坐标直接计算，未用插值后的曲线。* [矢量图](figures/profiles.svg) · [16 层](raw/mapped_channel_16.csv) · [32 层](raw/mapped_channel_32.csv) · [64 层](raw/mapped_channel_64.csv)

先将解析解写入单元中心，计算对流项、黏性项和体力之和的体积加权均方根，记为稳态残差。随后用 $\Delta t=10^{-4}$ 推进 100 步至 $t=0.01$，测量速度、流量和壁面剪应力误差。该实验检验离散后的平衡及短时保持能力。求解器分别处理零均值压力修正和外加的恒定驱动。

## 各量的收敛速度

| $N_y$ 与报告 | 速度 $L_2$ 误差 | 初始稳态残差 | 流量相对误差 | 两壁最大绝对剪应力误差 |
| ---: | ---: | ---: | ---: | ---: |
| [16](raw/mapped_channel_16.json) | 1.1715e-5 | 1.1784e-3 | 2.3074e-3 | 3.6825e-6 |
| [32](raw/mapped_channel_32.json) | 2.9648e-6 | 2.9904e-4 | 5.7770e-4 | 1.7431e-6 |
| [64](raw/mapped_channel_64.json) | 7.4136e-7 | 7.5041e-5 | 1.4448e-4 | 7.0671e-7 |
| 16 → 32 的阶 | 1.982 | 1.978 | 1.998 | 1.079 |
| 32 → 64 的阶 | 2.000 | 1.995 | 1.999 | 1.302 |

![双对数加密曲线。速度、稳态残差和流量接近二阶，壁面剪应力在两次加密中的阶数介于 1.07 与 1.31 之间。](figures/convergence.png)

*每次加密的阶由原始报告的未舍入值按 $p=\log_2(E_N/E_{2N})$ 计算。图中的斜率参考线在 16 层处对齐，并未对数据做回归。* [矢量图](figures/convergence.svg)

三份报告中，扣除常数的压力修正和面通量散度的最大绝对值均为 0。流量与速度接近二阶，壁面导数仍是精度限制。本例的物理定义可追溯到原 VWiS 的入口抛物线与 `-dpdz` 驱动，使用解析解作参照，未运行原 PETSc 可执行文件。原程序对照见[独立复演](../../amrex_port/tests/legacy_replay/README.md)。

## 在远程计算节点复核

按[构建说明](../../_Docs/04_编译与运行.md)准备启用测试的 CPU 版本。该基准使用一个进程。[自动检查](../../amrex_port/tests/c8_mapped_channel_convergence.cmake)要求速度、残差及流量的相邻误差比大于 2.5，壁面剪应力误差比大于 1.8，并另行检查最细网格的绝对阈值。

~~~bash
ctest --test-dir "${AVWIS_BUILD:?}" -R '^avwis_c8_g1_mapped_channel_reference$' \
  --no-tests=error --output-on-failure
~~~

需要重画图时，在独立目录输出三组 JSON 和 CSV。[作图脚本](plot_results.py)从自身所在目录读取 `raw/`，需要 Matplotlib 和 Pillow。

~~~bash
set -eu
out=$(mktemp -d "${AVWIS_RUN_ROOT:?}/mapped-channel.XXXXXXXX")
mkdir "$out/raw"
(
  cd "$out"
  for ny in 16 32 64; do
    stem="mapped_channel_$ny"
    "${AVWIS_BUILD:?}/avwis" "${AVWIS_SOURCE:?}/inputs/c8_$stem.in" \
      avwis.metadata_file="raw/$stem.json" avwis.plane_file="raw/$stem.csv"
  done
)
cp "$AVWIS_SOURCE/../run_cases/mapped_channel_reference/plot_results.py" "$out/"
MPLBACKEND=Agg MPLCONFIGDIR="$out/mpl" python3 -B "$out/plot_results.py"
~~~

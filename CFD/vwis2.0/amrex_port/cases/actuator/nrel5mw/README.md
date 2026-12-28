# 用三种致动模型计算 NREL 5 MW 风轮

[程序与输入](../README.md) · [载荷与文献对照](../../../../_Docs/verification/NREL五兆瓦风轮与叶尖修正.md) · [叶尖涡与变转速反馈](../../../../_Docs/verification/叶尖涡与变转速反馈.md)

这组算例用同一副叶片计算致动线、致动面和带旋流的致动盘。风轮直径 126 m，轮毂半径 1.5 m，三片叶片，桨距 0°。来流沿轴向，速度 8 m/s。风轮以 9.1552 rpm 旋转，叶尖速比约 7.55。工况取自[Selvatici 与 Stevens（2025）](https://doi.org/10.1016/j.renene.2024.122265)第 2 节。5 MW 是参考机型的额定功率，本工况在额定风速以下。

## 在计算节点跑五圈

按[构建说明](../README.md#在计算节点运行)设置三个目录并构建 `avwis_actuator_flow`。以下命令需 Python 3.9 或更高版本，只用标准库。用新目录接收结果。

~~~bash
case_dir="$AVWIS_SOURCE/cases/actuator/nrel5mw"
exe="$AVWIS_BUILD/avwis_actuator_flow"
work=$(mktemp -d "$AVWIS_RUN_ROOT/nrel.XXXXXXXX")
cd "$work" || exit 1
python3 -B "$case_dir/run.py" --exe "$exe" --out tip16 --model all \
    --turns 5 --cells-per-diameter 16 --tip --plot
cat tip16/turns.csv
~~~

`--model` 也可以单选 `line`、`surface` 或 `disk`。每个模型单独写逐步 CSV 和运行日志。`turns.csv` 按整圈做梯形积分，给出每圈平均的推力系数 `ct`、功率系数 `cp` 与最大散度。`--plot` 保留初末两帧速度、压力和流体加速度源，例如 `tip16/line-fields/plt00480`。初始流场均匀，第一圈含启动过程。

| 选项 | 使用方法 |
| --- | --- |
| `--tip` | 用两次叶素动量（BEM）计算得到的速度比修正气动载荷。去掉该项并换输出目录可做对照 |
| `--cells-per-diameter N` | 默认 12。默认计算域沿 x 从 −1.5D 到 2.5D，横向各 3D，共 4N × 3N × 3N 个单元。D 为风轮直径 |
| `--wide` | 计算域各向加倍，保持格距不变。单元数增至八倍 |
| `--focus` | 近尾流小域，沿 x 从 −D 到 2D，横向各 2D。与 `--wide` 互斥。外边界更近，只用于灵敏度试验 |
| `--subdivisions M` | 每段均分为 M 份，默认 1。子段中点单独取样和算力，沿用原段的翼型、弦长、扭角和修正倍率 |
| `--advection mc` | 用单调中心差分（MC）限制迎风重构的斜率。默认 `upwind` |
| `--vortex`、`--plot-interval J` | 前者在速度、压力和源项之后写三个涡量分量及 Q。后者每 J 步加写一帧。默认保留初末两帧 |
| `--final-only` | 只写末步三维场。可与 `--vortex` 合用，不能同时指定 `--plot-interval` |
| `--pressure-solver tensor` | 单个 CUDA 进程、单块均匀网格上用张量积直接解。默认 `cg`，可分块或多进程运行 |
| `--kernel-width S` | 指定三次样条的物理尺度，单位 m，至少一个格距。默认 0 表示随格距改变。每个方向的支撑半宽为 2S |
| `--steps-per-turn K` | 默认 96。时间步为 60/(9.1552 K) 秒。线和面的叶尖每步最多走一格。每直径 32 格可用 120 步 |
| `--coupling explicit` | 每步只用起点载荷。算例默认 `predict_correct`，同时采用起点和预测终点的载荷 |
| `--ranks M`、`--max-grid-size L` | MPI 进程数和各分块最大边长，默认 1 和 24。多卡时在启动环境把每个本地进程绑定到不同的卡 |

三个模型都沿展向使用 17 个不等宽的叶素。线每片取 17 点。面每个叶素在弦向取 5 点，平均速度后算一次升阻力，沿弦等分。盘固定 64 个方位，在每个方位用局部流速和转速算叶素力，乘以 3/64 后累加。因此即使转轴转动，盘也没有逐片扫过的周期。直接运行求解器时盘的方位数默认 24，复算本例需加 `actuator.azimuthal=64`。

## 观察叶尖涡

沿用上文的 `case_dir`、`exe` 和工作目录。每直径 48 格、每圈 216 步，第三圈末两帧相隔 36 步，风轮转过 60°。读取 AMReX 场和统计方位信号需 NumPy 与 SciPy。

~~~bash
python3 -B "$case_dir/run.py" --exe "$exe" --out near48 --model line \
    --focus --cells-per-diameter 48 --max-grid-size 192 --turns 3 --steps-per-turn 216 \
    --subdivisions 3 --tip --advection mc --vortex --plot-interval 612
python3 -B "$AVWIS_SOURCE/tests/ibm/actuator_vortex.py" --run L48 near48 --out profiles
~~~

`near48/line-fields/plt00648` 保存第三圈末的三维场。`profiles/stations.csv` 按下游距离列出叶尖环带的正 Q 峰值、三阶方位幅值和相位。`profiles/summary.csv` 汇总下游 0.125D 至 0.5D 内的结果。改变网格时同步检查时间步和核宽。[对照试验](../../../../_Docs/verification/叶尖涡与变转速反馈.md)给出同一色标下的线、面、盘结果及相位判据。

## 比较叶尖涡的网格差异

在同一台计算节点上沿用上文的目录变量。下例需要支持张量积压力求解的 CUDA 构建，后处理还需要 NumPy 和 SciPy。每直径 108 格时共有 45,349,632 个单元，单帧 11 个双精度分量约 4 GB。三维场只写第三圈末一帧。运行前应留足显存和存储空间。

~~~bash
tools_dir="$AVWIS_SOURCE/tests/ibm"
python3 -B "$tools_dir/actuator_convergence.py" --self-test
for n in 32 48 72 108; do
    python3 -B "$case_dir/run.py" --exe "$exe" --out "grid$n" --model line \
        --turns 3 --steps-per-turn 432 --cells-per-diameter "$n" --tip \
        --kernel-width 3.9375 --subdivisions 3 --advection mc --vortex --final-only \
        --pressure-solver tensor --max-grid-size 512 || exit 1
done
python3 -B "$tools_dir/actuator_convergence.py" --runs grid32 grid48 grid72 grid108 --out grid-report
~~~

用默认域，每圈步数固定，样条尺度取最粗网格的一个格距。若省去 `--kernel-width`，尺度会随加密缩小。脚本会核对 `inputs.json` 中的几何、翼型、输入和修正表摘要，以及日志、逐步轨迹、每圈均值和末场。比较时必须保留这些文件。按递增顺序提供至少三档网格。若只改时间步，固定网格重跑一次并增加每圈步数，再用 `--axis time --runs 粗时间步目录 细时间步目录 --out time-report`。

[网格验证记录](../../../../_Docs/verification/叶尖涡网格收敛.md)给出采样方法和判据。`changes.csv` 给出相邻两档间的差异，`screens.csv` 对最后两次加密逐项判断，`estimates.csv` 只在三档数据允许时给出表观阶和外推值。实际空间分辨率由原始网格决定。

## 检查叶尖修正

~~~bash
python3 -B "$case_dir/bem.py" --case "$case_dir" --out bem
cat bem/summary.csv
"$exe" "$case_dir/rotor.in" "actuator.elements=$case_dir/elements.dat" \
    "actuator.airfoils=$case_dir/airfoils.dat" actuator.model=surface \
    actuator.tip_ratios=bem/tip_ratios.dat actuator.output=surface-tip.csv
~~~

这个短算只推进 [rotor.in](rotor.in) 中的 12 步。表格路径相对运行目录解析。[bem.py](bem.py) 对指定工况分别关闭和启用 Prandtl 叶尖损失，写出 `summary.csv`、逐叶素的 `radial.csv` 和 `tip_ratios.dat`。后者按行给半径、叶尖速比、桨距角（度）、叶片数、轴向速度比和相对切向速度比。程序核对前四列，要求后两列为正。修改弦长、扭角或翼型后须用新数据重新计算，推荐直接用 [run.py](run.py) 的 `--tip`。该表只对应给定转速和来流下的定速工况。

## 让转轴受力加速

下面用同一副叶片，先定速两步，再按气动力矩、外矩和阻尼更新转速。转轴参数仅供测试。换成线或面时去掉 `actuator.azimuthal`。

~~~bash
python3 -B "$case_dir/bem.py" --case "$case_dir" --out curve \
    --tsr-grid 6 7 7.550001128813134 8 9 10
"$exe" "$case_dir/rotor.in" "actuator.elements=$case_dir/elements.dat" \
    "actuator.airfoils=$case_dir/airfoils.dat" actuator.model=disk actuator.azimuthal=64 \
    actuator.tip_curve=curve/tip_curve.dat actuator.subdivisions=3 actuator.advection=mc \
    actuator.inertia=4e7 actuator.hold_steps=2 actuator.generator_damping=1e6 \
    actuator.applied_torque=-12345 actuator.output=free.csv actuator.checkpoint=free12
~~~

`curve_summary.csv` 列出每档有无叶尖损失的 BEM 结果。`tip_curve.dat` 沿用六列格式，按叶尖速比严格递增分组，每组都要按叶素表顺序列全 17 行。程序按风轮瞬时转速、半径和入口速度计算叶尖速比，逐段线性插值。预测转速与接受转速分别查表。超出范围会停止计算，应先选取覆盖预期转速的有效工况。若要从零起转，可省去 `actuator.tip_curve`。续算须保持原表内容、对流格式和每段采样数。

`rotor.in` 使用单位密度、运动黏度 1.5 × 10⁻⁵ m²/s。力、转矩、功率和惯量按密度归一，比较无量纲系数时直接读 `ct` 和 `cp`。转轴功核算用 `torque_used`、角度增量以及同一步的阻尼和外矩功率。模型只处理刚性风轮和单根轴，尚未计入机舱、塔架、叶片弹性或变桨控制。

## 几何与翼型数据

[叶素表](elements.dat)的五列是中点半径、宽度、弦长、扭角和翼型编号。长度用 m，角度用度。按 [Jonkman 等的 NREL 报告表 3-1](https://www.nrel.gov/docs/fy09osti/38060.pdf#page=18)和 [OpenFAST 的 AeroDyn 叶片表](https://github.com/OpenFAST/r-test/blob/dd5feaaaa500ba7283140107806300d551cff0a7/glue-codes/openfast/5MW_Baseline/NRELOffshrBsline5MW_AeroDyn_blade.dat)，取 19 行中的 17 个内部截面，保留弦长、扭角和编号。两端各三段的宽度均为 8.2/3 m，中间十一段各为 4.1 m。从 1.5 m 起累加计算段中点，避免使用取整后的半径造成缝隙。忽略预锥和截面偏置。

[极线表](airfoils.dat)由 [OpenFAST 的八份翼型数据](https://github.com/OpenFAST/r-test/tree/dd5feaaaa500ba7283140107806300d551cff0a7/glue-codes/openfast/5MW_Baseline/Airfoils)提取，按编号分组，每组按攻角升序覆盖 −180° 到 180°。编号 1 至 8 分别对应 `Cylinder1`、`Cylinder2`、`DU40_A17`、`DU35_A17`、`DU30_A17`、`DU25_A17`、`DU21_A17`、`NACA64_A17`。只取攻角（度）、升力和阻力系数，增加首列编号，省去俯仰力矩和非定常参数。两张表均从 `OpenFAST/r-test` 的 `dd5feaaaa500ba7283140107806300d551cff0a7` 版本改编，随附该数据的 [Apache 2.0 许可证](LICENSE)。

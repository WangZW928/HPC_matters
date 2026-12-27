# 用三种致动模型计算 NREL 5 MW 风轮

[程序与输入](../README.md) · [载荷、近尾流与文献对照](../../../../_Docs/verification/NREL五兆瓦风轮与叶尖修正.md)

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
| `--kernel-width S` | 指定三次样条的物理尺度，单位 m，至少一个格距。默认 0 表示随格距改变。每个方向的支撑半宽为 2S |
| `--steps-per-turn K` | 默认 96。时间步为 60/(9.1552 K) 秒。线和面的叶尖每步最多走一格。每直径 32 格可用 120 步 |
| `--coupling explicit` | 每步只用起点载荷。算例默认 `predict_correct`，同时采用起点和预测终点的载荷 |
| `--ranks M`、`--max-grid-size L` | MPI 进程数和各分块最大边长，默认 1 和 24。多卡时在启动环境把每个本地进程绑定到不同的卡 |

三个模型都沿展向使用 17 个不等宽的叶素。线每片取 17 点。面每个叶素在弦向取 5 点，平均速度后算一次升阻力，沿弦等分。盘固定 64 个方位，在每个方位用局部流速和转速算叶素力，乘以 3/64 后累加。因此即使转轴转动，盘也没有逐片扫过的周期。直接运行求解器时盘的方位数默认 24，复算本例需加 `actuator.azimuthal=64`。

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

下面用同一副叶片，先定速两步，再按气动力矩、外矩和阻尼更新转速。转轴参数仅供测试。变速时省去单工况的速度比表，换成线或面时也要去掉 `actuator.azimuthal`。

~~~bash
"$exe" "$case_dir/rotor.in" "actuator.elements=$case_dir/elements.dat" \
    "actuator.airfoils=$case_dir/airfoils.dat" actuator.model=disk actuator.azimuthal=64 \
    actuator.inertia=4e7 actuator.hold_steps=2 actuator.generator_damping=1e6 \
    actuator.applied_torque=-12345 actuator.output=free.csv actuator.checkpoint=free12
~~~

`rotor.in` 使用单位密度、运动黏度 1.5 × 10⁻⁵ m²/s。力、转矩、功率和惯量按密度归一，比较无量纲系数时直接读 `ct` 和 `cp`。转轴功核算用 `torque_used`、角度增量以及同一步的阻尼和外矩功率。模型只处理刚性风轮和单根轴，尚未计入机舱、塔架、叶片弹性或变桨控制。

## 几何与翼型数据

[叶素表](elements.dat)的五列是中点半径、宽度、弦长、扭角和翼型编号。长度用 m，角度用度。按 [Jonkman 等的 NREL 报告表 3-1](https://www.nrel.gov/docs/fy09osti/38060.pdf#page=18)和 [OpenFAST 的 AeroDyn 叶片表](https://github.com/OpenFAST/r-test/blob/dd5feaaaa500ba7283140107806300d551cff0a7/glue-codes/openfast/5MW_Baseline/NRELOffshrBsline5MW_AeroDyn_blade.dat)，取 19 行中的 17 个内部截面，保留弦长、扭角和编号。两端各三段的宽度均为 8.2/3 m，中间十一段各为 4.1 m。从 1.5 m 起累加计算段中点，避免使用取整后的半径造成缝隙。忽略预锥和截面偏置。

[极线表](airfoils.dat)由 [OpenFAST 的八份翼型数据](https://github.com/OpenFAST/r-test/tree/dd5feaaaa500ba7283140107806300d551cff0a7/glue-codes/openfast/5MW_Baseline/Airfoils)提取，按编号分组，每组按攻角升序覆盖 −180° 到 180°。编号 1 至 8 分别对应 `Cylinder1`、`Cylinder2`、`DU40_A17`、`DU35_A17`、`DU30_A17`、`DU25_A17`、`DU21_A17`、`NACA64_A17`。只取攻角（度）、升力和阻力系数，增加首列编号，省去俯仰力矩和非定常参数。两张表均从 `OpenFAST/r-test` 的 `dd5feaaaa500ba7283140107806300d551cff0a7` 版本改编，随附该数据的 [Apache 2.0 许可证](LICENSE)。

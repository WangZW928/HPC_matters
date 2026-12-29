# AVWiS · VWiS 2.0 的 AMReX 移植

[首次运行](amrex_port/README.md#构建与首次运行) · [参数索引](amrex_port/PARAMETERS.md) · [沿用旧版调用方式](_Docs/04_编译与运行.md#按旧版方式启动) · [算例与计算结果](_Docs/07_算例与计算结果.md) · [程序与参数](amrex_port/README.md) · [开发手册](_Docs/README.md) · [移植清单](_Docs/AMReX移植任务清单.md)

**现在可以算三维不可压缩流动、湍流通道、浸入物体、刚体流固耦合和风轮尾迹。** [移植版](amrex_port/)使用单层结构网格，流体为单相、常密度。[原版 PETSc 程序](vwis2.0/)保留用于复演。原版的刚体运动已有逐步对照，致动线、面、盘是移植版新增的风轮模型。

2026 年 12 月 28 日，按[任务清单](_Docs/AMReX移植任务清单.md)的 53 项统计，22 项完成、24 项进行中、7 项未开始。IBM 完成 3 项、另 2 项在做，FSI 完成 2 项、另 2 项在做。**运动载荷、局部守恒和结构响应的联合验收仍未完成。** 各项工作量差别大，项数不能当成完成百分比。

## 选择求解器

| 要算什么 | 程序与输入 | 已有结果和限制 |
| --- | --- | --- |
| 曲线网格、开放通道、CN 与 BDF2、LES | [`avwis_general_flow`](amrex_port/README.md#构建与首次运行) 和 [`avwis_nasa_bump_channel`](amrex_port/examples/bump.in) | [三维制造解](_Docs/07_算例与计算结果.md#三维曲线网格的精度与守恒)的速度空间阶为 1.996。[凸起通道](_Docs/07_算例与计算结果.md#凸起通道的压力与出口)配对网格压降与 PETSc 相差不超过 $2.03\times10^{-10}$，完整网格仍有分辨率影响 |
| 方腔、平板层流、涡和解析基准 | [`avwis`](run_cases/README.md) | [拉伸通道](_Docs/07_算例与计算结果.md#拉伸网格上的平板层流)最后两档的速度阶为 2.000，壁面剪应力阶为 1.302 |
| 静止和振荡圆柱、受力平移、多体、定轴转子 | [`avwis_ibm_flow`](amrex_port/cases/ibm/README.md) | [静止圆柱复演](_Docs/verification/静止圆柱原版动量.md)四步速度误差 $7.09\times10^{-12}$。[受力圆柱和厚叶片](_Docs/07_算例与计算结果.md#受力圆柱与刚性转子)能算，阻力和整圈轴功仍有差异 |
| NREL 5 MW 风轮定速、变速、尾迹和叶尖涡 | [`avwis_actuator_flow`](amrex_port/cases/actuator/nrel5mw/README.md) | [每直径 108 格的致动线](_Docs/verification/叶尖涡网格收敛.md)第三圈平均 $C_T=0.872710$、$C_P=0.603374$。可见三条涡带，涡核强度和宽度尚未收敛 |
| 多卡平板通道长时统计 | [`avwis_turbulent_channel`](amrex_port/cases/full512/README.md) | [full512](_Docs/07_算例与计算结果.md#湍流通道与-dns) 的体积平均流向速度比 DNS 低 1.135%，近壁法向脉动剖面误差 10.05%。已做[换卡续算](_Docs/07_算例与计算结果.md#换卡续算与性能) |
| 原 VWiS 通道离散和壁面处理 | [`avwis_vwis_turbulent_channel`](_Docs/06_湍流通道与DNS验证.md#原生-vwis-运行) | 从已发展场起算，目前限单进程。[两条粗网格轨迹](_Docs/07_算例与计算结果.md#近壁阻尼改善了什么)的流量和均速误差都超过 5% |

不同程序有各自的网格、边界和检查点格式。一般非正交网格上的移动 IBM、柔性叶片、非共形接口和多层 AMR 尚未完成。见[支持范围](_Docs/00_整体架构.md#哪些组合可用)和[固定网格加密与 AMR 的区别](_Docs/08_局部加密与AMR.md)。

## 从一个算例开始

1. 在远程计算节点按[编译与运行](_Docs/04_编译与运行.md)准备 AMReX 26.04 和所需驱动。已有旧版脚本时，先看 [`test_` 和 `control.dat` 的适用范围](_Docs/04_编译与运行.md#按旧版方式启动)。可用 `"$AVWIS_BUILD/test_" --dry-run` 核对实际程序和步数。
2. 初次试算可选[扭曲通道四步](amrex_port/README.md#构建与首次运行)、[受力圆柱三步](_Docs/04_编译与运行.md#运行受力圆柱)或[三种风轮短算例](amrex_port/cases/actuator/README.md)。多卡通道先用 [32 步启动和 64 步续算](amrex_port/cases/full512/README.md)，直接用 full512 完整输入会推进到 192,000 步。
3. 复算叶尖涡时，按[定核宽网格试验](amrex_port/cases/actuator/nrel5mw/README.md#比较叶尖涡的网格差异)准备翼型、叶素和修正表。108 格三圈用单卡 A100 直接解实测约 22 分钟。[硬件对照](_Docs/verification/风轮算例单节点耗时.md)另用三组都能运行的 CG 计时。

## 已有计算结果

[![NREL 5 MW 致动线第三圈末的三条叶尖涡带和穿轴截面](_Docs/figures/actuator-grid/vortices.png)](_Docs/07_算例与计算结果.md#风轮载荷与叶尖涡)

*每直径 108 格，来流 8 m/s，转速 9.1552 rpm。* [三种模型的区别](_Docs/风力机开发计划.md#风力机用哪种模型) · [原始统计表](_Docs/figures/actuator-grid/summary.csv) · [转轴释放](_Docs/verification/叶尖涡网格收敛.md#转轴释放)

![full512 下壁上方 y⁺ = 14.871 的流向速度脉动。41 帧覆盖 T = 20 至 60，蓝色低于瞬时平面均速，暖色高于均速。](_Docs/figures/full512/motion/near.gif)

*固定高度观察近壁条带。每帧相隔 3,200 步，横向为流向，颜色表示相对当帧平面均速的偏差。快照间隔较大，不能据此量出单条条带的移动速度。* [静态图](_Docs/figures/full512/fields/near-wall.png) · [壁法向扫描](_Docs/figures/full512/motion/scan.gif) · [三维涡结构](_Docs/figures/full512/motion/orbit.gif)

[![full384 和 full512 的均速、三分量脉动、雷诺剪应力和总剪应力与 DNS 的对照。](_Docs/figures/full512/profiles/full-domain.png)](_Docs/06_湍流通道与DNS验证.md#与-dns-同尺寸的周期域)

*黑点为 Lee–Moser 直接数值模拟（DNS），橙色为粗档，蓝色为细档。阴影表示八个等长时间块之间的一个标准差。网格、时间步和滤波宽度同时改变。* [近壁放大](_Docs/figures/full512/profiles/near-wall.png) · [一维能谱](_Docs/06_湍流通道与DNS验证.md#细档近壁能谱) · [图集与读图说明](_Docs/figures/full512/README.md)

## 开发入口

- [小算例数据](run_cases/README.md)保留方腔与平板层流的原始 CSV、误差表和作图脚本。[full512 算例](amrex_port/cases/full512/README.md)提供多卡短测和重启步骤。
- [源码与模块对照](_Docs/01_模块详解.md)按物理量定位实现。[数据流](_Docs/02_数据流与求解流程.md)说明一次推进何时提交、何时回滚。
- [回归索引](amrex_port/tests/README.md)区分程序运行成功、物理判据和跨后端误差。[原程序复演](amrex_port/tests/legacy_replay/README.md)列出对照所需依赖与修改。
- [参考文献](papers/)和[历史记录](_History/README.md)保留离散来源及历次实验条件。

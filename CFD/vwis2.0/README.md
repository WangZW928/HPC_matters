# AVWiS · 基于 AMReX 的三维不可压缩流求解器

[首次运行](amrex_port/README.md#构建与首次运行) · [参数索引](amrex_port/PARAMETERS.md) · [算例与计算结果](_Docs/07_算例与计算结果.md) · [编译与运行](_Docs/04_编译与运行.md) · [程序与参数](amrex_port/README.md) · [开发手册](_Docs/README.md) · [验证与待办](_Docs/AMReX移植任务清单.md)

AVWiS 在单层结构网格上求解单相、常密度不可压缩流动。一般曲线网格由积分面通量连接动量方程和压力投影。平板通道另有两套求解器，用于长时间湍流统计和原 VWiS 离散对照。实现位于 [amrex_port](amrex_port/)，[原 PETSc 代码](vwis2.0/)用于核对算法与复演算例。

![full512 下壁上方 y⁺ = 14.871 的流向速度脉动。41 帧覆盖 T = 20 至 60，蓝色低于瞬时平面均速，暖色高于均速。](_Docs/figures/full512/motion/near.gif)

*固定高度观察近壁条带。每帧相隔 3,200 步，横向为流向，颜色表示相对当帧平面均速的偏差。快照间隔较大，不能据此量出单条条带的移动速度。* [静态图](_Docs/figures/full512/fields/near-wall.png) · [壁法向扫描](_Docs/figures/full512/motion/scan.gif) · [三维涡结构](_Docs/figures/full512/motion/orbit.gif)

## 选择求解器

| 想计算什么 | 可执行文件 | 方法和当前边界 |
| --- | --- | --- |
| 一般三维非正交网格上的流动 | [`avwis_general_flow`](amrex_port/applications/flow/AVWiSGeneralFlow.cpp) | 内置扭曲通道或导入外部网格。支持全压力联合推进、VWiS 增量投影、CN、CN 启动的 BDF2，以及常系数和动态 LES |
| 有进出口的贴体通道 | [`avwis_nasa_bump_channel`](amrex_port/applications/flow/bump/) | 低 K 入口、高 K 出口，支持外部网格、入口速度、检查点和 VTK 输出 |
| 笛卡尔或正交拉伸网格上的基准 | [`avwis`](amrex_port/applications/cartesian/) | 选择 `solve`、`case_*` 或 `benchmark_*`。可用周期边界、部分物理边界和特定弱剪切映射，组合受算例限制 |
| 静止或给定平移的浸入物体 | [`avwis_ibm_flow`](amrex_port/applications/ibm/AVWiSIBMFlow.cpp) | 单层均匀笛卡尔网格、三角面镜像点插值、压力投影及表面载荷。[静止与振荡圆柱](amrex_port/cases/ibm/README.md) |
| 从三维扰动计算充分发展的平板湍流 | [`avwis_turbulent_channel`](amrex_port/applications/channel/mac/) | 交错网格（MAC）、三级 Runge–Kutta、周期平面 Fourier 投影。支持 MPI 多卡、跨节点与换卡续算 |
| 比较原 VWiS 时间积分、闭合和壁面处理 | [`avwis_vwis_turbulent_channel`](amrex_port/applications/channel/native/) | 从已发展的 MAC 场导入初值，再用原生增量投影推进。当前为单进程，可分多个 AMReX 盒 |

通用驱动和专用通道有各自的参数、压力时间层及检查点格式。六个入口在关闭测试时都可构建。`avwis_contracts` 等验证程序需要 `BUILD_TESTING=ON`。非共形接口、曲线网格浸入边界、双向流固耦合和多层自适应加密仍待移植。详见[支持范围](_Docs/00_整体架构.md#哪些组合可用)。

原版 VWiS 和 AVWiS 都能在固定网格上局部加密。整面壁层可沿法向拉伸。若只想加密凸起附近或跟踪移动尾迹，见[正交非均匀网格与 AMR 的图解和单元数对比](_Docs/08_局部加密与AMR.md)。

## 从一个算例开始

1. 在已分配的远程计算节点，按[构建指南](_Docs/04_编译与运行.md)准备 C++17、CMake 和[锁定的 AMReX 26.04](amrex_port/amrex_version.lock)。依赖为三维双精度，需启用线性求解器。
2. 首次运行可选[扭曲通道四步示例](amrex_port/README.md#构建与首次运行)，查看 `flow.json` 的状态和时间序列，用 ParaView 打开 `flow-vtk/flow.pvts`。想先看已有数据，可直接打开[方腔流线](run_cases/lid_driven_cavity/README.md)和[层流通道的三档加密](run_cases/mapped_channel_reference/README.md)。
3. 多卡使用 [full512 的 32 步启动与 64 步续算](amrex_port/cases/full512/README.md)。直接运行未覆盖参数的 [inputs](amrex_port/cases/full512/inputs) 会推进到 **192,000 步**。正式计算的流场和长时采样文件另行保存。

## 已有计算结果

| 验证对象 | 观测结果 | 适用范围 |
| --- | --- | --- |
| [三维制造解](_Docs/03_关键算法.md#三维制造解和空间加密) | 16³ → 32³ 的速度、压力、积分面通量空间阶分别为 1.996、1.974、1.959 | 光滑、全周期曲线网格，体积加权 $L_2$ |
| [凸起通道](_Docs/07_算例与计算结果.md#凸起通道的压力与出口) | 配对网格用原生增量投影与四号出口，压降相对差不超过 $2.03\times10^{-10}$ | 相同输入和边界下与 PETSc 诊断版对照，完整网格的压力仍对分辨率敏感 |
| [浸入圆柱](_Docs/09_浸入边界法.md) | 静止 12 步和横向振荡一周期，逐步核对单元分类、壁面法向通量、流体散度和升阻力输出 | 规定运动的功能回归。升阻力系数随网格收敛和涡脱落统计待验证 |
| [平板通道 LES](_Docs/07_算例与计算结果.md#湍流通道与-dns) | `full512` 的体积平均流向速度比 DNS 低 1.135%，近壁法向脉动剖面误差为 10.05% | MAC 长时统计，驱动摩擦速度归一化。原生通道两条粗网格轨迹的均速均未达到 5% 阈值 |
| [换卡续算与性能](_Docs/07_算例与计算结果.md#换卡续算与性能) | MAC 经 1 → 2 → 4 → 8 → 1 卡续算，终态速度最大绝对差低于 $2.49\times10^{-14}$ | 独立短轨迹与旧单卡连续解对照。固定网格下，本次同节点双卡最快 |

[![full384 和 full512 的均速、三分量脉动、雷诺剪应力和总剪应力与 DNS 的对照。](_Docs/figures/full512/profiles/full-domain.png)](_Docs/06_湍流通道与DNS验证.md#与-dns-同尺寸的周期域)

*黑点为 Lee–Moser 直接数值模拟（DNS），橙色为粗档，蓝色为细档。阴影表示八个等长时间块之间的一个标准差。网格、时间步和滤波宽度同时改变。* [近壁放大](_Docs/figures/full512/profiles/near-wall.png) · [一维能谱](_Docs/06_湍流通道与DNS验证.md#细档近壁能谱) · [图集与读图说明](_Docs/figures/full512/README.md)

## 开发入口

- [小算例数据](run_cases/README.md)保留方腔与平板层流的原始 CSV、误差表和作图脚本。[full512 算例](amrex_port/cases/full512/README.md)提供多卡短测和重启步骤。
- [源码与模块对照](_Docs/01_模块详解.md)按物理量定位实现。[数据流](_Docs/02_数据流与求解流程.md)说明一次推进何时提交、何时回滚。
- [回归索引](amrex_port/tests/README.md)区分程序运行成功、物理判据和跨后端误差。[原程序复演](amrex_port/tests/legacy_replay/README.md)列出对照所需依赖与修改。
- [参考文献](papers/)和[历史记录](_History/README.md)保留离散来源及历次实验条件。

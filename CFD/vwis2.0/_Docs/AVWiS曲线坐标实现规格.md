# AVWiS 曲线坐标实现规格

[手册](README.md) · [变量约定](#术语变量关系与冻结约定) · [几何度量](#坐标映射metric-构造与数据模型) · [压力投影](#压力投影设计) · [实现入口](#生产代码入口) · [验证矩阵](#验证矩阵与容差) · [多块网格](#共形多块结构网格)

本规格定义固定曲线网格的离散目标和验证条件。G0–G4 表示几何与物理能力的验收范围，M1–M6 表示待决的算法选择。当前实现覆盖其中的子集，进度以[任务清单](AMReX移植任务清单.md)为准。

阅读现有代码时，先看[曲线网格的推进入口](00_整体架构.md#曲线网格的时间推进入口)与[三维精度和守恒结果](07_算例与计算结果.md#三维曲线网格的精度与守恒)。本页前半部保留设计时的约定，后半部记录[流动算子](#固定网格的联合动量算子)、[VWiS 网格读取](#从-vwis-文件恢复几何)和[时间契约](#曲线通量驱动的时间契约)。

## 适用范围

### 范围与非目标

| 类别 | 本规格范围 | 本阶段非目标 |
| --- | --- | --- |
| 网格 | 单层、逻辑矩形、固定、可正交或非正交的三维映射 | AMR、regrid、移动/变形网格、overset |
| 方程 | 单相、不可压缩、定密度基线；预留面系数 `beta` | 两相 level set、表面张力、可压缩流 |
| 算子 | 度量、变换、散度、梯度、对流、黏性、投影、代数 LES | 带历史的 LES、IBM/EB、FSI、壁函数 |
| 求解 | Cartesian MLMG 基线、正交曲线 MLMG 候选、一般非正交对照/自定义路径 | 未验证前替换 legacy 全部算例 |
| 后端 | CPU double 首先；设计保持 MPI/GPU 可移植 | 首阶段即宣称 GPU 或多层性能完成 |

### 规范语言与证据等级

| 标记 | 含义 |
| --- | --- |
| **必须（MUST）** | 合并生产路径前不可违背；对应验收测试或显式审查项 |
| **应（SHOULD）** | 推荐默认；偏离时必须在设计记录中说明理由和验证替代项 |
| **可（MAY）** | 可选实现，不得成为前序阶段通过的隐含条件 |
| **待决（OPEN）** | 现有资料不足或需实验决策；不得静默假设为 legacy 行为 |
| **推断（INFERENCE）** | 由连续公式或源码结构推得的拟议设计，不声称是 legacy 逐点复刻 |

本规格的连续语义主要来自 [`VFS_算法详解.md` 第 1.1、1.2、1.5 节](../_History/VFS_算法详解.md#11-从不可压缩质量守恒到曲线坐标连续性方程)，迁移边界来自 [`AMReX迁移方案.md` 第 1.2、1.3、2.1、2.2 节](./AMReX迁移方案.md#12-网格变量和度量)，当前 Cartesian 证据来自 [`AMReX_P2_增量实施测试报告_20260821.md` 最终订正](../_History/AMReX_P2_增量实施测试报告_20260821.md#算法审查订正最终有效2026-08-21) 与 [`AMReX_P4_Cartesian压力投影设计及测试_20260826.md`](../_History/AMReX_P4_Cartesian压力投影设计及测试_20260826.md)。

## 术语、变量关系与冻结约定

### 坐标、指标与朝向

物理坐标和计算坐标分别定义为

$$
\mathbf{x}=(x_1,x_2,x_3),\qquad
\boldsymbol{\xi}=(\xi^1,\xi^2,\xi^3),\qquad
\mathbf{x}=\mathbf{x}(\boldsymbol{\xi}).
$$

重复的拉丁指标求和；$l=1,2,3$ 表示 Cartesian 分量，$m,k=1,2,3$ 表示计算方向。AMReX 数组方向 `dir=0,1,2` 分别对应 $m=1,2,3$。逻辑面 $m$ 的正向固定为 $\xi^m$ 增大方向；`lo` 边界的外法向面积向量是 $-\mathbf S^m$，`hi` 边界的是 $+\mathbf S^m$。

首个实现 **必须** 使用右手、无折叠映射：$J_x>0$ 且所有 $V_c>0$。负值或接近零的 Jacobian/体积是输入错误，不能通过取绝对值修复。

### `Csi/Eta/Zet`、Jacobian 与体积

冻结以下无歧义记号：

$$
J_x=\det\!\left(\frac{\partial\mathbf x}{\partial\boldsymbol\xi}\right),
\qquad
J_\xi=\det\!\left(\frac{\partial\boldsymbol\xi}{\partial\mathbf x}\right)
=\frac{1}{J_x},
$$

$$
\mathbf a^m=J_x\nabla\xi^m
=\frac{1}{J_\xi}\nabla\xi^m.
$$

legacy `Csi/Eta/Zet` 对应三行面积余因子 $\mathbf a^1,\mathbf a^2,\mathbf a^3$，不是裸 $\nabla\xi^m$；legacy `Aj` 对应 $J_\xi$，不是 $J_x$，也不是离散单元体积。该语义由 [`VFS_算法详解.md` 第 1.1 节](../_History/VFS_算法详解.md#11-从不可压缩质量守恒到曲线坐标连续性方程) 说明，并与 legacy [`CurvGrid.C::FormMetrics`](../vwis2.0/CurvGrid.C) 的叉积和取逆行为一致。

本实现 **禁止** 使用无修饰字段名 `J`、`jac` 或 `jacobian`。规范字段名如下：

| 数学量 | 生产名 | 含义 | 物理量纲（$\xi$ 无量纲） |
| --- | --- | --- | --- |
| $J_x$ | `mapping_jacobian_cc` | 正向映射 Jacobian | $L^3$ |
| $J_\xi$ | `inverse_mapping_jacobian_cc` | 逆映射 Jacobian；legacy `Aj` 语义 | $L^{-3}$ |
| $\mathbf a^m$ | `area_cofactor_cc` | cell-centered `Csi/Eta/Zet` 等价量 | $L^2$ |
| $\mathbf S_f^m$ | `face_area_vector_fc[m]` | 离散共享面的有向积分面积向量 | $L^2$ |
| $V_c$ | `cell_volume_cc` | 离散物理单元体积 | $L^3$ |

连续微元 $J_x\,d\xi^1d\xi^2d\xi^3$ 与离散 $V_c$ 只有在特定积分规则下才相等。所有有限体积散度 **必须** 除以 `cell_volume_cc`；不得用 `mapping_jacobian_cc` 或 `1/Aj` 暗代。identity mapping 且计算步长为 $h_m$ 时，$V_c=h_1h_2h_3$，`inverse_mapping_jacobian_cc=1`；若采用单位索引坐标 $h_m=1$ 而把物理尺度放入映射，则 $J_x=V_c$。这两种坐标参数化不得混用。

### `Ucat`、`Ucont` 与单位

冻结

$$
q^m=\mathbf u\cdot\nabla\xi^m,
\qquad
\widehat U_f^m=\mathbf u_f\cdot\mathbf S_f^m.
$$

`Ucat` 存 Cartesian 速度 $\mathbf u=(u_1,u_2,u_3)$；`Ucont[m]` 存积分面体积通量 $\widehat U_f^m$，不是逆变速度 $q^m$，也不是面法向速度。量纲化时 `Ucat` 为 $L/T$、`Ucont` 为 $L^3/T$；当前 legacy 无量纲尺度尚未冻结，因此元数据必须明确写 `nondimensional` 或给出实际尺度，不能因此改变两字段的速度/通量语义。

压力修正采用当前 Cartesian 基线的符号：

$$
\mathcal L\Phi=\frac{\alpha}{\Delta t}D(U^*),
\qquad
U^{m,n+1}_f=U^{m,*}_f-\frac{\Delta t}{\alpha}G_f^m(\Phi),
$$

其中 $\alpha>0$，$D$ 是净积分面通量除体积，$G_f^m$ 是穿过 $m$ 面的压力梯度通量。此约定与当前 [`AVWiSProjection.cpp`](../amrex_port/src/cartesian/AVWiSProjection.cpp) 一致；若 AMReX operator API 返回 $-\nabla\Phi$ 型 signed flux，适配层负责符号转换，数学 API 不改变符号。

## 坐标映射、metric 构造与数据模型

### 连续映射和离散几何

映射提供者必须定义顶点坐标 $\mathbf x_{i+1/2,j+1/2,k+1/2}$。identity 或解析映射可直接求值；文件输入必须给出全局逻辑节点及拓扑/周期元数据。每个四边形面使用固定对角线规则三角化，面上每个三角形的顶点顺序必须使面积向量指向 $+\xi^m$。定义

$$
\mathbf S_t=\frac12(\mathbf x_1-\mathbf x_0)\times(\mathbf x_2-\mathbf x_0),
\qquad
\mathbf S_f^m=\sum_{t\subset f}\mathbf S_t.
$$

共享面只构造一次或在 `OverrideSync` 后由 AMReX owner 值覆盖；相邻单元不得独立生成略有不同的面积向量。离散单元体积使用同一组有向三角面和散度定理：

$$
V_c=\frac13\sum_{f\subset\partial c}\sum_{t\subset f}
s_{c,f}\,\mathbf x_{t,c}\cdot\mathbf S_t,
\qquad
\mathbf x_{t,c}=\frac{\mathbf x_0+\mathbf x_1+\mathbf x_2}{3},
$$

其中 cell 的 `hi` 面 $s_{c,f}=+1$，`lo` 面 $s_{c,f}=-1$。该定义对采用同一三角化的闭合多面体是精确几何体积，并使离散 metric identity

$$
\sum_{m=1}^{3}\left(\mathbf S^m_{f+}-\mathbf S^m_{f-}\right)=\mathbf0
$$

成为逐 cell 的可测条件。对于翘曲四边形，固定对角线是离散几何定义的一部分；**待决门 M1** 将决定是否需要与 legacy `FormMetrics` 的中心叉积规则逐点兼容。

cell-centered $J_x$、$J_\xi$、$\nabla\xi^m$ 和 $\mathbf a^m$ 由同一个坐标差分/体积规则生成，必须满足

$$
\mathbf a^m=J_x\nabla\xi^m,
\qquad
\mathbf a^m\cdot\frac{\partial\mathbf x}{\partial\xi^k}=J_x\delta^m_k.
$$

具体离散规则冻结如下。令 cell center 为八顶点算术平均，$\mathbf x^m_f$ 为该 $m$-face 四顶点的算术平均；在 cell center 以相对两面中心差构造

$$
\mathbf r_{m,c}=\left(\frac{\partial\mathbf x}{\partial\xi^m}\right)_c
\approx\frac{\mathbf x^m_{f+}-\mathbf x^m_{f-}}{h_m},
\qquad
\mathbf B_c=[\mathbf r_{1,c}\;\mathbf r_{2,c}\;\mathbf r_{3,c}].
$$

随后取 $J_{x,c}=\det\mathbf B_c$、$[\nabla\xi^1\;\nabla\xi^2\;\nabla\xi^3]=\mathbf B_c^{-T}$ 和 $\mathbf a_c^m=J_{x,c}\nabla\xi_c^m$。在内部 $m$-face，$\mathbf r_{m,f}$ 用相邻 cell center 差，两个切向 $\mathbf r_{k,f}$ 用该 face 上相对边中点差；物理边界的 $\mathbf r_{m,f}$ 用 mapping 生成的 ghost cell center 做同一中心差。令 $\mathbf B_f$ 由这三列组成并取 $\nabla\xi_f^k=\mathbf B_f^{-T}$，最终存储 $Q_f^{mk}=\mathbf S_f^m\cdot\nabla\xi_f^k$。这一定义避免在每个算子内重复或不一致地插值 metric。

任何从 cell 到 face 的 metric 插值都只能作为诊断或低阶原型；生产通量使用直接由 face 节点构造的 `face_area_vector_fc`，避免破坏共享面闭合关系。

### AMReX 字段契约

| 字段 | IndexType / 组件 | 最小 ghost | 所有权与用途 |
| --- | --- | ---: | --- |
| `node_coordinates_nd` | all-node / 3 | 1 | `convert(m_ba, TheNodeVector())`、同一 `m_dm`；物理坐标 |
| `cell_center_coordinates_cc` | cell / 3 | 1 | 诊断、映射求值和输出 |
| `mapping_jacobian_cc` | cell / 1 | 1 | $J_x$；不得用于替代 $V_c$ |
| `inverse_mapping_jacobian_cc` | cell / 1 | 1 | $J_\xi$；legacy `Aj` 对照 |
| `grad_xi_cc` | cell / 9 | 1 | component `3*m+l` 为 $\partial\xi^m/\partial x_l$ |
| `area_cofactor_cc` | cell / 9 | 1 | component `3*m+l` 为 $a_l^m$；`Csi/Eta/Zet` 对照 |
| `cell_volume_cc` | cell / 1 | 1 | $V_c$；所有 cell 积分与散度唯一体积源 |
| `face_area_vector_fc[m]` | m-face / 3 | 1 | $\mathbf S_f^m$；通量、BC、GCL |
| `face_gradient_metric_fc[m]` | m-face / 3 | 1 | $Q_f^{mk}=\mathbf S_f^m\cdot\nabla\xi_f^k$ |
| `projection_beta_fc[m]` | m-face / 1 | 0 | 投影系数 $\beta_f$；定密度基线填 `1`，未来可由密度生成 |
| `Ucat` 各时间层 | cell / 3 | `avwis.nghost`, 且 ≥2 | Cartesian 速度；保持当前字段契约 |
| `Ucont[m]` 各时间层 | m-face / 1 | `avwis.nghost`, 且 ≥2 | 积分面体积通量；保持当前 owner 规则 |
| `P`, `Phi` | cell / 1 | `avwis.nghost`, 且 ≥2 | 压力和增量压力；19 点 stencil 只需一层，统一分配两层便于 BC/后续算子 |

所有 cell metric 使用 solver 的 `m_ba/m_dm`；所有 face/node metric 仅通过对应 `convert(m_ba, IndexType)` 改变 `BoxArray`，继续使用同一 `DistributionMapping`。重叠 face/node valid 区以 AMReX owner 为权威，写后执行 `OverrideSync(periodicity)`，再 `FillBoundary(periodicity)`。不得建立独立 metric 分块或复制到 case runner。

所有数值字段使用 `amrex::Real`。曲线阶段 G0–G3 的正式验收 **必须** 以 double 构建；single precision 仅可作为单独性能实验，并需重新批准容差。GPU kernel 只能捕获标量和 `Array4` 值，不得捕获 host 容器或多态 mapping 对象。

### 生命周期、不可变性与一致性

静态映射的 metric 在 `MetricData::define()` 后构造一次，成功验证后转为逻辑只读。字段对象仍由 RAII 持有，但生产算子只接收 `const MetricData&`；除 `rebuild()` 外不暴露可写 `MultiFab`。`metric_epoch`、映射标识、坐标 checksum 和离散规则版本进入 metadata/checkpoint Header。

重启默认从坐标/映射输入重建 metric，再校验 checksum；若未来为启动性能保存 metric payload，读入后仍必须重新执行正体积、metric identity 和共享面一致性检查。动态/变形网格属于非目标；引入前必须增加 `geometry_epoch`、历史几何守恒律和重建屏障，不能复用“静态只读”假设。

## 连续与离散算子

### 通用 face 梯度

连续物理梯度为

$$
\nabla\phi=\nabla\xi^k\frac{\partial\phi}{\partial\xi^k}.
$$

在 $m$-face 上定义

$$
Q_f^{mk}=\mathbf S_f^m\cdot\nabla\xi_f^k,
\qquad
G_f^m(\phi)=\beta_f\sum_{k=1}^{3}Q_f^{mk}(\delta_k\phi)_f.
$$

法向计算导数使用两侧 cell：

$$
(\delta_m\phi)_f=\frac{\phi_R-\phi_L}{h_m}.
$$

切向导数在内部面采用相邻两 cell 的 centered derivative 平均：

$$
(\delta_k\phi)_f=
\frac{(\phi_{R,+k}-\phi_{R,-k})+(\phi_{L,+k}-\phi_{L,-k})}{4h_k},
\qquad k\ne m.
$$

物理边界用已填充的 ghost cell 套用同一公式，不在算子内嵌 case 分支。$h_m$ 是计算坐标步长；首版解析映射建议取 unit-index 坐标 $h_m=1$，并把物理尺度全部放入 $\mathbf x(\xi)$。若输入使用 $[0,1]^3$ 计算域，则必须从 mapping metadata 读取 $h_m=1/N_m$，不得再套当前 Cartesian `Geometry::CellSize()` 的物理含义。

cell-centered 标量物理梯度明确采用同一逆映射 metric 与 centered 计算导数：

$$
(\nabla_h\phi)_c
=\sum_{k=1}^{3}(\nabla\xi^k)_c
\frac{\phi_{c+e_k}-\phi_{c-e_k}}{2h_k}.
$$

边界仍通过物理 ghost 使用该式。需要严格有限体积伴随性的压力、黏性和通量诊断不得改用此 cell gradient 后再插值，而必须直接调用上面的 face `G_f^m`；这样 operator 与 correction 共享逐面离散。

正交网格满足 $Q_f^{mk}=0\;(m\ne k)$，只剩 face-normal 两点差。一般非正交网格的 $Q_f^{mk}$ 交叉项不可忽略；上述切向差分使一个 cell 与边、角邻居耦合，三维组装得到最多 19 点模板，与 legacy [`PoissonSolver.C::PoissonLHS`](../vwis2.0/PoissonSolver.C) 的结构一致，但系数逐点等价仍须 G3 对照验证。

### `Ucat` 与 `Ucont` 同步

cell 到 face 的规范路径是

$$
\mathbf u_f=I_f(\mathbf u_L,\mathbf u_R),
\qquad
U_f^m=\mathbf u_f\cdot\mathbf S_f^m.
$$

内部面首版 $I_f=(\mathbf u_L+\mathbf u_R)/2$；物理面直接使用边界给出的 face state；周期面使用周期邻 cell。非正交 skewness correction **可** 在 G2 后加入，但必须保持常量场精确并通过守恒回归。

face 到 cell 不得逐方向除面积，因为 $\mathbf S^m$ 不一定与 Cartesian 轴对齐。每个 cell 使用六个 bounding faces 的加权最小二乘：

$$
\mathbf H_c=\sum_{f\subset\partial c}w_f\mathbf S_f\mathbf S_f^T,
\qquad
\mathbf b_c=\sum_{f\subset\partial c}w_f\mathbf S_fU_f,
\qquad
\mathbf u_c=\mathbf H_c^{-1}\mathbf b_c,
$$

其中面向量在方程中统一取 $+\xi^m$ 存储朝向，默认 $w_f=1/\|\mathbf S_f\|^2$。面积低于网格尺度阈值的面必须在 metric validation 阶段拒绝，因此这里不以数值 floor 掩盖退化面。identity Cartesian 映射下该式严格退化为当前“两侧通量除面积后平均”。必须检测 $\mathbf H_c$ 的条件数；超过配置阈值或不可逆时拒绝网格。

> 📌 **推断：** 六面最小二乘是 AVWiS 的拟议稳健重构，不声称是 legacy `Contra2Cart` 的逐点算法。legacy 使用三组 cofactor 解 $3\times3$ 系统；**决策门 M2** 必须比较二者在 identity、正交和 legacy 网格上的常量精确性、二阶误差、条件数与下游结果，再冻结生产默认。

默认双状态分别推进单元速度与面通量。只有在 face_authoritative 模式下，投影后的面通量才是重构单元速度的依据。共同的 halo 更新时间无法证明两者互逆。后续若引入逐字段版本号，应在消费者入口检查速度、通量与几何是否匹配。

### 体积散度与守恒

连续恒等式为

$$
\nabla\cdot\mathbf u
=\frac1{J_x}\frac{\partial}{\partial\xi^m}
\left(J_x\mathbf u\cdot\nabla\xi^m\right).
$$

离散有限体积散度严格定义为

$$
D_c(U)=\frac1{V_c}\sum_{m=1}^{3}
\left(U^m_{f+}-U^m_{f-}\right).
$$

该式不含额外 $J_x$、$J_\xi$、$h_m$、`dx` 或面积除法。MPI/多 Box 归约必须用唯一 face owner；全域积分满足

$$
\sum_cV_cD_c(U)=\sum_{f\subset\partial\Omega}U_f^{out}
$$

到 roundoff。constant $\mathbf u$ 的自由流保持依赖离散 metric identity，而不是压力投影“修好”错误 metric。

### 对流项

连续 Cartesian 动量分量 $u_l$ 的保守对流为

$$
\mathcal A_l=-\nabla\cdot(\mathbf u u_l)
=-\frac1{J_x}\frac{\partial}{\partial\xi^m}
\left(\widehat U^m u_l\right).
$$

首版离散保持当前 P5 中心通量语义：

$$
F^m_{f,l}=U_f^m\,I_f(u_l),
\qquad
(RHS_{adv})_{c,l}=-\frac1{V_c}\sum_m
\left(F^m_{f+,l}-F^m_{f-,l}\right).
$$

正交与非正交网格都使用同一式；差别只在 $U_f^m=\mathbf u_f\cdot\mathbf S_f^m$ 和插值 skewness。迎风和限制器可以替换面插值 `I_f`，保持 `Ucont` 的积分通量语义。LES 通过独立的扩散面力进入动量方程。保留面动量通量作为临时量，便于守恒诊断和后续粗细网格通量校正。

### 黏性项

对常运动黏度 $\nu$，每个 Cartesian 分量的连续算子为

$$
\mathcal V_l=\nabla\cdot(\nu\nabla u_l)
=\frac1{J_x}\frac{\partial}{\partial\xi^m}
\left(J_x\nu g^{mk}\frac{\partial u_l}{\partial\xi^k}\right),
\qquad
g^{mk}=\nabla\xi^m\cdot\nabla\xi^k.
$$

离散 diffusive flux 和 RHS 为

$$
F^{m,\nu}_{f,l}=\nu_f\sum_kQ_f^{mk}(\delta_ku_l)_f,
\qquad
(RHS_\nu)_{c,l}=\frac1{V_c}\sum_m
\left(F^{m,\nu}_{f+,l}-F^{m,\nu}_{f-,l}\right).
$$

正交时非对角 $Q^{mk}$ 为零，得到每方向两点面梯度和单元中心七点 Laplacian。非正交时还包含切向梯度交叉项。以上逐分量扩散保留为常系数基线。

### 一般曲线动量与 LES

[动量算子](../amrex_port/src/flow/AVWiSGeneralMomentum.cpp)将分子黏性和亚格子贡献都写成完整对称梯度的面牵引。单元中心 $2\nu_t S$ 用于核对模型，应力散度则由面梯度与面系数组装。普通内部面两侧的单元必须使用同一份定向通量。出入口及壁面默认使用内侧涡黏性和各自的速度边界规则。启用[壁距限制](03_关键算法.md#隐式更新与壁距限制)后，无滑移壁的亚格子面力为零。输入的分子运动黏度仍是一个常量。

- 只有接受的旧端点能建立一次 `LESWorkspace`。冻结模式只重算试探速度的面梯度，隐式模式在独立的试探工作区重算闭合。动量失败、压力失败和状态校验失败不得提交旧端点的 LES 诊断。
- 对贴体壁和开口边界，分别核对中心应变、物理虚单元、两层滤波与面力。跨盒和周期面先按同一所有权同步，再核对各单元受力和[离散功恒等式](03_关键算法.md#亚格子应力与离散功)。
- [直接算子测试](../amrex_port/tests/curvilinear/LESContract.cpp)覆盖线性剪切、旋转、变度量、滤波、限幅与试探。再用[完整推进](../amrex_port/tests/les_flow_audit.py)和[原生逐场比较](../amrex_port/tests/legacy_replay/README.md#native-les-and-sgs-traction-replay)检查时间层、重启和有向牵引。更换闭合模型须重新核对上述条件。

## 压力投影设计

### 连续与离散方程

给定预测通量 $U^*$ 和面系数 $\beta_f$，定义

$$
\mathcal L\Phi=\nabla\cdot(\beta\nabla\Phi)
=\frac1{J_x}\frac{\partial}{\partial\xi^m}
\left(J_x\beta g^{mk}\frac{\partial\Phi}{\partial\xi^k}\right).
$$

离散 operator 与修正 **必须** 复用同一个 `G_f^m`：

$$
(L_h\Phi)_c=\frac1{V_c}\sum_m
\left[G^m_{f+}(\Phi)-G^m_{f-}(\Phi)\right],
$$

$$
(L_h\Phi)_c=\frac{\alpha}{\Delta t}D_c(U^*),
\qquad
U_f^{m,n+1}=U_f^{m,*}-\frac{\Delta t}{\alpha}G_f^m(\Phi).
$$

代回可得 $D(U^{n+1})=0$ 到线性求解与边界误差。默认定密度 `beta=1`；变密度扩展取 `beta=1/rho` 前，必须冻结 face 平均方法并增加跳变系数测试。RHS 只做一次净通量/体积和一次 $\alpha/\Delta t$ 缩放。

### AMReX 路径边界

| 网格/算子 | 可用路径 | 限制与审查要求 |
| --- | --- | --- |
| identity Cartesian | 当前 `MLPoisson`/MLMG + face area adapter | G0 必须复现现有 P4 |
| 解析正交曲线 | `MLABecLaplacian`/可表示的 variable-coefficient MLMG 候选 | 只有在离散 face coefficient 与上式逐面等价时可用；不能只按 axis-aligned `dx` 填系数 |
| 弱非正交 | 对角主算子 MLMG + cross term deferred correction | 仅是 G2 比较路径；外迭代残差和全算子散度必须收敛 |
| 一般非正交 | 自定义 `MLLinOp` 或临时 PETSc/HYPRE 对照层 | 必须表达交叉项、19 点 stencil、BC、null space、MPI/GPU 语义 |

AMReX 标准 Cartesian `MLPoisson` 不能表达一般 $m\ne k$ 项，不能作为 legacy 19 点算子的 drop-in replacement。deferred correction 把

$$
L_h=L_{diag}+L_{cross}
$$

拆为 $L_{diag}\Phi^{r+1}=RHS-L_{cross}\Phi^r$；只有当全残差 $\|L_h\Phi-RHS\|$、投影后散度和网格非正交性扫描均过门时，才可成为“弱非正交”路径。高非正交生产路径需要 custom operator 或经验证的等价实现。

### 压力边界、可解性与 gauge

| 速度边界 | `Phi` 条件 | `Ucont` 修正 |
| --- | --- | --- |
| periodic | periodic；坐标允许平移周期但 metric 必须严格周期 | 周期配对面的同一离散梯度 |
| 固壁/移动壁/slip/symmetry | 齐次 Neumann，除非法向预测误差另有已验证策略 | 规定的法向体积通量保持不变 |
| 规定速度 inflow | 齐次 Neumann | 入口积分通量保持不变 |
| fixed-pressure outflow | 对增量压力 `Phi=0` | 允许修正出口通量 |

曲线边界的速度条件以物理单位法向 $\mathbf n=\pm\mathbf S/\|\mathbf S\|$ 和切向基定义，不按 `dir` 的 Cartesian 分量定义。固定静止壁直接令法向 `Ucont=0`；移动壁令 `Ucont=\mathbf u_w\cdot\mathbf S`。slip/symmetry 只约束法向，切向 ghost 用物理反射构造。

全周期或全 Neumann 系统有常数 null space。实现必须：

1. 以 $V_c$ 加权检查 compatibility：$\sum_cV_cRHS_c=0$；不能使用未加权 cell mean 处理非均匀体积
2. 不静默修改 RHS；不兼容时明确失败并报告边界净通量
3. 求解后用 $\sum_cV_c\Phi_c/\sum_cV_c=0$ 固定 gauge
4. 有 Dirichlet pressure outlet 时由该边界提供 datum，不再减均值

当前 Cartesian P4 使用等体积网格，未加权均值与体积加权均值等价；曲线实现必须升级为后者。若 legacy case 使用不同 pressure datum 或边界代码，属于 **决策门 M3**，需要逐 case 证据，不能从一般边界名称推断。

## 边界条件与 ghost 流水线

### metric-aware 固定顺序

初始化顺序必须为：

1. 构造/读入全局逻辑节点坐标，处理周期平移关系
2. 同步 node owner 并填同层/MPI/periodic 坐标 ghost
3. 从坐标构造 face 面积向量、体积和 cell/face metric
4. 同步 metric owner，填 metric halo，执行正体积、GCL、互反关系和周期一致性检查
5. 冻结 `MetricData` 并记录 `metric_epoch`
6. 初始化 `Ucat/P` valid 区；同步 cell halo
7. 以物理法向/切向填 `Ucat/P/Phi` 物理 ghost
8. 从 boundary face state 与 `face_area_vector_fc` 形成边界 `Ucont`
9. `OverrideSync` face owner，填 `Ucont` halo；运行边界通量和散度诊断

每个时间步的消费者顺序为 `cell/face same-level halo → physical state ghost → boundary Ucont → operator → projection BC → projection → Ucont owner/halo → Ucat reconstruction → physical tangential ghost → diagnostics`。物理 ghost 不得先于周期/MPI halo；metric 不得在状态算子中临时更新。

### 物理边界的 metric 一致性

边界面 metric 必须由边界面真实节点计算，不能从 interior face 零阶外推。边界 ghost metric 若 stencil 需要，应由解析 mapping 延拓或与边界几何相容的单侧构造生成；不得逐分量镜像 `Csi/Eta/Zet`。周期 mapping 可满足 $\mathbf x(\xi^m+L_m)=\mathbf x(\xi^m)+\mathbf T_m$，但 $\mathbf S$、$Q$、$J_x$、$V$ 必须周期匹配。

入口目标流量归一化必须使用 $\sum_f\mathbf u_f\cdot\mathbf S_f$；出口、壁面和全域守恒诊断使用 outward sign。若边界面面积向量与相邻 cell 闭合误差超过 GCL 容差，必须在进入求解器前失败，不能用通量归一化掩盖几何错误。

## 生产代码入口

从[模块对照表](01_模块详解.md)定位几何、面算子和压力求解器。变更度量时应同时检查散度、梯度和压力右端的体积因子。变更状态更新时，按[单步流程](02_数据流与求解流程.md)核对候选值、提交和失败回退。不同压力模式的符号和时间层见[关键算法](03_关键算法.md)。

### 三维非正交压力矩阵作用

[接口](../amrex_port/src/flow/AVWiSGeneralPressureOperator.H)和[实现](../amrex_port/src/flow/AVWiSGeneralPressureOperator.cpp)接受三组面系数 $Q_d^t=\beta\,\mathbf S_d\cdot\nabla\xi_t$。系数已含积分面积，逻辑步长由算子处理。输入压力需要一层含棱边的有效周期 halo，调用者负责同步重复面系数。压力和结果不得共用底层存储。

输出为 $-NGP$，与积分右端比较。要比较物理空间的负 Laplacian，须再除以单元体积。每个面使用法向两点差及两侧单元切向中心差的平均。六个面的贡献涉及中心、六个面邻居和十二个棱邻居。实现直接应用模板，无需存储稀疏矩阵。

[独立合约测试](../amrex_port/tests/curvilinear/GeneralPressureOperatorContract.cpp)使用周期扭曲映射

$$
(x,y,z)=(\xi+a\sin(2\pi\eta),\eta+a\sin(2\pi\zeta),\zeta+a\sin(2\pi\xi)),\qquad a=0.045 .
$$

Jacobian 在空间变化且下界为 $1-(2\pi a)^3>0$。测试独立组装每行系数，与直接作用结果比较，同时检查常数零空间、全域守恒及移除交叉项后的变化。解析压力为 $\sin(2\pi x)+0.7\cos(2\pi y)+0.3\sin(2\pi z)$，负 Laplacian 为 $(2\pi)^2p$。

该接口只做单层全周期矩阵作用。含物理边界的矩阵和迭代求解由下述接口处理。性能测试时应评估每次布局检查和跨进程别名检查的成本。

### 一般曲线压力方程及边界

[求解接口](../amrex_port/src/flow/AVWiSGeneralPressureSolve.H)接受积分右端 $b$、正单元体积和面系数。对含边界数据的仿射作用 $A_g(p)$，迭代求解 $A_0p=b-A_g(0)$。非齐次项只移入右端一次。右预条件 BiCGStab 对每个搜索方向应用几何对角逆，保留完整交叉项计算矩阵作用。几何对角只近似边角处的精确矩阵对角。

- 周期轴由 Geometry 指定。非周期边界按 x、y、z 的低侧和高侧排列。标量和给定压力的切向数据在分块及周期接缝处须有两层新鲜虚单元。
- Dirichlet 给定面压力 $p_b$。由最近两个内部中心 $p_1,p_2$ 构造逻辑外法向导数 $(8p_b-9p_1+p_2)/(3h)$，并计入给定面压力的切向导数和交叉度量。邻近物理边缘的切向差分改用单边模板。
- Neumann 直接提供向外的积分压力梯度通量。低侧转换为正逻辑方向时取负，高侧保持符号。若 $F^*$ 和目标 $F_b$ 都按正逻辑方向存储，外向数据为 $s(F^*-F_b)/\Delta t$，其中低侧 $s=-1$、高侧 $s=1$。静止不透壁取 $F_b=0$。指定法向通量本身不能决定切向速度。
- 没有 Dirichlet 面时，检查 $\sum b+\sum g_{out}=0$ 的离散相容性。求解后减去体积加权压力均值，再用原始非齐次算子复核真实残差。相容性失败、迭代耗尽或数值异常均不发布候选压力。

这里的收敛范数是积分方程的全域二范数。默认增量投影另有物理散度和无穷范数残差检查，不能直接拿两者的阈值比较。

### 曲面速度与压力条件的配合

[速度边界](../amrex_port/src/flow/AVWiSGeneralVelocityBoundary.H)使用物理面积向量 $S$，方向沿正逻辑轴。无滑移壁和指定入口取 $u_g=2u_b-u_i$。滑移壁令 $n=S/|S|$，只反射相对壁速的法向分量，$u_g=u_i-2n[(u_i-u_b)\cdot n]$。零梯度出流沿逻辑方向复制最近内层值，出口面通量由预测和压力闭合确定。

先交换同层与周期数据。多面角点按 x、y、z 依次变换，其他物理轴的切向下标限制到最近有效点。受约束边界面写入 $F_b=S\cdot u_b$，可交给 `set_general_pressure_neumann_flux`。出口不使用这组目标值。多壁角点顺序是离散约定，尚未检验强扭曲角点的收敛阶。

[边界回归](../amrex_port/tests/curvilinear/GeneralVelocityBoundaryContract.cpp)覆盖两层虚单元、跨周期接缝、分块、退化面积和缺失入口数据。压力混合边界制造解在 8³、16³、32³ 上的 RMS 误差约为 0.13370、0.03022、0.00720。

### 增量压力离散契约

`pressure_contract=incremental_pressure`，本节描述 face_authoritative 与非零全周期 affine shear 组合。Cartesian 隐式路径见[联合推进](02_数据流与求解流程.md)。令 N 为带符号积分面净通量，D=V^-1 N，G_f 为共享
metric 压力通量，I 为现有面插值，R 为现有六面重构；beta=1、Euler alpha=1。
B=F^n+dt I(A^n)，F*=B-dt G_f(P^n)，(-N G_f)Phi=-N(F*)/dt。
生产使用移位 Q=P^n+Phi，求 (-N G_f)Q=-N(B)/dt；再构造 Phi=Q-P^n、
P_candidate=P^n+Phi，F_candidate=B-dt G_f(P_candidate)。无额外 dt 转换。
压力尺度为运动学压力 L²/T²（实际代码为无量纲），绝非已确认的 Pa 或 n+1
物理压力。Q 使用既有体积加权零 datum，P 保持到舍入精度。

状态机为 Ready→Predictor→CorrectionReady→Ready；数值失败在发布前回 Ready，
已接受 P/Phi/Ucont/Ucat/history/time 不变。候选 combined-P 必须再次通过原
full relative residual≤1e-11 和 divergence≤1e-10；MLMG inner≤1e-12、
compatibility、外迭代预算不改。standalone projection 明确拒绝增量提交；
没有可被重复调用的 P+=Phi 发布接口。两个额外标量仅供 opt-in scratch，15个注册
字段顺序不改。checkpoint、物理 BC、完整应力/时间格式均保持既有限制。

## 增量实施与决策门

### 阶段和接受条件

| 阶段 | 实施内容 | 必须通过的接受测试 | 退出声明 |
| --- | --- | --- | --- |
| G0 identity mapping | 新 data model、metric 构造、通用算子接入；$\mathbf x=\boldsymbol\xi$ 或当前 Cartesian 尺度映射 | metric/GCL；`Ucat↔Ucont`；所有现有 Cartesian CTest；P4 投影结果与基线，CPU double | “mapped infrastructure preserves Cartesian baseline” |
| G1 analytic orthogonal | separable $x=f(\xi),y=g(\eta),z=h(\zeta)$；对角 $Q$；正交 MLMG 路径 | 常量/线性场、MMS 二阶、free-stream、投影、拉伸扫描、多 Box/MPI、restart | “analytic orthogonal mapping verified”；不得称一般曲线完成 |
| G2 weak non-orthogonal | 小幅平滑 skew mapping；全 cross flux；deferred correction 与 assembled reference 比较 | cross-term 单项测试、非正交 MMS、外迭代全残差、守恒、非正交强度扫描 | 只允许标为“weak non-orthogonal verified” |
| G3 full VWiS operator | custom 19 点或经证实等价路径；legacy 网格/BC/datum 对照 | matrix action、逐项 stencil、legacy case regression、MPI 分块、收敛、性能/内存审查 | 评审通过后才可称“general fixed curvilinear VWiS operator” |
| G4 optional advanced | GPU、AMR、IBM/FSI、moving mesh、变密度/黏度 | 每项独立规格、GCL/守恒/重启/后端测试 | 不影响 G0–G3 的证据边界 |

G0 必须首先证明 identity 映射不会改变当前 Cartesian 数值语义。若不能达到预期的紧容差，应先解释离散差异，不得用放宽所有测试掩盖。G1 的 analytic orthogonal mapping 应至少包含强拉伸但正 Jacobian 的网格；G2 建议采用带可调 $\epsilon$ 的光滑剪切映射，并覆盖 $\epsilon=0$ 回到 G1 的连续极限。

### 显式决策门

| 门 | 决策 | 所需证据 | 默认状态 |
| --- | --- | --- | --- |
| M1 | face 三角化/metric 是否逐点仿 legacy `FormMetrics` | GCL、MMS、legacy geometry 对照、翘曲面敏感性 | OPEN；先用共享面三角化规则 |
| M2 | `Ucont→Ucat` 用六面最小二乘还是 legacy 三 cofactor 解 | 条件数、常量精确、二阶误差、legacy 回归 | OPEN；受限模式已用六面重构，原网格对照待做 |
| M3 | legacy case 的 pressure BC/datum 映射 | case 输入、legacy 分支和 pressure history 证据 | OPEN；只支持已冻结通用 BC |
| M4 | G2 deferred correction 是否可进入生产 | 全残差、收敛半径、非正交扫描、成本 | OPEN；已有受限弱剪切实现，适用范围仍需扫描 |
| M5 | G3 使用 custom `MLLinOp` 还是 PETSc/HYPRE 过渡 | AMReX API 原型、19 点 action、BC/null space、GPU/AMR 前景 | 现用自定义矩阵自由 BiCGStab。已验证 AMReX 分布式几何多重网格、CPU MPI BoomerAMG、法向 LDLᵀ 和工作区失效重建。几何多重网格已在 1、2、4、8 卡上做[逐场对照](verification/压力与局部守恒.md#曲线压力的跨节点对照)。规模扩展性需另测 |
| M6 | 离散黏性采用 component Laplacian 还是完整应力散度 | legacy `RHSSolver` 逐项证据和 MMS | OPEN；本规格基线为 component Laplacian |

## 验证矩阵与容差

### 旧 avwis 入口的投影系数契约

生产 `read_run_configuration()` 在 solver/metric 分配前检查
`projection_time_coefficient`。仅 `contract_p4`、`contract_p5_orthogonal`、
`contract_p5_mapped_boundary`、`contract_p5_mapped_boundary_c52` 向独立 projector
传递该值，保留其原有有限正值校验与 `alpha/dt`、`dt/alpha` 数学定义。
其他运行模式只接受缺省或严格等于 1 的值；非 1、NaN/Inf 均明确拒绝，
不静默忽略，也不据 3/2 系数宣称 BDF2。`vwis.*` alias 同样受此约束。
该入口不改变 public projector 的可调 alpha，不引入压力/速度重构或逐字段 epoch。
默认/显式 1 的短轨迹逐字段及投影诊断一致性通过；物理压力时间门与细 dt Phi
后端检查仍为 BLOCKED。该历史投影测试只覆盖旧入口，M2/M4/M5 的状态保持原记录。原编号 P5-005 的证据及命令见
[实施报告](../_History/AMReX_P5-005_投影时间系数拒绝契约_20261011.md)。

### 测试矩阵

以下容差针对 double、平滑且条件良好的映射，是初始门槛；若映射条件数放大 roundoff，调整必须按归一化误差模型和 convergence 证据逐测试批准，不能全局放宽。

| 测试 | 量与初始容差 | 覆盖阶段 | 证明什么 |
| --- | --- | --- | --- |
| 正体积/Jacobian | `min(V)>0`, `min(Jx)>0`; reciprocal relative error ≤ $5\times10^{-13}$ | G0+ | 朝向、无折叠、`Jx/Jxi` 语义 |
| 面积向量闭合 / GCL | $\max_c\lVert\sum_m(S_{f+}^m-S_{f-}^m)\rVert/\sum_f\lVert S_f\rVert\le10^{-12}$ | G0+ | 共享面闭合，保持常量流场 |
| 度量互反关系 | $\lVert a^m\cdot x_{,k}-J_x\delta^m_k\rVert/(\lvert J_x\rvert+\epsilon)\le10^{-11}$ | G0+ | 余子式、梯度与 Jacobian 一致 |
| constant velocity | `Ucont=u·S` ≤ $10^{-13}$ relative；`D(U)` ≤ $10^{-12}U/L$ | G0+ | 变换和 GCL |
| linear scalar gradient | identity absolute ≤ $10^{-12}$；mapped $L_2$ rate ≥ 1.8 | G0–G2 | gradient 与 cross metric |
| `Ucat→Ucont→Ucat` | constant ≤ $10^{-12}$；smooth field $L_2$ rate ≥ 1.8 | G0+ | 同步、非正交重构、条件数 |
| 散度定理 | $\lvert\sum V D-\sum U_{\rm boundary}\rvert/Q_{\rm scale}\le10^{-12}$ | G0+ | 有限体积守恒，共享面只计一次 |
| advection constant/linear | constant RHS ≤ $10^{-12}$；smooth MMS $L_2$ rate ≥ 1.8 | G0+ | 保守对流与体积缩放 |
| viscous constant/linear | RHS ≤ $10^{-12}$；quadratic/MMS $L_2$ rate ≥ 1.8 | G0+ | diagonal/cross diffusive flux |
| 均匀流保持 | 100 步后 $\lVert u-u_0\rVert_\infty/U\le10^{-11}$，压力漂移不超过 $10^{-11}$ | G1+ | 度量、边界与时间推进一致 |
| projection residual | relative linear residual ≤ $10^{-10}$ | G0+ | 线性系统求解质量 |
| 投影后散度 | $\lVert D^{n+1}\rVert_\infty\le10^{-10}U/L$ 且相对下降至少 $10^8$ 倍（可达时） | G0+ | 压力算子与校正离散一致 |
| 奇异系统的相容性 | $\lvert\sum V\,{\rm RHS}\rvert/(\sum V\max\lvert{\rm RHS}\rvert)\le10^{-12}$。注入不相容的右端必须失败 | G0+ | 检查体积加权零空间处理 |
| full operator action | matrix-free 与显式 19 点 action relative $L_2\le10^{-12}$ | G2–G3 | cross-term 组装准确 |
| MMS refinement | 至少 $N,2N,4N$；$L_2$ order ≥ 1.8、$L_\infty$ ≥ 1.6 | G1+ | 二阶空间收敛而非单网格吻合 |
| multibox/MPI | 1/2/4 ranks 和不同 `max_grid_size`：global norms relative ≤ $10^{-12}$ | G0+ | halo、shared-face owner、reduction |
| restart | 同 mapping/config CPU 同分解 bitwise；跨分解 relative ≤ $10^{-12}$ | G1+ | metric provenance、时间层和重建一致 |
| legacy VWiS | metric/stencil action relative ≤ $10^{-11}$；物理输出容差由 case gate 预先冻结 | G3 | legacy 算法可追踪性与科学回归 |

物理 case 比较至少报告 $L_2/L_\infty$ 速度、压力去 datum 后误差、质量误差、壁面剪切/流量和迭代历史，不能只看一张图。

### 测试资产与失败诊断

每个 mapping fixture 应记录公式/数据来源、$h_m$、周期平移、min/max $J_x$、最大非正交指标

$$
\chi=\max_f\max_{k\ne m}
\frac{|Q_f^{mk}|}{\sqrt{|Q_f^{mm}Q_f^{kk}|}+\epsilon}.
$$

失败输出必须包含 mapping ID/checksum、metric epoch、Box/rank、最坏 cell/face 全局索引、$V_c$、$J_x$、$\mathbf S_f$、$Q^{mk}$ 和归一化残差。CPU、MPI、GPU 的数值结果应以 norm-based 容差比较；仅在明确要求的同后端同分解 restart 测试中要求 bitwise。

## 风险、未决问题与实施检查单

### 主要风险与控制

| 风险 | 后果 | 控制/门 |
| --- | --- | --- |
| `Aj`、$J_x$、$V_c$ 混用 | 散度/Poisson 尺度错误 | 禁裸 `jac`；字段维度检查；G0 identity |
| 面由两 cell 独立构造 | MPI/多 Box 非守恒、free-stream 漂移 | shared face owner；GCL 与分块不变性 |
| 把 `Ucont` 当 face velocity | 面积重复乘除、错误 MLMG adapter | 类型/API 命名、单位元数据、P2/P4 回归 |
| 正交路径被误称一般曲线 | legacy 非正交结果错误 | G1/G2/G3 退出声明；runtime 明确 operator |
| 忽略 19 点 cross term | 高 skew 网格压力/黏性误差 | $\chi$ 扫描、full action、M4/M5 |
| operator 与 correction 不共用 face flux | 投影 residual 小但散度不消失 | 单一 `G_f^m` API；projection-divergence test |
| 边界 metric 外推不一致 | 壁面泄漏、入口流量错误 | 从真实边界节点构造；边界 GCL/通量测试 |
| `Ucont→Ucat` 病态 | Cartesian 速度噪声 | 条件数门、M2、网格拒绝 |
| checkpoint 隐含旧 metric | restart 后轨迹变化 | mapping checksum、epoch、rebuild+validate |
| legacy 细节证据不足 | 静默发明不兼容行为 | 标记 INFERENCE/OPEN；逐项源码和 case gate |

现有资料没有冻结以下内容：legacy 所有 case-specific boundary code 的 pressure datum、翘曲面的唯一离散几何解释、完整黏性应力离散、非正交 deferred correction 的稳定范围，以及 custom AMReX multilevel operator 的接口/性能。它们分别由 M1、M3、M4、M5、M6 控制。历史 VFS 手册中的 level set/两相/波浪段落不是当前 `vwis2.0/` 源码能力，不能据此扩展本规格范围，见 [`VFS_算法详解.md` 范围校正](../_History/VFS_算法详解.md#vfs-算法详解)。

### 实施检查单

这些复核项沿用设计时的勾选记录。审查具体提交时，须按其涉及的网格、边界和后端重查。实施现状和已覆盖范围分别见[曲线子项](AMReX移植任务清单.md#p5-003-曲线坐标子项)与[专项验证](verification/README.md)。

- [ ] 只使用冻结字段名，确认 $J_x$、$J_\xi$、$V_c$ 的值和量纲
- [ ] 以同一节点几何构造共享 `S_f` 和 `V_c`，通过正体积/GCL
- [ ] 为所有 metric 声明 IndexType、组件、ghost、owner、epoch 和 checksum
- [ ] `Ucont` 始终为 `u·S`，AMReX velocity adapter 只存在于明确边界层
- [ ] 散度、对流、黏性和投影均只除一次 `V_c`
- [ ] 压力 operator 与通量 correction 复用同一个 `G_f^m`
- [x] 全 Neumann/周期问题检查积分右端等权和，以体积加权平均固定压力基准
- [ ] 按固定 ghost/physical BC/face owner 顺序执行，并检测 stale epoch
- [ ] production `src/` 不含 case/MMS 逻辑，所有数值断言位于 `tests/`
- [ ] G0 到 G3 逐门验收，报告只使用对应阶段允许的能力声明
- [ ] 决策门 M1–M6 均有证据记录，不把 INFERENCE 写成 legacy 事实
- [ ] 运行 Markdown/Mermaid、链接、量纲/符号和 `git diff --check` 审查

## 固定网格的联合动量算子

[动量接口](../amrex_port/src/flow/AVWiSGeneralMomentum.H)读取三个方向的面积向量、面通量、单元体积和压力面系数。$S^d$ 沿正逻辑方向，$Q^{dm}=S^d\cdot\nabla\xi^m$，本路径取投影系数为 1。输入面在共享区和周期接缝须一致。体积和面积必须具有内部及周期虚单元，物理边界另由速度边界接口闭合。

- 在每个单元中，把同方向的高低面分别平均，求解三行线性系统 $\bar S^d\cdot u=\bar F^d$。检查局部行列式，避免把退化几何转换为大速度。
- 面动量通量为 $-F^d(u_L+u_R)/2+\nu(\nabla u+\nabla u^T)S^d$。法向使用相邻单元，切向导数在面两侧求平均。物理梯度的法向投影由 $Q^{dm}$ 约束，切向由面积余因子与对偶体积构造。无滑移壁和入口使用边界值与两层内部值构造单边法向导数。滑移壁去掉切向黏性牵引。
- 同步共享动量通量后，在单元上取净通量并除以物理体积。相邻加速度平均后与面面积向量点乘，得到 $R(F)$。指定速度面保持给定流量，出口采用相邻内部加速度。该闭合针对固定边界数据。
- [联合推进](02_数据流与求解流程.md)每轮按最新候选面通量更新物理边界。若候选 $F_c$ 由上次试探场 $F_k$ 投影得到，则代回梯形动量方程的通量缺陷为 $\Delta t\,\|R(F_c)-R(F_k)\|_\infty/2$。还需单独检查压力残差和修正后散度。

[动量合约](../amrex_port/tests/curvilinear/GeneralMomentumContract.cpp)覆盖常量保持与仿射剪切上的独立离散傅里叶符号。后者用于区分完整对称应力和分量 Laplacian。

## 从 VWiS 文件恢复几何

[导入器](../amrex_port/src/flow/AVWiSLegacyGrid.H)对应 [CurvGrid::ReadGrid](../vwis2.0/CurvGrid.C)。此旧格式入口支持单块三维网格。文件中的三维计数为节点数，各减一才得到 AMReX 单元数。物理坐标按原程序的 `chact_leng` 除以正特征长度。周期性、速度和压力边界由算例另行声明。

| 文件 | 读取顺序 |
| --- | --- |
| 文本 grid.dat | 块数 1、三个节点数、依次存放完整 X、Y、Z 数组。i 最快，k 最慢 |
| 二进制 grid.dat | 与文本相同的分量顺序，原生字节序 int32 和 double |
| xyz.dat | 三个节点数，随后是三组坐标三元组。X 组只取第一列，Y 组取第二列，Z 组取第三列 |

周期方向的两个端面须相差常量平移。周期节点外延带上平移向量，避免把接缝端面折回原点。非周期方向使用最近两层节点线性外推。AMReX 由节点重新生成单元体积和面度量。原程序 `Aj` 是以索引为坐标的局部行列式倒数，不能直接等同于以单位立方体为逻辑域的映射 Jacobian。可分网格上可比较 $1/Aj$ 与物理体积。一般扭曲六面体的局部行列式和分片三角面积分体积可能不同，应分开报告。

### 实测通道与面度量定义

VFS-wind 通道 `xyz.dat` 含 100×152×100 个节点和 1,479,951 个单元。取特征长度 1，物理跨度为 0.99、1 和 1.98，体积和为 1.9602。Y 方向由 151 个非均匀间距组成，最大间距约为最小间距的 21.03 倍。文件读取及[单层局部加密](08_局部加密与AMR.md#原版如何读取非均匀网格)见第 08 章。

原 PETSc [CurvGrid 对照程序](../amrex_port/tests/legacy_grid/CompareCurvGrid.cpp)逐点比较。以下相对量均为最大绝对差除以原场最大绝对值。

| 几何量 | 归一化最大差 |
| --- | ---: |
| 节点 | 0 |
| 单元中心 | 2.26e-16 以内 |
| 换算到旧索引的 Aj | 1.84e-14 以内 |
| 相对两面面积向量的平均 | 9.80e-16 以内 |
| 由 AMReX 节点按原面中心差分复算的面积向量 | 1.22e-14 以内 |
| 几何体积与原 1/Aj | 2.76e-14 以内 |

直接比较几何面与原面中心差分量时，最大归一化差为 2.497%，出现在最上层 y 网格的 x 法向面。最后两层厚度约 0.03948661 和 0.04150895。原单边面中心差采用这两层厚度的平均值 0.04049778，几何面积采用本层厚度 0.04150895。二者乘以 z 间距 0.02 后相差约 2.02234e-5。联合推进保留几何面定义。若要求与原离散逐项一致，应继续评估这一差异对壁面应力和压力通量的影响。

### 压力迭代的真残差

递推残差达到阈值后，重新应用含物理边界的算子并复核原方程。若直接复核未通过，用真残差重新开始 BiCGStab，最多四次，仍受同一总迭代上限约束。压力求解器处理纯 Neumann 系统时只对新搜索残差去除常量分量，调用时收到的右端、相容性检查与最终真残差容差保持不变。VWiS 增量推进在调用前先检查总不平衡并去掉舍入常数。四次重启仍停滞且达到舍入尺度时，可在原迭代预算内做[增量精炼与短段试探](03_关键算法.md#强各向异性下的压力真残差)。若单场仍未通过，VWiS 增量推进可在相同预算内再作一次[双分量检验](03_关键算法.md#双分量压力增量)。压力真残差和面通量修正使用同一份同步后的梯度。持久状态的压力仍为每单元一个双精度数。驱动参数 `avwis.pressure_max_iterations` 默认为 500。大网格可增加迭代预算。

## 共形多块结构网格

[Plot3D 导入](../amrex_port/src/flow/AVWiSPlot3DGrid.cpp)支持可拼成单一长方体逻辑域的三维块。块的物理坐标可以扭曲。相邻块必须共享节点，且面上节点一一对应。几何接口属于域内部，不能在两个块上分别施加外边界条件。多块文件使用独立格式选择器，旧版 `grid.dat` 读法保持单块限制。

- `plot3d_text` 依次读取块数、所有块的三个节点数、各块的 X、Y、Z 数组。每个数组以局部 i 为最快下标。
- `plot3d_fortran` 支持带四字节记录标记的大小端二进制文件，维度为 32 位整数。各块的 XYZ 坐标连续存于一个记录，支持单精度和双精度。含 IBlank、非匹配接口或重叠网格需要单独处理。
- `avwis.grid_topology` 指向文本文件，首行为块数，其后每个块按文件次序占一行。前三个整数为该块包围盒在全局逻辑节点上的零基下角。后三个整数依次表示局部 i、j、k 轴映射到的全局轴，绝对值是从 1 开始的轴号，负号表示反向。坐标分量保持物理 X、Y、Z 的原顺序。

下面把 5×45×21 节点的网格沿全局第一轴分成三块。第二块的局部 j 轴沿全局第三轴反向，第三块的局部 i 轴反向。文件节点顺序也必须按这些轴映射存放。

```text
3
0 0 0 1 2 3
1 0 0 2 -3 1
2 0 0 -1 2 3
```

导入时先检查每块范围、轴置换、单元无重叠和逻辑域完整覆盖，再逐点检查重复节点。通过后统一逻辑方向，由公共节点生成度量。生产驱动把每个原始块转换为独立的 AMReX 单元盒，再按 `max_grid_size` 细分。块接缝由同层交换和共享面同步处理，压力方程在整个域上求解。每个内部面在相邻单元的净面通量中符号相反。重启保留原始块顺序、局部节点数、方向及位置的身份校验，允许改变运行时分块。

### NASA 三维凸起通道

数据来自 [Turbulence Modeling Resource 三维凸起通道](https://tmbwg.github.io/turbmodels/bump3d_grids.html)。使用该页的 [Fortran 转换程序](https://tmbwg.github.io/turbmodels/Bump3d/Grids/make3d_bump.f90)构建三维坐标。原始文件为单块，三块布局专用于分块等价回归。展向为第一逻辑轴，沿物理 y 方向负向平移一个单位。此处检验网格、算子与接口，未求解该网站的可压缩湍流基准。

| 节点尺寸 | 物理体积和 | 最小单元体积 | 旧 Aj 归一化差 | 旧面中心差分量同定义复算的归一化差 |
| --- | ---: | ---: | ---: | ---: |
| 5×45×21 | 257.4832284 | 1.239e-7 | 8.91e-13 | 4.67e-16 |
| 9×89×41 | 257.4831513 | 1.381e-8 | 1.74e-12 | 1.38e-15 |

两档与原 `CurvGrid.C` 的节点逐值相等。独立用单元四条平行边的平均向量估计各方向切向量，两档切向夹角余弦绝对值的最大值约为 0.669 和 0.754。节点几何面与旧面中心差分量直接比较时，最大差除以旧场峰值分别约为 56.0% 和 27.8%，均位于入口侧粗间距区域。三角积分体积与旧 `1/Aj` 的最大归一化差分别约为 0.0495% 和 0.0381%。这两组差值反映不同几何离散的影响，不能据此宣称旧程序与当前路径在该网格上逐项等价。

[回归脚本](../amrex_port/tests/nasa_bump_multiblock.py)沿展向第一轴切分三块，含轴置换与反向。对照单块，节点、体积、面积向量、动量、速度、压力与面通量的最大差均为零。两档接口流量分别为 8.80e-6 和 3.52e-5，两侧不平衡为零。平衡源项维持非零流动，两步后最大散度不超过 2.04e-13。非零内部压力另取展向交替 ±1 模态，用节点多边形截面积和展向物理距离独立计算参考值，通量修正与算子绝对误差分别不超过 2.85e-14 和 1.14e-13。该模态只检验算子。另用三方向变化的平滑非零压力场验证实际迭代，结果见[运行说明](04_编译与运行.md)。

### 封闭流动动能契约

无外力、周期或齐次静止壁面可启用 `avwis.energy_constraint=1`。接受步须同时满足增广动量缺陷、散度、边界和[全域动能收支](03_关键算法.md)。`avwis.audit_energy_budget=1` 可单独观察原推进。重启必须保持约束模式。

### VWiS 面度量配对

由同一节点场生成 `VWiSFaceMetrics`，调用者持有其生命周期，将指针传给 `GeneralAdvanceGeometry`。压力求解与通量修正必须使用相同的面系数。黏性牵引和积分合力投影使用同一组逆基与面 Jacobian。该分支暂不支持封闭流动的动能审计与约束。

## 单元速度主导的封闭域推进

`avwis.local_conservation=1` 采用[逐单元守恒公式](03_关键算法.md#封闭流动的逐单元守恒)。每个方向至少三个单元，面面积向量需满足几何闭合。工作区缓存相容投影所需的度量和预条件器。初始投影保留原时间与压力，正式步发布零体积均值的中点压力。周期边界及静止滑移、无滑移壁面可以组合。此方案与 `energy_constraint`、原版面度量和开口边界互斥。

每个单元的动能预算含有相邻单元共同确定的动能通量。检查全域线动量时，有壁面就扣除累计边界冲量。该预算与全域约束路径的动能诊断分开计算。

## 曲线通量驱动的时间契约

[曲线驱动](../amrex_port/applications/flow/AVWiSGeneralFlow.cpp)由 `time_scheme` 同时决定动量系数、投影冲量、压力时刻与检查点格式。`vwis_bdf2` 使用 CN 启动，接受第一步前保留初态的面通量。从第二步起检查 $F^n,F^{n-1}$ 的同步性、无散条件、相邻步号、时刻和固定步长。入口另保存前一速度端点。规定法向面不参与 Newton 校正，所有参与范数的面只能有一个所有者。

旧入口的 `projection_time_coefficient` 测试和曲线时间推进独立。曲线推进的验收依据为[离散方程与停止条件](03_关键算法.md#原生时间方程与非线性求解)、[相同物理时刻与原生阶段对照](verification/原生时间推进.md#原程序时间推进对照)以及[重启测试](../amrex_port/tests/vwis_time_restart_audit.py)。首步没有第二个可插值的压力场。BDF2 第二步后若要采样压力，必须保留真实的上一压力时刻。

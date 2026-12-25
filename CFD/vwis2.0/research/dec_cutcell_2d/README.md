# 二维运动切割单元上的高阶压力投影与几何守恒

本仓库独立实现了 AMReX 二维研究原型。静态局部算法与已有混合高阶方法（HHO）的数学联系可以逐式核对。研究重点是如何在切割边随时间开放或关闭时，把边上的压力矩、时均几何与单元体积变化放进同一次压力求解。当前测试使用制造场，尚未验证真实绕流载荷。原型独立于 VWiS 主求解器。

| 阅读目的 | 入口 |
|---|---|
| 从物理约束推导压力投影 | [第 1–4 节](#projection) |
| 了解非正交误差和局部矩阵 | [第 5–8 节](#reconstruction) |
| 对照装配代码和误差定义 | [第 9–11 节](#assembly) |
| 判断哪些是已有方法，哪些是本项目工作 | [第 12 节 文献与公式对照](#prior-work) |
| 查看静态、运动和往返实验 | [第 13 节 实验结果](#experiments) |
| 编译程序、核对文献公式 | [第 14 节 复现](#reproduce) |

<a id="projection"></a>

一个网格内的流体面积从 $0.7h^2$ 减到 $0.5h^2$。如果壁面不透水，流体密度不变，这一步应当有 $0.2h^2$ 的流体净流出。若求解器坚持把网格边上的净流出量压到零，即使线性系统残差很小，也会留下 $0.2h^2$ 的质量平衡误差（按单位密度、单位厚度计）。

这个例子给出了两个需要分别解决的问题。壁面移动多少，决定流体应当净流出多少。至于从哪条边流出、各流出多少，还取决于预测速度、边的几何和压力梯度。这篇笔记从两条物理约束推导到 [AMReX 几何程序](slab.cpp)和 [Python 混合投影程序](hybrid.py)实际装配的矩阵。

## 1. 压力为什么要由速度约束决定

### 1.1 从动量守恒开始

设密度 $\rho$ 和运动黏度 $\nu$ 为常数，$p_{\rm phys}$ 为物理压力，$\mathbf f$ 为单位质量所受的体力。不可压缩牛顿流体满足

$$
\begin{aligned}
\partial_t\mathbf u+(\mathbf u\cdot\nabla)\mathbf u
&=-\rho^{-1}\nabla p_{\rm phys}+\nu\nabla^2\mathbf u+\mathbf f,\\
\nabla\cdot\mathbf u&=0.
\end{aligned}
$$

第一式给出速度怎样改变，第二式限制哪些速度场可以接受。为看清压力的作用，先用一阶时间分裂写出预测步和校正步。上标 $n$、$n+1$ 表示相邻时刻。

$$
\begin{aligned}
\mathbf u^*&=\mathbf u^n+\Delta t
\big[-(\mathbf u^n\cdot\nabla)\mathbf u^n+\nu\nabla^2\mathbf u^n+\mathbf f^n\big],\\
\mathbf u^{n+1}&=\mathbf u^*-\frac{\Delta t}{\rho}\nabla p_{\rm phys}^{n+1}.
\end{aligned}
$$

对第二式取散度，把目标散度代入左端，

$$
\begin{aligned}
0&=\nabla\cdot\mathbf u^*-\frac{\Delta t}{\rho}\nabla^2p_{\rm phys}^{n+1},\\
\nabla^2p_{\rm phys}^{n+1}&=\frac{\rho}{\Delta t}\nabla\cdot\mathbf u^*.
\end{aligned}
$$

若壁速为 $\mathbf U_w$，流体外法向为 $\mathbf n$，壁面不可穿透给出 $(\mathbf u^{n+1}-\mathbf U_w)\cdot\mathbf n=0$。把速度校正式投影到法向，得到压力的 Neumann 边界条件

$$
\partial_n p_{\rm phys}^{n+1}
=\frac{\rho}{\Delta t}(\mathbf u^*-\mathbf U_w)\cdot\mathbf n.
$$

这一步只指定法向速度。黏性流体的切向无滑移还需要动量方程和近壁速度处理。当前原型直接给定预测场，用来单独检验校正步。上面的显式预测式说明这一步在完整求解器中的位置。

### 1.2 为什么代码中把梯度加回去

从这里起，定义速度修正势 $\phi$ 和一步累计的势 $\lambda$。对于上面采用单一压力值的分裂格式，

$$
\phi=-\frac{\Delta t}{\rho}p_{\rm phys}^{n+1},
\qquad
\lambda=\Delta t\,\phi,
\qquad
\mathbf u^{n+1}=\mathbf u^*+\nabla\phi.
$$

于是 $\nabla^2\phi=-\nabla\cdot\mathbf u^*$，$\partial_n\phi=(\mathbf U_w-\mathbf u^*)\cdot\mathbf n$。若预测步已包含旧压力，校正势对应的是压力增量，恢复物理压力时还要按具体时间格式处理。

[制造解代码](hybrid.py#L162)令 $\mathbf u^*=\mathbf U-\nabla\phi$，目标速度为常量 $\mathbf U$。第二阶段实验表中的压力指修正势 $\phi$。程序求出的单元未知量对应 $\lambda$ 的均值，比较时再除以 $\Delta t$。因此报告中的压力误差衡量修正势的精度，不能直接当作以 Pa 为单位的壁面压力误差。

| 量 | 在二维单位厚度模型中的含义 | 量纲 |
|---|---|---|
| $\mathbf u$ | 速度 | $L/T$ |
| $\phi$ | 梯度给出速度改变量 | $L^2/T$ |
| $\lambda$ | 梯度给出一步累计的速度改变量 | $L^2$ |
| $F_e$ | 单位时间穿过边的面积 | $L^2/T$ |
| $q_e$、$\Delta V_K$ | 一步穿过边的面积、流体面积增量 | $L^2$ |

## 2. 从真实控制体推导运动几何守恒

### 2.1 切割后，哪些边在输运流体

取固定笛卡尔格 $C_K$，与流体域相交得到 $K(t)=C_K\cap\Omega_f(t)$。面积为 $V_K(t)$。图中五边形 $ABEFD$ 是流体，斜边 $EF$ 是壁面。网格右边只有 $BE$ 可通流，下边只有 $DF$ 可通流。

```text
                 ↑
        A──────────────B
        │              │
      ← │    K(t)      E →
        │            ╱ │
        │          ╱   │
        │        ╱  ↘ n_w
        │      ╱  固体 │
        D────F─────────C
           ↓
```

记固定网格上的开放边为 $e(t)$，固体切出的壁面为 $\Gamma_K(t)$，法向统一从流体指向外部。每一瞬间由散度定理，

$$
0=\int_{K(t)}\nabla\cdot\mathbf u\,dA
=\sum_e\int_{e(t)}\mathbf u\cdot\mathbf n_{Ke}\,ds
+\int_{\Gamma_K(t)}\mathbf u\cdot\mathbf n_w\,ds.
$$

对常数函数 1 用 Reynolds 输运定理。固定网格边的法向移动速度为零，只有壁面改变流体面积，

$$
\frac{dV_K}{dt}
=\frac{d}{dt}\int_{K(t)}1\,dA
=\int_{\Gamma_K(t)}\mathbf U_w\cdot\mathbf n_w\,ds.
$$

这条纯几何恒等式就是这里使用的几何守恒律（GCL）。利用不可穿透条件，可以用 $dV_K/dt$ 替换前一式的壁面项。再对一步积分，得到质量约束

$$
\boxed{\Delta V_K+\sum_e D_{Ke}q_e=0},
\qquad
q_e=\int_{t_n}^{t_{n+1}}\int_{e(t)}
\mathbf u\cdot\mathbf n_e\,ds\,dt.
$$

这里 $\Delta V_K=V_K^{n+1}-V_K^n$，$\mathbf n_e$ 是给共享边选定的统一法向，$D_{Ke}=\pm1$ 把它换回单元外法向。固体侵入时 $\Delta V_K<0$，所需净流出量为正。壁面扫掠量已经计入 $\Delta V_K$，装配最终质量方程时不能再加一次完整壁面通量。

### 2.2 为什么要对开口随时间的变化积分

设 $\tau=(t-t_n)/\Delta t$。若直边开放长度在一步内从 $h$ 线性降到 $h/4$，流速法向分量恒为 $U_n$，则

$$
q_e=\Delta t\,U_n\int_0^1 h(1-3\tau/4)\,d\tau
=\frac58 h U_n\Delta t.
$$

冻结步首开口会多算 $3hU_n\Delta t/8$。若中途边完全关闭或重新开启，长度对时间通常分段变化，只取两个端点也可能遗漏中间过程。

[slab.cpp](slab.cpp)把网格边写成 $\mathbf x(s)=\mathbf a+s\mathbf l$，其中 $s\in[0,1]$。凸腔体的一条壁面在起点经过 $\mathbf b$，外法向为 $\mathbf n$，一步平移 $\mathbf d$。某个边点位于该壁面的流体侧，当且仅当

$$
\begin{aligned}
\mathbf n\cdot(\mathbf a+s\mathbf l-\mathbf b-\tau\mathbf d)&\le0,\\
(\mathbf n\cdot\mathbf l)s-(\mathbf n\cdot\mathbf d)\tau
&\le\mathbf n\cdot(\mathbf b-\mathbf a).
\end{aligned}
$$

这在 $(s,\tau)$ 正方形中是一条直线划出的半平面。依次用所有壁面裁剪，留下开放区域 $S_e$。计算移动壁面落在格内的部分时，改用 $\mathbf x=\mathbf a+s\mathbf l+\tau\mathbf d$，再用固定格的四个半平面裁剪。

```text
       τ                             τ
       1 ┌────────────┐              1 ┌────────────┐
         │ 可通流 ╱   │                │            │
         │      ╱     │       →        │  S_e 的    │
         │    ╱ 固体  │                │  面积积分  │
       0 └────────────┘ s            0 └────────────┘ s
         0            1                0            1
```

对固定网格边，时均开口长度为 $\bar\ell_e=\|\mathbf l\|\,|S_e|$。对任意被积函数 $f$，时均空间边积分为

$$
\int_0^1\int_{e(\tau)} f\,ds_{\rm phys}\,d\tau
=\|\mathbf l\|\int_{S_e} f(\mathbf x(s,\tau),\tau)\,ds\,d\tau.
$$

代码对参数多边形扇形剖分，用三角形上的 Duffy 变换积分。这里的测度是每一时刻的空间长度乘归一化时间。计算一步累计通量还要乘 $\Delta t$。几何端点面积独立裁剪，因而可以用均匀平移检验两条计算路径是否相符。

## 3. 从有向边到离散外微分

### 3.1 为什么拓扑矩阵只有整数

二维网格上，给每条边选一个起点和终点。沿边从 $a$ 走到 $b$，把右手侧法向定为正通量方向。每个单元的边界逆时针遍历时，右手侧恰好是外侧。于是边与单元的方向一致时取 $+1$，相反时取 $-1$。

对顶点标量 $\psi$ 定义 $(d_0\psi)_e=\psi_b-\psi_a$。对边上的有向积分 $q$ 定义 $(d_1q)_K=\sum_e(d_1)_{Ke}q_e$。以三角形 $ABC$ 为例，三条边依次取 $AB,BC,CA$，

$$
d_0=\begin{bmatrix}-1&1&0\\0&-1&1\\1&0&-1\end{bmatrix},
\qquad d_1=\begin{bmatrix}1&1&1\end{bmatrix},
\qquad d_1d_0=\begin{bmatrix}0&0&0\end{bmatrix}.
$$

多边形上同样成立，因为每个顶点恰好作为起点和终点各出现一次。对二维流函数取 $\mathbf u=(\partial_y\psi,-\partial_x\psi)$，则沿有向边有 $\mathbf u\cdot\mathbf n\,ds=d\psi$。因此用端点差构造的通量在闭合单元上代数相消。[第一阶段拓扑检查](projection.hpp)按整数逐项验证这一点。

这里要区分三种矩阵。$d_1$ 含完整闭合边界，$D$ 只保留参与压力校正的共享网格边，后文的 $E_K$ 还会作用在压力矩上。把边界列从 $d_1$ 删掉后，必须将其贡献移到约束右端。运动实验使用时段内的共享边与体积变化，另行检查 GCL。静态复形的 $d_1d_0=0$ 本身推不出运动几何守恒。

### 3.2 双单元的方向与伴随关系

固定共享边法向从 $L$ 指向 $R$。一次存储的正通量 $q_e$ 在左格算流出，在右格算流入。这条边对应

$$
D_{:e}=\begin{bmatrix}1\\-1\end{bmatrix},
\qquad (D^T\lambda)_e=\lambda_L-\lambda_R.
$$

对所有内部边求和，得到离散分部积分中的代数关系

$$
\lambda^TDq=\sum_e(\lambda_L-\lambda_R)q_e=(D^T\lambda)^Tq.
$$

这里 $Dq$ 是净流出积分。若要计算固定单元上的平均散度，还需除以面积。令 $V$ 为单元面积对角阵，$M$ 为通量内积矩阵。取 $\operatorname{div}_h=V^{-1}D$、$\operatorname{grad}_h=-M^{-1}D^T$，则

$$
\langle\lambda,\operatorname{div}_h q\rangle_V
=\lambda^TDq
=-\langle\operatorname{grad}_h\lambda,q\rangle_M.
$$

负号来自压力沿正法向增加时取 $\lambda_R-\lambda_L$。上式已消去已知边界项。在旋度、散度的拓扑恒等式之外，压力与通量的伴随性还依赖所选内积。

## 4. 投影的变分推导

### 4.1 为什么两点公式中有边长除以距离

在正交网格上，中心连线平行于共享边法向，中心距为 $d_e$。若累计势在这一小段上近似线性，且一步内采用固定空间势，则

$$
\delta q_e\simeq\bar\ell_e\,\partial_n\lambda
\simeq\frac{\bar\ell_e}{d_e}(\lambda_R-\lambda_L).
$$

令 $H_0=\operatorname{diag}(\bar\ell_e/d_e)$，便有 $q=q^*-H_0D^T\lambda$。在原型的两点基线中 $d_e=h$。代入运动质量约束，

$$
\boxed{DH_0D^T\lambda=Dq^*+\Delta V}.
$$

量纲也能帮助检查程序。二维时 $\bar\ell_e/d_e$ 无量纲，$\lambda$、$q$ 与 $\Delta V$ 都是面积。若把未知量换成 $\phi$，左端要多乘 $\Delta t$。若通量改用时间平均值，右端的面积变化则需除以 $\Delta t$。

### 4.2 满足守恒的通量有很多组，为什么选这一组

令 $M$ 为对称正定矩阵。固定预测通量后，寻找在该内积下改变最小的可行通量，

$$
\min_q\,\frac12(q-q^*)^TM(q-q^*),
\qquad Dq+\Delta V=0.
$$

设约束可行，引入乘子 $\lambda$，

$$
\mathcal L=\frac12(q-q^*)^TM(q-q^*)+\lambda^T(Dq+\Delta V).
$$

分别对 $q$、$\lambda$ 取任意扰动，要求一阶变分为零，

$$
\begin{aligned}
\delta_q\mathcal L&=\delta q^T[M(q-q^*)+D^T\lambda]=0,\\
\delta_\lambda\mathcal L&=\delta\lambda^T(Dq+\Delta V)=0.
\end{aligned}
$$

整理为约束线性系统，再消去通量，

$$
\begin{bmatrix}M&D^T\\D&0\end{bmatrix}
\begin{bmatrix}q\\\lambda\end{bmatrix}
=\begin{bmatrix}Mq^*\\-\Delta V\end{bmatrix},
\qquad
\begin{aligned}
q&=q^*-M^{-1}D^T\lambda,\\
DM^{-1}D^T\lambda&=Dq^*+\Delta V.
\end{aligned}
$$

取 $M_{ee}=d_e/\bar\ell_e$ 就恢复了两点公式。直观地说，开口越窄，保持相同通量需要的速度越大，改变该面通量的代价也越大。完全关闭的边从未知量中移除，避免除以零。

### 4.3 零空间、可解性和能量

对任意单元向量 $v$，

$$
v^TDM^{-1}D^Tv=(D^Tv)^TM^{-1}(D^Tv)\ge0.
$$

封闭连通区域上 $D^T\mathbf1=0$，压力加常数不改变通量。右端必须满足 $\mathbf1^T(Dq^*+\Delta V)=0$。封闭刚体平移时，总面积不变，内部通量逐对抵消。若有多个互不相通的流体分量，每个分量都要单独检查兼容性与常数零空间。固定某个压力值不能补救净流量不平衡。

记 $\delta=q^*-q=M^{-1}D^T\lambda$。对任意守恒扰动 $Dz=0$，有 $\langle\delta,z\rangle_M=\lambda^TDz=0$。在固定、齐次边界下，可令 $z=q$，于是

$$
\|q^*\|_M^2=\|q\|_M^2+\|\delta\|_M^2.
$$

运动时 $Dq=-\Delta V$，交叉项为 $-2\lambda^T\Delta V$。正交投影针对的是可行集合内的扰动方向，不能据此要求运动壁面作用下的总动能单调下降。这里的范数也只描述这一步的离散投影。

### 4.4 用两个单元手算一次

两格共用一条边，其余边给定零通量。按整格面积归一化，取 $\Delta V=(-0.2,0.2)^T$，$q^*=0.05$，$H_0=0.5$。则

$$
0.5\begin{bmatrix}1&-1\\-1&1\end{bmatrix}
\begin{bmatrix}\lambda_L\\\lambda_R\end{bmatrix}
=\begin{bmatrix}-0.15\\0.15\end{bmatrix}.
$$

定 $\lambda_R=0$，得 $\lambda_L=-0.3$。修正后 $q=0.05-0.5(-0.3)=0.20$。左格流出 $0.20$，右格流入 $0.20$，两格分别满足质量平衡。省略 $\Delta V$ 时算出的 $q=0$，正好留下开头算例中的误差。

<a id="reconstruction"></a>

## 5. 从两点近似过渡到边压力矩

设中心连线向量为 $\mathbf r=d_n\mathbf n+d_t\mathbf t$，$\mathbf t$ 为边切向。对仿射势 $\lambda=a+\mathbf b\cdot\mathbf x$，有精确等式

$$
\lambda_R-\lambda_L=d_n\partial_n\lambda+d_t\partial_t\lambda.
$$

若把两点差直接除以 $d_n$，会额外引入 $(d_t/d_n)\partial_t\lambda$。例如 $\lambda=y$，竖直公共边的法向沿 $x$，真实法向导数为零。若左右中心高差为 $h/4$，法向间距为 $h$，两点近似却给出 $1/4$。

即使仍用原笛卡尔中心，开放段的中点也可能偏移。取 $\lambda=xy$，竖边法向导数为 $y$。若整边为 $0\le y\le h$，只开放上半段，真实修正量为

$$
\int_{h/2}^h y\,dy=\frac38h^2.
$$

用整边中心处的导数乘开放长度只能得到 $(h/2)(h/2)=h^2/4$，少算三分之一。这个例子说明，即使中心连线仍与边正交，仅更新开口长度也无法恢复正确通量。

下一步需要知道势在边上怎样变化。这里把场限制到边上的取值称为**迹**。单元保留一个平均值，边保留平均值和线性变化的矩。共享边只定义一套迹未知量，使两侧单元能够共同决定法向通量。

## 6. 单元均值和边矩为什么足够重构二次势

### 6.1 坐标、积分与未知量

以下推导对应 [local_hodge](hybrid.py#L98)。对一个单元在该时段内的所有边积分点，取坐标平均作为原点 $\mathbf c_K$，取两坐标方向跨度的较大者为 $s_K$。局部坐标为 $\boldsymbol\xi=(\mathbf x-\mathbf c_K)/s_K=(\xi,\eta)$。它只用于改善局部多项式计算的尺度，不要求原点是流体形心。

用下列括号表示在归一化空间和时间上的积分，带帽的区域和边均采用局部坐标。

$$
[f]_K=\int_0^1\int_{\widehat K(\tau)} f\,d\widehat A\,d\tau,
\qquad
[f]_e=\int_0^1\int_{\widehat e(\tau)} f\,d\widehat s\,d\tau.
$$

记 $v=[1]_K$、$w_e=[1]_e$。物理时均面积是 $s_K^2v$，时均边长是 $s_Kw_e$。二维下，两个物理梯度带来的 $s_K^{-2}$ 恰好与面积因子抵消，法向导数中的 $s_K^{-1}$ 也与边长因子抵消。因此下面两个刚度积分都可直接在局部坐标计算。

每条边用 $\psi_{e0}=1$ 和加权中心化后的线性迹基。基函数按边平均内积正交归一，

$$
[\psi_{e\alpha}\psi_{e\beta}]_e=w_e\delta_{\alpha\beta},
\qquad
a_{e\alpha}=\frac{[\lambda\psi_{e\alpha}]_e}{w_e},
\qquad a_K=\frac{[\lambda]_K}{v}.
$$

所以 $a_{e0}$ 是边均值。静止直边上，两个空间坐标沿边只有一个独立变化方向。平移壁面的采样点可能覆盖二维条带，这时有两个独立的线性方向。[read_geometry](hybrid.py#L42)对加权中心化坐标作奇异值分解，保留奇异值大于 $10^{-13}$ 的方向。该阈值针对本实验单位域。

设边矩总数为 $m$。把单元均值和边矩排成向量 $a\in\mathbb R^{1+m}$，令 $y=E_Ka$，即

$$
y_{e0}=a_{e0}-a_K,\qquad y_{e\alpha}=a_{e\alpha}\quad(\alpha>0).
$$

例如三条边各有均值和一个线性矩时，未知量按 $(a_K,a_{10},a_{11},a_{20},a_{21},a_{30},a_{31})$ 排列，

$$
E_K=\begin{bmatrix}
-1&1&0&0&0&0&0\\
0&0&1&0&0&0&0\\
-1&0&0&1&0&0&0\\
0&0&0&0&1&0&0\\
-1&0&0&0&0&1&0\\
0&0&0&0&0&0&1
\end{bmatrix}.
$$

常数势的所有均值相同，所有高阶矩为零，所以 $E_Ka=0$。把高阶矩也减去单元均值会破坏这个性质。

### 6.2 从分部积分得到重构方程

取去常数的二次基 $z=(\xi,\eta,\xi^2,\xi\eta,\eta^2)^T$，记 $\bar z_i=[z_i]_K/v$。用如下形式表示局部势，

$$
\lambda_h=a_K+\sum_{j=1}^5 c_j(z_j-\bar z_j).
$$

它对任意 $c$ 都保持单元均值。用梯度内积确定五个系数，对每个测试函数 $z_i$ 要求

$$
[\nabla z_i\cdot\nabla\lambda_h]_K
=[\nabla z_i\cdot\nabla\lambda]_K.
$$

梯度均对局部坐标求导。左端为 $\sum_j G_{ij}c_j$，其中 $G_{ij}=[\nabla z_i\cdot\nabla z_j]_K$。右端对每个时刻在空间上分部积分，再在时间上积分，

$$
[\nabla z_i\cdot\nabla\lambda]_K
=\sum_e[\lambda\,\partial_n z_i]_e-[\lambda\,\Delta z_i]_K.
$$

对这五个基函数，$\Delta z=(0,0,2,0,2)^T$。因此体积分只需要 $a_K$。每一段直边的法向在本次平移中固定，$\partial_n z_i$ 是空间一次函数，恰在边迹基张成的空间内，故

$$
[\lambda\,\partial_n z_i]_e
=\sum_\alpha a_{e\alpha}[\psi_{e\alpha}\partial_n z_i]_e.
$$

再对 $\nabla z_i$ 用散度定理，有 $v\Delta z_i=\sum_e[\partial_n z_i]_e$。把单元均值项分到每条边的常数矩中，得到

$$
\begin{aligned}
\sum_j G_{ij}c_j
&=\sum_e (a_{e0}-a_K)[\partial_nz_i]_e
 +\sum_e\sum_{\alpha>0}a_{e\alpha}[\psi_{e\alpha}\partial_n z_i]_e,\\
B_{i,e\alpha}&=[\psi_{e\alpha}\partial_n z_i]_e,\\
Gc&=By,\qquad c=Ry,\qquad R=G^{-1}B.
\end{aligned}
$$

程序以 `solve(gram, b[:, 1:])` 一次求出多列，避免显式求逆。只要单元具有正面积且积分充分，$c^TGc$ 就是多项式梯度的平方积分。它为零时多项式只能是常数，基中已去掉常数，所以 $G$ 正定。极薄单元仍可能使它接近奇异。

### 6.3 用一个具体基函数检查公式

取 $z_i=\xi^2$，有 $\nabla z_i=(2\xi,0)$，$\partial_nz_i=2\xi n_x$。上面的第 3 行展开为

$$
2[\xi]_Kc_1+4[\xi^2]_Kc_3+2[\xi\eta]_Kc_4
=\sum_e[2\xi n_x\lambda]_e-2va_K.
$$

右侧边积分包含坐标和压力的乘积。若只保存边均值，通常无法计算这一项。这也是二次重构需要线性迹矩的直接原因。若升到三次基，拉普拉斯会包含一次项，法向导数会包含二次项，此时还需增加相应的体矩和边矩。

## 7. 从重构得到正定的混合逆 Hodge

### 7.1 为什么还需要稳定项

仅用重构梯度能量会得到 $y^TR^TGRy$。以四条直边、每边两个矩为例，$m=8$ 而 $R$ 只有五行，故至少存在三个独立方向满足 $Ry=0$。这些边数据可能不为零，却不产生梯度能量。

令 $P$ 把多项式系数映回各边相对单元平均的迹矩，

$$
P_{e\alpha,j}=\frac{[\psi_{e\alpha}(z_j-\bar z_j)]_e}{w_e}.
$$

对可以由二次多项式表示的数据，$y=Pc$。将每个基函数依次代入上一节的分部积分关系，得到 $BP=G$，所以 $RP=I_5$。因此 $PRy$ 是重构多项式能够解释的边数据，$Sy=(I_m-PR)y$ 是剩余部分。

给每个边矩配上权重 $W_{e\alpha,e\alpha}=w_e>0$。定义

$$
\boxed{
H_K=R^TGR+S^TWS,\qquad
S=I_m-PR,\qquad
A_K=E_K^TH_KE_K.
}
$$

它把扩充的压力差及迹矩映成积分通量矩。这个局部逆 Hodge 与第四节的两点权重作用在不同的空间，不能逐面替换。

### 7.2 一致性和正定性分别怎样检验

由于 $SP=0$，稳定项在二次多项式空间消失。利用 $G=G^T$，

$$
H_KP=R^TGRP+S^TWSP=R^TG=B^T.
$$

也就是说，输入二次多项式的边数据，输出的就是它各边法向导数的积分矩。CSV 的 `patch` 记录所有单元中 $H_KP-B^T$ 的最大绝对元素。这个检验比只确认矩阵对称更直接。

对任意 $y$，

$$
y^TH_Ky=(Ry)^TG(Ry)+(Sy)^TW(Sy)\ge0.
$$

若等号成立，则 $Ry=0$ 且 $Sy=0$。由 $y=PRy+Sy$ 得 $y=0$。故 $H_K$ 正定。$A_K$ 保留常数零空间，因为 $E_K$ 消去常数。这解释了代码为什么检查 $G,H_K$ 的 Cholesky 分解，却在全局求解前另行固定压力。

| 数学量 | 二次重构维度 | [局部源码](hybrid.py#L98) | 用途 |
|---|---|---|---|
| $E_K$ | $m\times(m+1)$ | `incidence` | 提取边与单元的差 |
| $G$ | $5\times5$ | `gram` | 梯度内积 |
| $B$ | $5\times m$ | `b[:, 1:]` | 分部积分右端 |
| $P$ | $m\times5$ | `projection[1:]` | 投影回边迹矩 |
| $R$ | $5\times m$ | `grad` | 重构系数 |
| $S$ | $m\times m$ | `defect` | 多项式未表示部分 |
| $H_K$ | $m\times m$ | `metric` | 从差量得到法向通量矩 |
| $A_K$ | $(m+1)\times(m+1)$ | `matrix` | 组装全局系统 |

一次对照保留同样的边矩和稳定项形式，只取 $z=(\xi,\eta)^T$，表中的 5 相应换成 2。

## 8. 如何从边界积分恢复几何矩

局部程序已有裁剪后的边界积分点。为使体矩和边矩取自同一份几何，利用齐次多项式的性质。设 $m_k(\xi,\eta)=\xi^a\eta^b$，$a+b=k$，则

$$
\begin{aligned}
\nabla\cdot(\boldsymbol\xi m_k)
&=2m_k+\xi\partial_\xi m_k+\eta\partial_\eta m_k\\
&=(2+k)m_k,\\
[m_k]_K&=\frac{1}{2+k}\sum_e[(\boldsymbol\xi\cdot\mathbf n)m_k]_e.
\end{aligned}
$$

取 $k=0$ 得 $v=\tfrac12\sum_e[\boldsymbol\xi\cdot\mathbf n]_e$。一次矩除以 3，二次矩除以 4。设 $z_i$ 次数为 $k_i$，则 $\nabla z_i\cdot\nabla z_j$ 的次数为 $k_i+k_j-2$，所以

$$
G_{ij}=\frac{\sum_e[(\boldsymbol\xi\cdot\mathbf n)
(\nabla z_i\cdot\nabla z_j)]_e}{k_i+k_j}.
$$

这解释了 `hybrid.py` 中 `radial`、`degree+2` 以及 `degree[:, None]+degree` 的来源。径向因子带符号，不能直接取绝对值。公式在每个时刻对空间积分成立，时间平均后依然成立。这里的 $v$ 用于局部内积，GCL 用的 $\Delta V$ 来自两个时刻的独立面积，二者用途不同。

<a id="assembly"></a>

## 9. 联合装配压力、内边连续性和壁面条件

### 9.1 局部矩阵的每一行代表什么

令 $\Lambda$ 收集全局单元均值和边矩，$T_K$ 从中提取本格自由度 $a=T_K\Lambda$。共享内边在两格使用同一套迹基和系数，法向相反。定义从单元向外为正的校正通量矩

$$
r_K=H_KE_Ka,\qquad A_Ka=E_K^Tr_K.
$$

利用第六节写出的 $E_K$，可以直接读出局部响应的每一行，

$$
(A_Ka)_{\rm cell}=-\sum_{e\subset\partial K}r_{Ke0},
\qquad
(A_Ka)_{e\alpha}=r_{Ke\alpha}.
$$

单元行仅累加每条边的常数矩，因为净流量是法向速度对边的积分。其余迹矩控制沿边变化，不额外贡献净流量。这也是 [experiment](hybrid.py#L162) 从 `response[j]` 提取共享通量后，按该边自由度数量跳到下一条边的原因。

### 9.2 三类右端及其符号

设 $I_K$ 为内部开放边，$W_K$ 为移动壁面。壁面所需的法向修正矩为

$$
g_{Ke\alpha}=\Delta t\int_0^1\int_{e(\tau)}
\psi_{e\alpha}(\mathbf U_w-\mathbf u^*)\cdot\mathbf n_w
\,ds_{\rm phys}\,d\tau.
$$

制造场中 $\mathbf U_w=\mathbf U$，因此差值恰为 $\nabla\phi$。已知的 $g$ 表示预测壁面通量到目标壁面通量的差，$\Delta V_K$ 表示壁面几何变化，两者物理意义不同。

**内边行。** 同一条边上的两个外向修正应互为相反数。装配时让两侧在同一行相加，右端为零，

$$
r_{Le\alpha}+r_{Re\alpha}=0.
$$

**壁面行。** 边界只有一侧流体，直接令 $r_{Ke\alpha}=g_{Ke\alpha}$。

**单元行。** 最终内边通量必须满足

$$
\Delta V_K+\sum_{e\in I_K}(D_{Ke}q_e^*+r_{Ke0})=0.
$$

将内边校正项移到左边，再把壁面修正补入局部矩阵的单元行，

$$
\begin{aligned}
-\sum_{e\in I_K}r_{Ke0}
&=\Delta V_K+\sum_{e\in I_K}D_{Ke}q_e^*,\\
-\sum_{e\in I_K\cup W_K}r_{Ke0}
&=\Delta V_K+\sum_{e\in I_K}D_{Ke}q_e^*
-\sum_{e\in W_K}g_{Ke0}.
\end{aligned}
$$

这正是 `rhs[i, 0]` 先加 `dv`，再加带方向的 `predicted`、减去壁面 `neumann[key][0]` 的原因。若把第二行中的壁面项移回去，就恢复第一行，壁面移动造成的体积变化只出现一次。

### 9.3 从局部到全局

$$
\boxed{A\Lambda=b,\qquad
A=\sum_K T_K^TE_K^TH_KE_KT_K.}
$$

$T_K$ 只负责局部到全局的编号。对于任意全局向量 $v$，

$$
v^TAv=\sum_K (E_KT_Kv)^TH_K(E_KT_Kv)\ge0.
$$

常数零空间的一个基向量取值为所有单元均值和边均值为 1、其余线性矩为 0。记该向量为 $c_0$，检验 $c_0^Tb$ 时，单元行中的壁面常数矩与壁面行抵消，内部预测通量也两两抵消，只剩 $\sum_K\Delta V_K$。这说明封闭腔体的总面积变化直接关系到压力系统的可解性。

原型固定时均面积最大单元的势均值，删除相应行列做稀疏直接分解。初解后用局部差量重算残差，

$$
r=b-\sum_K T_K^TE_K^T\big[H_K(E_KT_K\Lambda)\big].
$$

复用原分解解一次增量方程，再把增量加回。最后检查包括固定行在内的完整残差。恢复通量时，先把两侧局部结果都换成统一方向，比较差值，再让相邻单元读取同一份修正，

$$
q_e=q_e^*+D_{Ke}r_{Ke0}.
$$

这里是加号。第四节使用减号，是因为该节的 $D^T\lambda$ 取左减右，局部响应 $r$ 已经包含朝外的梯度方向。两者规定的正通量方向一致。

## 10. 一步计算怎样组织

```text
       起点多边形、一步位移、AMReX 背景格
                         │
             ┌───────────┴────────────┐
             ↓                        ↓
       端点空间裁剪              边与时间的联合裁剪
       V(n), V(n+1)             时均开口、壁面片、积分点
             │                        │
             ↓                  ┌─────┴─────────┐
            ΔV                  ↓               ↓
             │            预测通量与壁面矩    局部 E、G、B、P
             │                  │               ↓
             └─────────┬────────┘             H、A_K
                       ↓                        │
                  三类约束右端                  │
                       └─────────┬──────────────┘
                                 ↓
                     全局装配、定标、求解与校正
                                 ↓
                       共享通量与逐格质量平衡
```

| 计算顺序 | 主要代码 | 要核对的中间量 |
|---|---|---|
| 1 | [slab.cpp](slab.cpp) | 端点面积、边方向、参数多边形 |
| 2 | [quadrature 与 read_geometry](hybrid.py#L24) | 每条内边两侧共用同一组积分点、迹基、编号 |
| 3 | [local_hodge](hybrid.py#L98) | 局部时均面积、正定性检验、$H_KP-B^T$ |
| 4 | [exact_mean](hybrid.py#L153) | 独立于求解系数的制造势均值 |
| 5 | [experiment](hybrid.py#L162) | 三列右端、固定压力、恢复共享通量、两点对照 |
| 6 | [verify_hybrid.py](verify_hybrid.py) | 加密误差、往返平移、统一速度和反例 |

AMReX 在这里管理二维背景域和分盒遍历。C++ 导出几何，Python 组装全局稀疏矩阵并用 SciPy 求解。每一段从给定的解析速度重新开始，往返实验传递的是几何位置。没有将本步数值速度送进下一步动量预测器。

## 11. 如何用实验判断推导是否成立

### 11.1 先检查二次多项式能否再现

令 $\phi=x^2+y^2+xy$，则 $\nabla\phi=(2x+y,2y+x)^T$，$\Delta\phi=4$。规定 $\mathbf u^*=\mathbf U-\nabla\phi$。解析上加回 $\nabla\phi$ 正好恢复均匀速度，边上法向导数在本节所用直壁上为一次函数。第七节的 $H_KP=B^T$ 预言，该场应能在局部积分和全局求解精度允许的范围内恢复。

[原始数据](results/hybrid.csv)中 `reverse` 的四个时间段包含两次正向、两次反向平移。二次势均值误差均小于 $5\times10^{-16}$，通量误差小于 $6\times10^{-15}$。有限个多项式可以精确再现，并不决定一般流场的收敛阶。

### 11.2 再用超出重构空间的三次势检验加密

取 $\phi=x^3+y^3+xy$。对每个单元求真实时空均值 $\bar\phi_K$，定义 $e_K=\Lambda_K/\Delta t-\bar\phi_K$。用物理时均面积 $\bar V_K$ 去掉任意的常数偏移，

$$
\bar e=\frac{\sum_K\bar V_K e_K}{\sum_K\bar V_K},
\qquad
\epsilon_\phi=\left(\frac{\sum_K\bar V_K(e_K-\bar e)^2}
{\sum_K\bar V_K}\right)^{1/2}.
$$

内部通量的解析值为 $q_e^{\rm ex}=\Delta t\,\bar\ell_e\,\mathbf U\cdot\mathbf n_e$。在三种离散上都使用同一范数，

$$
\epsilon_q=\frac{1}{\Delta t}\left(
\sum_{e\ {\rm internal}}\frac{h}{\bar\ell_e}(q_e-q_e^{\rm ex})^2
\right)^{1/2},
\qquad
r=\frac{\log(\epsilon_h/\epsilon_{h/2})}{\log 2}.
$$

例如平移实验中，二次重构在 $64^2$ 和 $128^2$ 网格的 $\epsilon_q$ 分别约为 $1.730\times10^{-6}$ 和 $3.421\times10^{-7}$，所以 $r\approx2.338$。同一最细网格上的两点误差约为 $9.580\times10^{-5}$，两者之比约 280。该比值只比较这组制造场的通量误差。高阶系统还使用壁面导数矩，未知量从 6910 增至 38406。该实验没有比较等计算成本下的误差。

### 11.3 最后隔离几何守恒误差

同一全局矩阵求解三列右端。第一列检验非零梯度的制造势。第二、三列令 $\mathbf u^*=\mathbf U$，此时理论修正为零，区别仅在第二列刻意省略 $\Delta V$。若几何积分一致，第三列原本就满足

$$
\Delta V_K+\sum_e D_{Ke}
  \bar\ell_e\,(\mathbf d\cdot\mathbf n_e)=0.
$$

两列解完后都用真实面积变化回算

$$
\epsilon_{\rm bal}=\max_K
\frac{|\Delta V_K+\sum_eD_{Ke}q_e|}{h^2}.
$$

在 $128^2$ 平移实验的二次重构中，省略体积变化的对照列得到约 0.685。正确装配的第一、三列共同取最大值约为 $2.87\times10^{-13}$。分母是整格面积。若要看极小单元内的时均散度尺度，还需除以时均流体面积和时间步长，应当另列指标。

**结论的范围**　这些测试分别检查了多项式一致性、离散投影精度和运动几何守恒。非正交性来自笛卡尔网格被倾斜边界切割。网格加密时，多边形边数和时间步长也随之变化。现有结果无法单独给出时间阶、任意曲线网格的精度或外绕流升阻力的收敛阶。下一项独立检验应当用数值预测速度恢复壁面矩，再与这里的解析壁面矩对照。

<a id="prior-work"></a>

## 12. 已有方法与本原型的贡献

**结论**　本项目自行实现了二维运动切割单元上的混合压力投影，并提供了可以复算的对照实验。静态局部重构可以具体对应到混合高阶方法（Hybrid High-Order，HHO）的一种已有次数选择。运动域的质量约束也有明确先例。现有证据支持把成果表述为自主实现和数值研究，尚不足以主张首创高阶 Hodge 算子或首创运动几何守恒投影。

### 12.1 哪些思路已有先例

对照范围以能直接关联源码中某个算子、约束或实验的原始论文为主。检索词覆盖 discrete exterior calculus、compatible discrete operator、mimetic cut-cell、mixed-order HHO、unfitted HHO、space-time HDG、moving cut-cell 和 geometric conservation law。下表按问题排列。链接指向论文或作者预印本，年份差异可能来自预印本与正式出版时间。这是针对当前实现的文献对照，不能据此排除其他独立工作。

| 本文中的问题 | 已有工作 | 与原型的关系和限制 |
|---|---|---|
| 拓扑关系与度量如何分开 | [Bonelle 与 Ern，兼容离散算子](https://arxiv.org/abs/1211.3354)、[Mohamed 等，曲面流动的 DEC 离散](https://www.sciencedirect.com/science/article/abs/pii/S0021999116000929) | 关联矩阵与度量算子分工、以 DEC 表达不可压缩流动都有先例。本文第 3 节使用离散外微分，第二阶段采用扩充迹矩的局部混合算子，尚未构造完整的时空原始与对偶复形。 |
| 切割网格与拟态离散能否结合 | [Beltman 等，保守拟态切割单元法](https://ir.cwi.nl/pub/29296/Beltman2019_Chapter_ConservativeMimeticCut-CellMet.pdf) | 笛卡尔切割网格上保持离散守恒结构已有不可压缩流动研究。本文检查的共享通量、局部兼容性和压力投影仅覆盖其中一部分物理要求。 |
| 单元均值、边一次矩与二次重构 | [Cockburn、Di Pietro 与 Ern，2016，§2.2](https://www.numdam.org/item/10.1051/m2an/2015051.pdf#page=3) | 论文允许边次数 1 和单元次数 0。第 12.2 节逐式比较重构和稳定化，并指出短边权重的差别。 |
| 界面切穿网格后怎样处理局部高阶算子 | [Burman 与 Ern，非贴体 HHO](https://arxiv.org/abs/1710.10132)及[带单元聚合的扩展](https://epubs.siam.org/doi/10.1137/19M1285901) | 已有椭圆界面方法处理切割几何和小单元。第二阶段只在凸多边形腔体内求单侧压力，未实现跨材料界面的跳跃条件或单元聚合。 |
| 壁面运动如何进入压力方程 | [Seo 与 Mittal，2011，式 (24)–(26)](https://engineering.jhu.edu/fsag/wp-content/uploads/2014/06/JCP_Seo_Mittal_2011_2.pdf#page=8)及[2022 年隐式运动切割单元研究](https://www.sciencedirect.com/science/article/pii/S0021999122001863) | 利用切割几何、质量约束和压力速度耦合抑制非物理压力振荡已有研究。本文直接检验一步体积收支，未计算振荡圆柱的物理压力和载荷，不能与这些论文的减振结果等同。 |
| 如何跨越时间步保持守恒 | [NASA 笛卡尔运动边界法，式 (9)–(10)](https://www.nas.nasa.gov/assets/nas/pdf/staff/Murman_S_AIAA2003-1119.pdf#page=7)及[Horváth 与 Rhebergen，运动域时空混合 DG](https://arxiv.org/abs/1910.08616) | 前者从时空控制体写守恒，后者求解运动域上的不可压缩方程。本文在边参数与时间组成的区域内积分，势在每段内使用一个空间多项式，未引入独立的时间多项式自由度。 |
| 对流和能量如何处理 | [Botti、Di Pietro 与 Droniou，采用 Temam 形式的 HHO](https://arxiv.org/abs/1807.07345) | 已有不可压缩方程的 HHO 对流稳定化研究。本文只验证局部矩阵与压力校正，尚无全时间步能量估计。 |

### 12.2 静态局部算子与 HHO 究竟有多接近

取 [Cockburn 等式 (2.1)–(2.5)](https://www.numdam.org/item/10.1051/m2an/2015051.pdf#page=3) 中的单位扩散张量，边多项式次数 $k=1$、单元次数 $l=0$。在固定多边形 $K$ 上，单元未知量 $v_K$ 是常数，边未知量 $v_F$ 是线性函数。令 $r_K v$ 为二次重构，用物理长度和面积定义内积。原文局部 Neumann 问题化为

$$
\begin{aligned}
(\nabla r_K v,\nabla w)_K
&=\sum_{F\subset\partial K}(v_F-v_K,\partial_n w)_F,
\qquad w\in\mathbb P^2(K),\\
(r_K v,1)_K&=(v_K,1)_K.
\end{aligned}
$$

第一行省去了 $\nabla v_K$，因为常数的梯度为零。第二行固定重构的常数项。换到第 6 节的基，恰好得到 $Gc=BE_Ka$。因此 $R=G^{-1}B$ 的来源可以直接追溯到这一重构。第 7 节的 $R^TGR$ 则是重构梯度内积的矩阵表达。

稳定项需要再比较一步。用 $\pi_K^0$ 表示单元均值投影、$\pi_F^1$ 表示边一次投影。由于 $\pi_K^0 r_Kv=v_K$，原文式 (2.5) 的修正多项式化为

$$
v_K+(r_Kv-\pi_K^0r_Kv)=r_Kv.
$$

于是式 (2.4) 中的边残差 $\pi_F^1(r_Kv-v_F)$ 在本文归一化迹基中对应 $-(I-PR)y$ 的边分量。双线性型中两次负号相消。若边惩罚系数为 $\tau_F$，每个迹矩的实际矩阵权重就是 $\lvert F\rvert\tau_F$。

| 静态二维、单位扩散 | 惩罚系数 | 归一化迹基下每个矩的权重 |
|---|---|---|
| 论文式 (2.4) 后的取法 | $1/h_F$，直边直径 $h_F=\lvert F\rvert$ | $1$ |
| [当前程序](hybrid.py#L98) | $1/s_K$，$s_K$ 为局部积分点跨度 | $\lvert F\rvert/s_K$ |

因此，**使用相同权重时，两者的静态局部双线性型在上述条件下相同**。按各自原取法，短边相对单元跨度越小，程序给该边的惩罚越轻。这个差异会影响非多项式分量。由于 $SP=0$，只做二次多项式再现测试无法识别它。局部 Cholesky 通过也不能证明稳定性常数与切割比例无关。论文的误差估计不能直接套到目前的运动切割单元上。

### 12.3 用独立体积分核对局部矩阵

取三角形顶点 $(0,0),(1,0),(0,b)$，固定三个边的方向和迹基。[核对脚本](check_hho.py)直接在三角形内部积分构造 $G$ 和体均值，边上使用四点 Gauss 积分。程序原路径通过边界径向积分恢复体矩。两条路径采用不同的多项式原点与尺度，比较前均转换到同一组边差量上。定义 $\delta=\|H_{\rm check}-H_K\|_F/\|H_K\|_F$。

| 高度 $b$ | 统一采用 $1/s_K$ 的相对差 | 核对侧改用 $1/h_F$ 的相对差 |
|---:|---:|---:|
| 1 | 5.39e-16 | 5.79e-3 |
| 1/4 | 6.77e-16 | 3.80e-2 |
| 1/16 | 8.36e-16 | 1.37e-2 |

第一列相对差处于舍入量级，第二列说明在相同几何上改变稳定化权重即可产生可测的矩阵差。差值没有随高度单调变化。这三组数据检验的是局部公式，不衡量哪种权重的流场误差更小，也没有对照论文作者的软件。

### 12.4 运动部分可以怎样表述

本项目实现了以下组合。在每个时间段内，对固定网格边的开放部分和移动壁面片分别积分。用同一组时均空间矩构造重构和稳定项，移动壁面片按空间秩保留一到两个线性迹方向。步首步末面积另行裁剪，面积增量进入单元行，壁面导数矩进入迹行。最后通过同一份共享通量回算质量收支。第 9 节给出装配，后面的实验保留逐项对照。

本次核对的论文没有直接给出这一整套实现的逐式对应。**组合是否具有方法创新性仍待验证。** 现有的约 280 倍误差比仅对应一个制造场下的两点基线。两点法与混合法使用的壁面信息量和未知量数都不同，这个数字不能量化相对已有 HHO 的进步。

优先验证以下三个可以独立回答的问题。

1. **短边权重是否可靠。** 固定网格，连续移动切线，使最小开口和最小流体面积逐级下降。分别使用边尺度、单元尺度和聚合方案，在相同自由度定义下比较局部广义特征值、条件数与通量误差。
2. **时均组装带来了什么。** 固定预测场和空间剖分，比较步首冻结、分时刻重构后积分、先积分几何矩再重构。一般有平均矩阵的逆不同于逆矩阵的平均。跨格时应先定义各时刻自由度向同一空间的映射，再比较误差与计算成本。
3. **实际压力振荡能否下降。** 从数值动量预测器生成边界数据，在相同几何、步长和容差下做同步平移与振荡圆柱对照。必须同时报告压力尖峰、单位体积残差、升阻力收敛及动量收支，才能判断应用收益。

<a id="experiments"></a>

## 13. 实验结果

在 128² 网格上，以单元中心判断圆内外时，面积绝对误差为 1.070 × 10⁻⁴。用内接多边形切割单元后，误差降至 1.022 × 10⁻⁵。面积精度来自边界离散和裁剪。离散外微积分（DEC）在这里用来组织顶点、边和面之间的关系，检查切割后相邻单元能否共用一条通量。

第一阶段的独立程序使用 AMReX 的 Geometry、BoxArray 和 BoxIterator 划分单位正方形。单进程在主机上组装全局复形。静态实验取圆内为流体，运动实验取平移多边形外部为流体。两项实验独立运行，尚未耦合为运动边界 Navier–Stokes 求解器。VWiS 的构建和求解路径均保持原样。

### 13.1 静止圆域上的两点压力投影

[几何裁剪](geometry.hpp)用半径 0.36、中心 (0.503, 0.497) 的内接正 4N 边形与每格求交。顶点按单位域内 10⁻¹¹ 的坐标间隔取整后匹配，保存原始位置。这个精度只针对当前网格范围。若有更短的边或几乎重合的顶点，需要改用稳健的几何谓词。面积分割、外周长和欧拉示性数分别检查漏格、未配对边和连通结构。

[离散算子](projection.hpp)按逆时针遍历切割单元，每条边只存一份通量。包含外边界的关联矩阵按整数逐项检查 $d_1d_0=0$。投影时外边界通量固定为零，$D$ 表示内部边到单元的有向求和。逆通量质量矩阵取对角近似 $W_{ee}=|e|/h$，分母沿用背景网格间距。由此得到

$$
D W D^T p = Dq^*,\qquad q=q^*-W D^T p.
$$

每项权重为正。对零边界通量，程序检查 $D$ 与 $D^T$ 的内积关系及投影前后的 $E=q^T W^{-1}q/2$。该能量只用于衡量本离散投影。

制造压力取 $p=x^3+y^3+xy$。在内部轴向边上，法向导数沿边线性变化，可用中点积分精确构造负梯度通量。再叠加流函数 $r^2-|x-c|^2$ 的有向端点差，边界顶点的流函数统一置零。这部分离散通量严格望远镜消去，只受浮点舍入影响。用两部分之和作预测通量，比较投影结果与流函数通量。压力参考值取背景单元中心的多项式值，部分中心落在多边形外，使用同一多项式延拓。去掉压力误差的面积加权均值后计算加权均方根。

| N | 面积绝对误差 | 压力误差 | 压力阶 | 通量误差，W⁻¹ 范数 | 通量阶 |
|---:|---:|---:|---:|---:|---:|
| 16 | 6.537e-4 | 3.140e-4 | — | 1.981e-3 | — |
| 32 | 1.635e-4 | 7.512e-5 | 2.063 | 8.300e-4 | 1.255 |
| 64 | 4.088e-5 | 1.787e-5 | 2.072 | 2.647e-4 | 1.649 |
| 128 | 1.022e-5 | 4.523e-6 | 1.982 | 1.035e-4 | 1.355 |

[静态原始数据](results/static.csv)还列出按中心分类的圆面积误差、最小流体面积占比、伴随误差、两次投影的残差和能量。128² 上把最大分盒边长从 16 改成 27，压力误差的差值小于 10⁻¹¹。此处仅检查单进程遍历顺序的影响。

#### 为什么需要再投影一次

64² 网格的最小流体面积只占整格的 2.235 × 10⁻¹⁰。首次 CG 递推残差无穷范数小于 10⁻¹⁴ 时，重算的最大净通量为 1.221 × 10⁻¹⁴，逐格除以实际面积后的最大散度达 2.893 × 10⁻⁵。两个最大值可以出现在不同单元。

程序从已存储的通量重算净流出量，按面积分摊舍入引入的总和偏差，再解一次相同的压力系统，递推残差阈值为 10⁻²³。直接从通量扣除增量，避免重新对两个接近的总压力做差。64² 上复算的最大散度降至 1.421 × 10⁻¹⁴。这里用额外一次线性求解检验误差来源，固定绝对阈值仅适用于该无量纲实验。显式输运的小单元时间步限制仍需单独处理。

### 13.2 平移固体逐格扫掠实验

[运动几何](moving.hpp)取中心 (0.38, 0.47)、外接半径 0.173 的正 32 边形，流体随固体匀速平移。对每个背景单元独立计算三项。

1. 用步首、步末交面积计算流体面积变化 $\Delta V_f$。
2. 将每条固体边扫过的平行四边形裁到单元内，按固体向外运动时流体减少的符号累加为 $S_f$。
3. 在网格边参数与时间分数构成的单位正方形内，裁剪平移固体覆盖区，得到时间平均开口比例。乘以整边长度及位移的外法向分量，求和得到一步的净流出体积 $Q$。

分别检查 $|\Delta V_f-S_f|/h^2$ 和 $|\Delta V_f+Q|/h^2$。下表取遍所有单元与时间步的最大值。最后一列保持流体速度不变，只把开口比例冻结在步首。对照项用来检测几何时间积分误差。

| 网格 | 总位移 | 步数 | 扫掠误差 | 时均开口守恒误差 | 冻结开口守恒误差 |
|---:|---|---:|---:|---:|---:|
| 32² | (0.21, 0.073) | 4 | 8.88e-16 | 1.55e-15 | 1.704 |
| 32² | (0.21, 0.073) | 8 | 1.55e-15 | 2.94e-15 | 0.788 |
| 32² | (0.21, 0.073) | 16 | 8.88e-16 | 3.16e-15 | 0.392 |
| 64² | (−0.13, 0) | 16 | 3.50e-15 | 5.88e-15 | 0.475 |

[运动原始数据](results/moving.csv)中的 transitions 统计流体面积跨越整格面积 10⁻¹² 阈值的次数。global 是全域流体面积变化的绝对值最大值。四组都发生了单元状态切换。实验使用规定速度，未在运动域求解压力，也没有检验移动壁面无滑移、动量交换或升阻力。冻结开口对照不代表 VWiS 的实际误差。

### 13.3 凸腔内三种离散的对照

第二阶段选取单位正方形内的凸多边形腔体，流体在腔内。腔体中心初值 (0.503, 0.497)，半径 0.36，边数 4N。壁面法向可相对网格任意倾斜。固定背景网格间距为 $h=1/N$。每一步都保留在该时间段内有正流体时空体积的单元，包括中途出现或消失的单元。

[20 组原始记录](results/hybrid.csv)中，fixed 和 moving 取 $\phi=x^3+y^3+xy$，时间步长为 $0.8h$，速度分别为零和 (0.71, 0.34)。每个分辨率从同一中心出发计算一个时间段。下表给出内部面通量误差 $\sqrt{\sum_e (q_e-q_e^{exact})^2 h/\bar\ell_e}/\Delta t$，其中 $\bar\ell_e$ 为时均开口长度，精确值按均匀平移速度计算。三个方案使用相同的误差范数。

| 工况 | N | 对角 | 一次重构 | 二次重构 | 二次重构通量阶 | 二次重构压力阶 |
|---|---:|---:|---:|---:|---:|---:|
| 静止 | 16 | 1.981e-3 | 7.639e-3 | 4.332e-5 | — | — |
| 静止 | 32 | 8.300e-4 | 3.096e-3 | 1.131e-5 | 1.938 | 1.982 |
| 静止 | 64 | 2.647e-4 | 1.130e-3 | 1.930e-6 | 2.551 | 1.997 |
| 静止 | 128 | 1.035e-4 | 4.045e-4 | 3.731e-7 | 2.371 | 1.999 |
| 平移 | 16 | 1.820e-3 | 7.969e-3 | 7.062e-5 | — | — |
| 平移 | 32 | 7.272e-4 | 3.016e-3 | 1.231e-5 | 2.520 | 1.991 |
| 平移 | 64 | 2.557e-4 | 1.102e-3 | 1.730e-6 | 2.832 | 1.997 |
| 平移 | 128 | 9.580e-5 | 3.973e-4 | 3.421e-7 | 2.338 | 1.999 |

压力误差取时空单元均值与制造势均值之差，扣除常数并按时均面积加权计算均方根。第一阶段用背景网格中心值作参考，两者不可直接比绝对压力误差。平移时同时加密多边形、网格与时间步，表中阶数只适用于这条加密路径。通量误差降低约 280 倍的结论限定于 128² 平移制造场。一次重构误差高于对角方案。在相同边自由度下，二次重构能表示更多法向梯度变化，但全局求解代价也需要考虑。128² 平移时混合系统有 38406 个未知量，对角系统有 6910 个，均为固定压力前的计数。

### 13.4 怎样核对运动守恒

每套混合矩阵共用一次分解求解三个右端。第一列用上面的制造势，第二、三列都仅给定均匀平移速度，分别省略和保留面积变化。对照时以真实面积变化回算守恒误差。

- 128² 平移算例的二次重构中，省略体积变化时最大局部失衡为 0.685。保留这一项后，两组正确右端的最大局部失衡为 2.87e-13。两者都除以整格面积，不能解释为除以实际切割体积的瞬时散度。
- reverse 在 24² 网格上先正向两步再反向两步，每步 1/16，采用 $\phi=x^2+y^2+xy$，检验单步位移超过一格及方向切换。四次压力误差均低于 5e-16，通量误差低于 6e-15。每步重新给定预测场，只传递几何位置。
- CSV 中 patch 为局部多项式一致性缺陷，linear 为含固定压力行的代数残差，jump 为内边两侧恢复通量的最大差值。gcl、uniform_change、balance、omitted 分别记录均匀平移几何残差、均匀场投影引入的最大通量变化、正确右端的最大局部失衡和对照组失衡，均按整格面积归一化。静止 64² 出现极小切割单元，二次局部一致性缺陷达到 8.58e-10，不能据全局误差推断所有局部矩阵都条件良好。

算例只覆盖凸多边形腔内的平移与静止。导数矩由已知制造场积分，尚未从离散动量预测器重建。没有测试外绕流、黏性无滑移、压力载荷、时间累积误差或任意非正交背景网格。下一项检验应在同一几何上用数值预测速度恢复壁面矩，保留本表作对照。

<a id="reproduce"></a>

## 14. 复现

### 14.1 基线与几何程序

本地使用 GCC 13.3、CMake 3.28.3、AMReX 26.04，二维 CPU 双精度，关闭 MPI。以下命令从本目录执行，构建和新结果均放在临时目录。

```bash
set -eu
work=$(mktemp -d)
git clone --depth 1 --branch 26.04 https://github.com/AMReX-Codes/amrex.git "$work/amrex"
test "$(git -C "$work/amrex" rev-parse HEAD)" = 9219ba416b7ba2073dd1b12bf19fdce27391f17b
cmake -S "$work/amrex" -B "$work/lib" -DCMAKE_INSTALL_PREFIX="$work/prefix" \
  -DAMReX_SPACEDIM=2 -DAMReX_MPI=OFF -DAMReX_AMRLEVEL=OFF \
  -DAMReX_LINEAR_SOLVERS=OFF -DAMReX_PARTICLES=OFF \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG"
cmake --build "$work/lib" --target install -j4
cmake -S . -B "$work/build" -DCMAKE_PREFIX_PATH="$work/prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build"
ctest --test-dir "$work/build" --output-on-failure
script="$PWD/reproduce.py"
(cd "$work" && python3 "$script" "$work/build/dec2d")
echo "$work"
```

基线复现脚本检查输出完整性、有限值及三组误差是否随加密递减。单进程 CPU 原型通过了 GCC 未定义行为检查。未验证 MPI、GPU、三维、非凸物体、旋转或变形。

### 14.2 混合投影与文献公式核对

沿用上一节的 AMReX 安装和同一终端中的 work 临时目录，在本目录执行。实测为 Python 3.10.20，单进程 CPU。CTest 默认保留原两项测试，打开选项后增加混合投影短测。完整脚本输出压力、通量和对角通量的相邻阶数，指定输出文件后另存全部记录。

```bash
uv --no-cache venv --python 3.10 "$work/py"
py="$work/py/bin/python"
uv --no-cache pip install --python "$py" -r requirements.txt
cmake -S . -B "$work/build" -DDEC_HYBRID_TESTS=ON -DPython3_EXECUTABLE="$py"
cmake --build "$work/build"
ctest --test-dir "$work/build" --output-on-failure
OPENBLAS_NUM_THREADS=1 "$py" -B check_hho.py
OPENBLAS_NUM_THREADS=1 "$py" -B verify_hybrid.py "$work/build/slab" --full --output "$work/hybrid.csv"
```

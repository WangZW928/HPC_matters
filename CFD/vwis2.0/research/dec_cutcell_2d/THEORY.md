# 从不可压缩约束到切割单元上的高阶压力投影

一个网格内的流体面积从 $0.7h^2$ 减到 $0.5h^2$。如果壁面不透水，流体密度不变，这一步应当有 $0.2h^2$ 的流体净流出。若求解器坚持把网格边上的净流出量压到零，即使线性系统残差很小，也会留下 $0.2h^2$ 的质量平衡误差（按单位密度、单位厚度计）。

这个例子给出了两个需要分别解决的问题。壁面移动多少，决定流体应当净流出多少。至于从哪条边流出、各流出多少，还取决于预测速度、边的几何和压力梯度。这篇笔记从两条物理约束推导到 [AMReX 几何程序](slab.cpp)和 [Python 混合投影程序](hybrid.py)实际装配的矩阵。

**阅读顺序**　前四节推导守恒条件和两点压力投影。第五至八节推导非正交切割单元的局部算子。第九至十一节把局部方程装配起来，再用制造解检查。实验数据见[第一阶段基线](README.md)和[第二阶段对照](HYBRID.md)。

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

[制造解代码](hybrid.py#L162)令 $\mathbf u^*=\mathbf U-\nabla\phi$，目标速度为常量 $\mathbf U$。第二阶段报告中称为压力的多项式 $p$ 对应这里的 $\phi$。程序求出的单元未知量对应 $\lambda$ 的均值，比较时再除以 $\Delta t$。因此报告中的压力误差衡量修正势的精度，不能直接当作以 Pa 为单位的壁面压力误差。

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

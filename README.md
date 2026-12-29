# HPC_matters

这里收录计算流体力学、机器学习和论文相关的数值计算项目。主线项目 [AVWiS](CFD/vwis2.0/README.md) 将 VWiS 的三维不可压缩流求解器移植到 AMReX，支持 CPU、MPI 和 CUDA。

[首次编译与运行](CFD/vwis2.0/amrex_port/README.md#构建与首次运行) · [参数索引](CFD/vwis2.0/amrex_port/PARAMETERS.md) · [求解器与算例](CFD/vwis2.0/README.md) · [计算结果](CFD/vwis2.0/_Docs/07_算例与计算结果.md) · [编译与运行](CFD/vwis2.0/_Docs/04_编译与运行.md) · [开发手册](CFD/vwis2.0/_Docs/README.md)

[![平板湍流通道下半部，正 Q 等值面的颜色表示流向涡量的符号。点击查看同一时刻的旋转视图。](CFD/vwis2.0/_Docs/figures/full512/fields/vortices.png)](CFD/vwis2.0/_Docs/figures/full512/motion/orbit.gif)

*平板通道大涡模拟（LES），512 × 96 × 288 个单元。图中为第 192,000 步的局部涡结构，蓝、橙分别表示负、正流向涡量。点击图片可旋转观察同一个瞬时场。*

[近壁条带随时间演化](CFD/vwis2.0/_Docs/figures/full512/motion/near.gif) · [沿壁法向扫描](CFD/vwis2.0/_Docs/figures/full512/motion/scan.gif) · [与 DNS 的统计对照](CFD/vwis2.0/_Docs/06_湍流通道与DNS验证.md#与-dns-同尺寸的周期域)

## 计算流体力学

| 研究问题 | 入口 |
| --- | --- |
| 一般非正交网格上如何推进动量、约束散度并恢复压力？ | [曲线网格与求解流程](CFD/vwis2.0/_Docs/02_数据流与求解流程.md#一般非正交网格的联合时间步) |
| 加密网格后，通道流的均速、脉动与参考数据相差多少？ | [六条轨迹的结果与适用范围](CFD/vwis2.0/_Docs/07_算例与计算结果.md#湍流通道与-dns) |
| 从一张 GPU 扩展到八张，能否换卡续算，耗时如何变化？ | [多卡重启](CFD/vwis2.0/_Docs/06_湍流通道与DNS验证.md#多卡与跨节点续算) · [A100 强弱扩展](CFD/vwis2.0/_Docs/05_可移植性与GPU优化分析.md#多卡强弱扩展) |

## 其他目录

- [Diffusion MNIST](Machine%20Learning/Diffusion_MNIST/) 收录扩散模型实验、Notebook 和模型文件。
- [Covector Fluids](paper_codes/CovectorFluids_code/README.md) 与 [示例实现](paper_codes/example_implementations/) 收录论文相关代码，构建和使用方式见各自目录。

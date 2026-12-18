# VWiS 2.0 与 AMReX 移植版

在 [amrex_port](amrex_port/) 开发，在 [vwis2.0](vwis2.0/) 核对原 PETSc 离散。两个目录的时间推进、边界条件和文件格式需要按算例逐项对照。

| 目的 | 入口 |
| --- | --- |
| 选择程序、构建或重启 | [AVWiS 使用说明](amrex_port/README.md) |
| 从物理量查找实现 | [模块对照](_Docs/01_模块详解.md)与[算法](_Docs/03_关键算法.md) |
| 查移植范围、验证和待办 | [开发手册](_Docs/README.md)与[任务清单](_Docs/AMReX移植任务清单.md) |
| 查找测试或复演原程序 | [回归索引](amrex_port/tests/README.md) |
| 配置或续算 full512 | [算例输入和运行说明](amrex_port/cases/full512/)、[多卡验证](_Docs/06_湍流通道与DNS验证.md#多卡与跨节点续算)、[强弱扩展](_Docs/05_可移植性与GPU优化分析.md#多卡强弱扩展) |
| 查看已有计算 | [算例](run_cases/)、[湍流通道与 DNS](_Docs/06_湍流通道与DNS验证.md)、[full512 图集](_Docs/figures/full512/README.md) |

[papers](papers/) 存放参考文献，[_History](_History/README.md) 存放早期设计与阶段记录。历史文档中的路径和验证结果对应当时的版本。

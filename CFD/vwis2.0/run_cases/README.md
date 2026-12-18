# 可直接查阅的算例数据

[求解器](../README.md) · [算例与计算结果](../_Docs/07_算例与计算结果.md) · [回归索引](../amrex_port/tests/README.md)

这里保存两组小算例的数值输出及对应图片。可直接查看 `raw/` 并根据 `raw/figure_manifest.json` 追溯数据处理过程。图片的 PNG 和 SVG 版本位于各自的 `figures/`。

| 算例 | 数据与问题 | 适用范围 |
| --- | --- | --- |
| [顶盖驱动方腔](lid_driven_cavity/README.md) | [终态流场](lid_driven_cavity/raw/final_field.csv)、[逐步诊断](lid_driven_cavity/raw/history.csv)。移动壁如何带动腔内回流？ | 单网格边界与投影检查 |
| [正交拉伸网格上的 Poiseuille 流](mapped_channel_reference/README.md) | [三档剖面和误差](mapped_channel_reference/raw/)。速度、流量与壁面剪应力各收敛多快？ | 解析解与网格加密 |

大规模湍流通道的[输入和重启示例](../amrex_port/cases/full512/README.md)、[图集](../_Docs/figures/full512/README.md)及[统计摘要](../_Docs/figures/full512/profiles/channel-summary.csv)分别管理。计算目录中的原始检查点和逐时数据不随仓库分发。

重新计算请在远程计算节点的独立目录中进行。两篇算例说明均给出当前参数名和输出位置。既有结果目录保留当时的文件格式，直接运行历史脚本可能覆盖它们。

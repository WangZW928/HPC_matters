# full512 平板湍流通道

[inputs](inputs) 定义交错网格通道的算例。周期方向为 x 和 z，y 方向有两面无滑移壁。驱动读入参数后调用 [MAC 算子](../../src/channel/mac/)，相同程序也可运行其他尺寸。目录只存输入和说明。已有流场、采样记录和生成的图像分别由运行目录和[图集](../../../_Docs/figures/full512/README.md)管理。

| 项目 | 设置 |
| --- | --- |
| 网格 | 512 × 96 × 288，长度为 8π × 2 × 3π，壁法向拉伸 1.8 |
| 驱动与闭合 | 驱动摩擦 Reynolds 数 182.088，Smagorinsky 系数 0.1，扰动种子 42 |
| 时钟 | 步长 0.0003125，步数 192000，终止时间 60 |
| 统计 | 第 64000 步建立统计起点，此后每 160 步采样，每 3200 步保存检查点 |

## 在计算节点短跑

先按[构建指南](../../../_Docs/04_编译与运行.md)准备三维双精度 MPI + CUDA 可执行文件。下例假设一个分配中有四张卡，所有进程可读写同一运行目录。`AVWIS_SOURCE` 指向 `amrex_port`，`AVWIS_BUILD` 为构建目录，`AVWIS_WORK` 为已存在的持久化运行目录，三者都用绝对路径。示例在独立目录推进 32 步。直接运行原始输入会推进到第 192000 步。

~~~bash
set -eu
exe="${AVWIS_BUILD:?}/avwis_turbulent_channel"
input="${AVWIS_SOURCE:?}/cases/full512/inputs"
out=$(mktemp -d "${AVWIS_WORK:?}/full512.XXXXXXXX")
(
  cd "$out"
  mpirun -np 4 "$exe" "$input" steps=32 > first.log 2>&1
)
~~~

日志每个进程应各有一个 `cuda_uuid`，互不重复，按顺序覆盖所有 y 层。`run.json` 中应有 `guard_passed=true`、`mpi_ranks=4` 和 `channel_gpus=4`。短跑尚未进入统计窗口，`samples.jsonl` 为空是预期行为。

## 换卡数续算

以下在两张卡上从第 32 步继续到第 64 步。跨作业时先恢复上面的 `exe` 和 `out` 绝对路径。读端从 `flow.chk` 恢复网格、物理参数和统计时钟。新报告的 `run_id` 应保持不变，`start_step` 应为 32。保留上段文件，输出写入新目录。

~~~bash
next=$(mktemp -d "${AVWIS_WORK:?}/continued.XXXXXXXX")
(
  cd "$next"
  mpirun -np 2 "$exe" restart="$out/flow.chk" steps=64 \
    report=run.json samples=samples.jsonl checkpoint=flow.chk > restart.log 2>&1
)
~~~

`steps` 为绝对终点。直接读入更晚的正式检查点时，终点须不小于检查点步数。正式统计应保留每段报告和样本，并按时间顺序合并。检查点包含尚未完成的动量积分，历史样本保存在单独的 JSONL 文件里。

- [分布式配置与重启验收](../../../_Docs/06_湍流通道与DNS验证.md#多卡与跨节点续算)说明跨节点启动、可选通信路径和统计对照。
- [强弱扩展](../../../_Docs/05_可移植性与GPU优化分析.md#多卡强弱扩展)使用独立短算例，固定计时区间并关闭采样和输出检查点。

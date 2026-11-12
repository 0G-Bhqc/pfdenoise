# 曲率自适应开发矩阵 025

本次是开发集的机制比较。`design.json` 在执行前写入，种子 0 已用于先前代表格，固定正则用种子 0 选取，种子 1 和 2 用于本轮开发复核。四类解析几何均已用于开发。结果适用范围限于此矩阵。

每种几何、噪声和种子由同一带噪点集生成输入，共 24 个输入。IPOL 适配器以 8 位有效数字写出 XYZ，传给外部程序的坐标经过文本舍入。根据带噪点集哈希重建的 24 份输入，最大单坐标舍入误差为 5.0×10⁻⁸，文本文件摘要见 `ipol_input_precision.json`。七种方法分别是 none、固定平面、三档固定二次正则、局部选择正则和 IPOL，合计 168 格。所有格成功，IPOL 均输出 10,000 点。输出结果和预注册、代码、外部程序的 SHA-256 记录在 `run/manifest.json`、`summary.json` 和逐格文件中。`source_snapshot.zip` 保存实验时的包源码、执行脚本、汇总脚本、设计文件及 MIT 许可。IPOL GPL 程序独立保存在本地 third_party，未放进该压缩包。

预定规则用种子 0 的 8 格选择一个固定正则。0.001、0.1 和 10 的平均 P2S/none 分别为 0.56848、0.55137 和 0.53909，选择 10。种子 1 和 2 的 16 格中，自适应与该固定对照的平均 P2S/none 分别为 0.52210 和 0.53006，满足总体方向条件。

| 预定开发护栏 | 自适应平均相对退化 | 上限 | 结果 |
|---|---:|---:|---|
| 平面相对固定平面 | 9.54% | 2% | 未通过 |
| 球面相对固定正则 0.001 | 11.65% | 2% | 未通过 |
| 环面相对固定正则 0.001 | 11.11% | 2% | 未通过 |

三项护栏均未通过。按执行前规则，这一轮停止扩展局部选择机制，不进入多层歧义模块。固定二次系列仍可作为实验对照。这里的“开发护栏”是这份开发设计的选择条件，不是 exp-pfdenoise-023 的独立确认结果。

四种几何各选择一个输入，分别复跑 adaptive 和 IPOL，共 8 格，输入哈希与输出哈希逐项相同，P2S 差异为 0。记录见 `replay_checks.json`。复跑在同一机器和当前环境完成。

10,000 点时，adaptive 的单格耗时中位数约 2.695 秒，固定正则 10 约 0.729 秒，IPOL 约 0.147 秒。机器同时有少量测试负载。时间为本次端到端调用观测，不能当作受控硬件或跨平台基准。记录的进程峰值 RSS 在 macOS 上约 151 MiB，不包含 IPOL 子进程峰值。CGAL Jet 未运行，因此外部强基线比较仍不完整。

代表格的重复计时写在 `../dev-adaptive-pilot-024/timing_repeat.json`。该重复结束后对 `adaptive_quadric.py` 做过一次 `k` 类型校验收紧，故重复记录中的源码哈希与矩阵源码哈希不同。在本次矩阵使用的 `k=48` 下，该修改不改变数值计算。矩阵的源码快照与哈希经单独核对。

运行与汇总入口如下。新的输出目录可以重跑矩阵，已有输出目录只能在设计、源码、依赖和 IPOL 程序哈希均匹配时用 `--resume` 恢复。

```bash
uv run --with scipy python scripts/run_adaptive_development.py \
  --design experiments/dev-adaptive-matrix-025/design.json \
  --out experiments/dev-adaptive-matrix-025/replay
uv run --with scipy python scripts/summarize_adaptive_development.py \
  --design experiments/dev-adaptive-matrix-025/design.json \
  --run experiments/dev-adaptive-matrix-025/replay \
  --summary experiments/dev-adaptive-matrix-025/replay_summary.json \
  --source-snapshot experiments/dev-adaptive-matrix-025/replay_source.zip
```

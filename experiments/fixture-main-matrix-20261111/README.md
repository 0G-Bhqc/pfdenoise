# 主协议矩阵执行夹具

这是使用解析球面和小点数的工程夹具，用于检查四格矩阵、v2 结果与 FieldMate 严格绑定。它不属于 023 独立确认，也不支持任何算子性能结论。

`prereg.json` 执行前固定，两档噪声、两个种子、64 点，求解器为 `none` 和 `fixed_plane`。其中的 2026-01-01 创建时间是夹具构造的固定值，不是当日完成预注册的证据。`run` 保存协议快照、源码与依赖摘要、逐格结果及 FieldMate 判定、完整汇总。四格均由带噪坐标估计法向，`binding=matched`、`status=ok`。核验时 FieldMate 的 `fieldmate/exp/verify.py` SHA-256 为 `b4123ed09acd05c1e2f7809b9b61f36b5025d1cdd2b8c821071fd293a2ec3ec1`，FieldMate 工作树含未提交改动。结果中的运行路径是原临时目录；归档中的 `run/prereg.snapshot.json` 与原文件字节一致，核验使用该快照。

自动化测试在第二格前模拟中断，恢复后与独立完整运行逐格比较非计时指标；另覆盖失败归档与重试、历史编号和未注册工况的拒绝。实际命令行夹具为一次完整执行，并已对归档快照与四格结果再次严格核验。旧矩阵的快照、结果完整性检查和恢复逻辑用于主协议矩阵。这次 `run` 的 manifest 未绑定 FieldMate 源码、外部可执行程序或独立对象证据；结果来自当时工作树。更改源码或依赖后不能用 `--resume` 接续原运行。

在 pfdenoise 仓库根目录执行，可重跑至新目录：

```sh
python -m pfdenoise matrix \
  --prereg experiments/fixture-main-matrix-20261111/prereg.json \
  --out /tmp/pfd-main-matrix-replay --fieldmate ../fieldmate
```

023 使用另一份预注册和对象清单，其网格输入、来源证据绑定与确认执行器尚未接入，公开确认入口仍拒绝。

## 外部身份绑定复验

后续在相同夹具上使用新的矩阵执行器运行，归档为 `identity-run`。manifest 记录 FieldMate 项目源码及包内资源、`pyproject.toml` 和 `uv.lock` 的摘要，四格严格核验均为 matched。该运行未选择 IPOL，所以没有 IPOL 二进制项。自动化测试另以临时替身验证 FieldMate 文件在恢复前或核验中变化、以及 IPOL 二进制在恢复前变化时会停止。FieldMate 被调用时从所选项目目录导入。旧的 `run` 保留当时未绑定外部身份的 manifest，不可与新 manifest 混用恢复。

此绑定覆盖记录的源码和文件内容。它不固定 FieldMate 的实际 Python 解释器、动态库或系统环境，也不证明可执行文件的来源及构建过程。自定义核验回调不通过 FieldMate 项目参数传入，其身份不由这项机制绑定。

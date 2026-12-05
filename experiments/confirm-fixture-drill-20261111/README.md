# 023 替代矩阵开发验证

2026-11-11 使用 Stanford 钻头开发网格，固定 [设计](design.json) 执行三格。输入网格及获取方式见 [距离验证说明](../mesh-distance-validation-20261110/README.md)。钻头是开发对象，已排除在 023 独立对象名单之外。此测试以较小开发矩阵验证执行链，不构成 023 正式运行或统计结论。

```bash
uv run --extra dev python scripts/run_confirm_fixture.py \
  --design experiments/confirm-fixture-drill-20261111/design.json \
  --mesh /tmp/pfd-v4-drill/drill/reconstruction/drill_shaft_zip.ply \
  --out NEW_OUTPUT_DIRECTORY
```

恢复时向相同命令增加 `--resume`。实际运行的 [manifest](run/manifest.json)、[汇总](run/summary.json) 和逐格结果、完成标记保存在 `run/cells`。恢复后逐格结果文件 SHA-256 均保持一致，三个工况均完成。结果包含主距离、平面距离和按原始点下标计算的薄双层跨层率。

另将三格结果输入仅用于开发的缩减统计配置（一个对象、一档噪声、一个种子），检查统计接口兼容及缺格拒绝。该配置的主距离相对改善为 35.08%，平面相对固定平面退化为 80.67%，薄双层跨层率增幅为 0.4615。平面和薄双层护栏均未通过。这些值只描述这一组开发条件。

正式 023 入口继续等待独立对象审核、注册条件冻结、距离证据绑定、正式执行与外部基线准备。

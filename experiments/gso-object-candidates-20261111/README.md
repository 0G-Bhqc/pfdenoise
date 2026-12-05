# Google Scanned Objects 候选台账

2026-11-11 按提供方标题预选 20 个不同名称的物体，随后从 GoogleResearch 的 Gazebo Fuel 版本 1 下载原始 OBJ 和逐对象元数据。这里保存的 20 份网格合计约 32 MiB。选择发生在读取网格之前，本轮未对这些候选运行去噪；现有项目记录中未发现这些对象名称或来源编号，仍需审核可能的别名与重复扫描。

来源为 Google LLC 的 [Google Scanned Objects 数据集](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)，以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布。每个 OBJ 包含 Google LLC 版权和许可说明，每个目录内的 `provider-metadata.json` 保留来源端返回的对象名称、所有者、版本及许可信息。逐对象下载地址、文件与元数据 SHA-256、顶点和面数量见 [candidates.json](candidates.json)。20 个对象名称和文件摘要均不同。

使用 [audit_gso_candidates.py](../../scripts/audit_gso_candidates.py) 对校验过摘要的原始字节快照检查三角面和边出现次数，结果见 [geometry-audit.json](geometry-audit.json)。20 个文件均可按项目 OBJ 解析器读取。没有边只出现一次或超过两次；这项计数本身不能证明流形性、曲面平滑或单层。3 个文件各含两个精确零面积三角面，分别是 Utana 瓷碗、Threshold 茶壶和 Sushi Mat。同一脚本复跑的报告逐项一致。

**这些是候选数据。** 名称和摘要去重不证明对应不同物理对象，图像、供应方条目、相似物品及可能的多个重建版本还需逐项核对。样品是否符合 023 的平滑单层总体、零面积面如何处理、许可和独立性证据是否充分也需审核。未经处理和人工复核的候选不能填入确认协议；若后续采用某个候选，冻结并记录其原始字节、预处理规则及产物摘要，再在执行时重新核验。Stanford 钻头及其其他版本仍排除在独立确认之外。

复现拓扑检查，在仓库根目录运行，输出使用新路径：

```sh
python scripts/audit_gso_candidates.py \
  --candidates experiments/gso-object-candidates-20261111/candidates.json \
  --out /tmp/pfd-gso-audit-rerun.json
```

来源采集脚本为 [collect_gso_candidates.py](../../scripts/collect_gso_candidates.py)。其对象名单固定在脚本中，要求提供方对象版本和许可字段符合预期，并记录失败；重复下载产生的元数据时间字段可能改变，因此应分别核验每份原始文件摘要。没有执行去噪、参数搜索或确认统计。

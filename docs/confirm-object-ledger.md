# 023 对象台账的机械预检

确认仍处于阻断状态。`confirm` 不运行实验；即便满足 20 项并将 `mesh_distance_verified` 改为真，公开确认判定也会拒绝，因为来源、独立性及网格验证附件尚未完成内容绑定。内部 `_judge_statistics` 仅用于合成结果的统计测试，其输出不是确认结果。

可以使用 `python -m pfdenoise confirm --prereg PATH --object-ledger PATH` 对未来对象台账做机械预检。格式为 JSON，顶层 `schema` 固定为 `pfdenoise.confirm.objects/1`，`objects` 为数组，每项需要以下字符串：

- `id`：与协议主名单一一对应的对象编号。
- `identity`：物理对象的规范身份。同一对象的不同扫描、文件、网格和重建版本应使用同一身份。
- `source_url`：数据来源的 HTTPS 地址。
- `license_name`、`license_url`：许可名称及其 HTTPS 证明地址。
- `path`：相对台账所在目录的实际对象文件路径。
- `sha256`：文件内容的小写 SHA-256。

预检对照协议对象编号，拒绝编号、规范身份或摘要重复，检查文件是否存在、路径是否解析到台账目录内，以及实际摘要是否一致；也拒绝已知开发对象 Stanford 钻头 `stanford:drill`、Stanford Bunny `stanford:bunny`、Google Scanned Objects 鞋 `gso:adizero_5tool_25` 及其已使用的网格摘要。不同别名和不同重建文件不能靠这两项自动穷尽，仍须人工核对。台账字段和链接的存在不证明来源真实、许可适用或对象独立；预检也不验证几何内容、预处理或测量附件。文件在预检后仍可能变化，执行器必须在实际读取时重新核对并绑定内容。

**机械预检通过不放行确认。** 后续需要冻结完整来源和去重证据、审查许可与物理身份，并将测量验证报告同实际源码、数据及协议内容绑定，完成这些工作后才能设计解除阻断的条件。

## 测量附件的内容绑定

`confirm` 接受 `--measurement-manifest PATH`，该选项需同时提供 `--object-ledger`。清单使用 JSON 格式，报告路径相对于清单目录，须指向该目录中的普通文件。

```json
{
  "schema": "pfdenoise.confirm.measurement/1",
  "backend": "tree",
  "protocol_sha256": "<预注册文件 SHA-256>",
  "ledger_sha256": "<对象台账 SHA-256>",
  "distance_source_sha256": "<当前 mesh_distance.py SHA-256>",
  "environment": {"python": "<版本>", "numpy": "<版本>", "scipy": null},
  "reports": [{"path": "validation.json", "sha256": "<报告 SHA-256>"}]
}
```

`scipy` 填当前版本字符串，未安装时填 null。机械检查核对各文件字节、相对路径、重复报告及运行环境，结果不会解析报告是否证明数值正确，也不会核验对象许可或独立性。报告应由实际验证生成并另行审核。清单通过后公开确认命令仍拒绝执行，运行器在读取输入时仍需重新核对。

## 工况展开与只读预检

`python -m pfdenoise confirm-plan --prereg PATH` 输出 JSON 工况列表、方法执行次数和当前拒绝原因，可选传入 `--object-ledger` 与 `--measurement-manifest` 执行上述机械检查。命令只读取文件，当前确认锁未放行时退出码为 2。原协议对象名单为空，因此当前只展开 24 个护栏格和 60 次护栏方法执行。若正式名单恰好有 20 个对象，将额外展开 240 个主条件格和 480 次主方法执行，总计 264 格、540 次方法执行。报告不包含外部基线运行次数。

预检会在对象台账和测量清单检查前后比较文件字节。任一附件在预检期间被修改或移除，计划会保留阻断原因，避免把一次检查前的摘要匹配误认为稳定的证据绑定。

名单中的对象、附件和执行清单须在运行前完成审核和冻结。展开后的工况仍受确认锁约束。

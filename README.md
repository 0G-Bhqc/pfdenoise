# pfdenoise

**用显式噪声模型和物理先验，对点云 / 网格去噪方法做可复现的比较。**

pfdenoise 提供零训练、NumPy 核心的经典基线与相场求解器，以及带噪坐标驱动的评测协议。主协议只把带噪观测交给求解器，用解析真值距离评分；噪声假设、分辨率下限、配置摘要与结果一起保存。

[运行主协议](#五分钟主协议) · [命令范围](#当前与遗留命令) · [评测指标](#协议输出什么) · [证据](#证据与成熟度) · [实验算子](#实验算子固定二次拟合) · [贡献](#贡献)

[![CI](https://github.com/0G-Bhqc/pfdenoise/actions/workflows/ci.yml/badge.svg)](https://github.com/0G-Bhqc/pfdenoise/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Core: NumPy](https://img.shields.io/badge/Core-NumPy-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![合成球面点云在固定二次拟合去噪前后的对比](docs/images/quadric-sphere.png)

*图示为实验算子的本地演示，不是主协议结果；独立网格确认尚未完成。*

## 五分钟主协议

需要 Python 3.10+。核心运行只依赖 NumPy，不联网、不训练：

```bash
git clone https://github.com/0G-Bhqc/pfdenoise.git
cd pfdenoise
python -m pip install -e .
python -B -m pfdenoise protocol \
  --shape sphere -n 200 --dense 1 \
  --solvers none \
  --json ../pfdenoise-protocol.json
```

命令打印指标表并写入 JSON。关键字段：

```text
schema:       pfdenoise.fieldmate.results/2
protocol:     pfdenoise.main/1
experiment_id: exp-pfdenoise-007
rows:          每个 solver 的 CD / P2S / P2M / HD / 法向误差 / 漂移等
config:       噪声、种子、点数、求解器与 config_sha256
```

更完整的默认运行使用 `n=2000`、`dense=4`，并比较 `none`、`plane` 与 `xyz_bilateral`：

```bash
python -m pfdenoise protocol --json ../pfdenoise-protocol.json
```

`none` 是必须保留的恒等基线。`xyz_bilateral` 是库内双边滤波，法向由输入坐标估计；本机未接通 CGAL Jet 或 IPOL 时，它**不能替代**这些外部强基线。

## 当前与遗留命令

| 命令 | 用途 | 状态 |
|---|---|---|
| `python -m pfdenoise protocol ...` | 带噪坐标 → 求解器 → 解析距离评分 | **当前主协议** |
| `python -m pfdenoise run ...` | 有标签合成基准并输出 Markdown 表 | 遗留基准接口 |
| `python -m pfdenoise n2n ...` | 两次独立观测的一致性演示 | 辅助协议，不是质量真值 |
| `python -m pfdenoise bv ...` | 多次观测的偏差—方差分解 | 辅助分析 |
| `python -m pfdenoise denoise ...` | 对输入点云文件去噪并导出 | 文件工作流 |

真实点云文件示例：

```bash
python -m pfdenoise denoise -i scan.ply -o scan_denoised.ply --solver pf_ac_conserved
```

## 协议输出什么

主协议把**测量路径与候选算子确认**分开：单次运行检查指标和记录链路，不等于一个求解器已经通过独立确认。

| 指标 | 含义 / 限制 |
|---|---|
| `chamfer`（CD） | 无符号点到点距离的对称聚合 |
| `p2s` / `p2s_p95` | 到解析曲面的无符号距离与高分位 |
| `p2c` / `p2m` | 到密集采样点云的距离代理，不是点到三角形 |
| `hausdorff`（HD） | 距离分布的极端值 |
| `normal_err` | 法向误差；主协议使用估计法向 |
| `radius_drift` / `volume_drift` | 尺度与体积代理，解释依赖形状假设 |
| `res_floor` / `config_sha256` | 分辨率与配置可追溯性 |

噪声模型显式声明统计假设。`Gaussian` 满足独立、零均值、各向同性假设；`Protrusion`、`Outlier`、`Aniso` 与 `Density` 分别涉及有偏、重尾、空间相关或丢点，不能直接套用要求零均值独立噪声的 N2N 理论。

## 求解器

- **经典基线**：`none`、`laplacian`、`bilateral`、`plane`、`xyz_bilateral`。
- **相场族**：`pf_ac`、`pf_ac_fidelity`、`pf_ac_barrier`、`pf_ac_conserved`、`pf_ac_aniso`、`pf_ac_convex`、`pf_ac_convex_adaptive`、`cahn_hilliard`。

相场方法在体素化分辨率、时间步量级与保真项之间有权衡；不能只看单一 CD 排名。

## 证据与成熟度

| 能力 | 状态 | 范围 |
|---|---|---|
| 主协议测量链路 | 已验证 | 带噪坐标输入、解析评分、schema v2 结果 |
| 经典与相场求解器 | 已验证 | 合成形状与单元测试 |
| 有标签遗留基准 | 已验证 | 用于历史回归与负结果分析 |
| N2N / 偏差—方差协议 | 已实现 | 辅助信号，不替代真值指标 |
| CGAL Jet / IPOL 外部基线 | **未接通** | 需要可选外部可执行程序 |
| 固定二次拟合算子 | **实验性** | 独立网格确认未完成 |

2026-12-26 本地 Windows / Python 3.12 运行：**273 passed、24 skipped**。跳过项主要来自 Windows 缺失的 `fcntl`、POSIX 路径差异与符号链接权限；该结果只覆盖当次工作树和环境。

### 两个重要负结果

1. **在遗留 `bumpy` 基准的 6000 点设置下，相场方法的 CD 不如经典滤波。** 体素化精度受 `res_floor = h/2` 限制，比较时必须同时报告分辨率。
2. **N2N 一致性会单调奖励恒等变换。** “什么都不做”可能得到最低的一致性误差，因此它不是独立质量指标，必须配合恒等基线、效应量或有标签指标。

完整实验条件见 [复现说明](docs/REPRODUCE_LOOP.md)。

## 边界与非声明

- **合成真值不是真实扫描验证。** 内置形状用于自包含、精确评分；真实点云需要独立数据与标定。
- **P2M 是密集点云代理。** 绝对数值不应写成真实点到三角形距离。
- **半径漂移不是所有曲面上的真体积。** 非星形或复杂拓扑需要额外测量。
- **NumPy 核心偏慢。** 大规模数据需要优化或 GPU 后端。
- **N2N 一致性不是质量保证。** 两次观测可能停在同一个错误解。
- 主协议通过只说明测量路径可运行，不意味着新算子已获独立确认。

## 实验算子：固定二次拟合

`denoise_xyz` 接收有限的 `(N, 3)` 坐标，保留点数、点序与输入坐标系，使用局部二次曲面拟合，不需要真值法向或预训练模型：

```python
import numpy as np
from pfdenoise import denoise_xyz

points = np.loadtxt("input.xyz")[:, :3]
clean, info = denoise_xyz(
    points, block_size=1024, return_info=True, diagnostics="basic"
)
np.savetxt("output.xyz", clean)
```

文件入口：

```bash
python -m pfdenoise denoise -i input.xyz -o output.xyz --solver fixed_quadric
```

该算子仍是**实验实现**：现有开发结果显示球面与环面有收益，平面上弱于局部平面拟合；薄双层可能跨层，无噪声且采样密度突变时也可能移动点。独立网格确认尚未完成，详见[确认台账](docs/confirm-object-ledger.md)。

## 贡献

当前需要的方向：

- 真实扫描数据 loader 与法向标定；
- 真正的点到三角形 P2M；
- GPU / JAX 后端；
- 多次独立观测与异方差噪声协议；
- 固定二次算子的独立确认实验。

新增 solver、修改指标或确认协议前，请先开 Issue。核心应保持 NumPy-only，外部依赖与权利单独声明。

```bash
python -m pip install '.[dev]'
python -m pytest -q -p no:cacheprovider
ruff check .
```

文档：[复现说明](docs/REPRODUCE_LOOP.md) · [确认台账](docs/confirm-object-ledger.md) · [CONTRIBUTING.md](CONTRIBUTING.md)

问题与建议：[GitHub Issues](https://github.com/0G-Bhqc/pfdenoise/issues) · 安全：[SECURITY.md](SECURITY.md) · 行为准则：[CODE_OF_CONDUCT.md](.github/CODE_OF_CONDUCT.md)

## 引用

```bibtex
@software{pfdenoise2026,
  author = {0G-Bhqc},
  title = {pfdenoise: Physics-Prior Point-Cloud Denoising Benchmark},
  year = {2026},
  url = {https://github.com/0G-Bhqc/pfdenoise}
}
```

使用其基准或协议时，也请引用对应方法与原始 Noise2Noise 工作；本包是评测基础设施，不替代被评测的方法。

## License 与第三方资产

本项目代码采用 [MIT License](LICENSE)。

- 仓库包含 **21 个 Google Scanned Objects 网格，共 34.6 MB，CC-BY 4.0**；出处见 [candidates.json](experiments/gso-object-candidates-20261111/candidates.json) 与各对象的 `provider-metadata.json`。
- 本地可选 IPOL bilateral filter 依赖为 **GPL-3.0-or-later**；`third_party/` 不随 pfdenoise 发行，MIT 不覆盖该外部依赖。
- 请不要在公开 Issue 中提交私有数据、凭据或未经许可的第三方资产。

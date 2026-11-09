# FieldMate + pfdenoise 最小复现闭环

预注册写在跑实验之前。pfdenoise 按固定种子跑基准并写出结果 JSON。FieldMate 读这份文件给出 supported / refuted / inconclusive。不要手改结果文件。判定不是科学结论已被证明。

## 环境

需要 Python 3.10 或更高，以及 NumPy。系统自带的 Python 3.9 没有 NumPy，不要用它跑 pfdenoise。下面用 `uv`，不改系统 Python。

```bash
cd pfdenoise
uv run --with pytest python -m pytest tests/test_exchange.py -q

cd ../fieldmate
uv run --with pytest python -m pytest tests/test_result_schema.py -q
```

## 这一次实验

预注册：`fieldmate/examples/prereg_exp-pfdenoise-003_loop.json`

- 曲面 `sphere`，点数 `800`，噪声 `gaussian`（sigma = 0.01），种子 `7`
- 求解器：`none`、`laplacian`、`pf_ac_conserved`
- H1：守恒相场的半径漂移绝对值小于拉普拉斯
- H2：拉普拉斯的 Chamfer 小于不做处理
- H3：守恒相场的 Chamfer 小于不做处理，且必须看 `res_floor`

`radius_drift` 是平均半径的百分比，不是体积。没有 SciPy 时 `volume_drift` 与它相同，结果里的 `volume_drift_source` 会写成 `radius_drift_proxy`。`res_floor` 是体素半格长度，只挂在 H3 这种长度指标上。

## 命令

在 `pfdenoise` 目录：

```bash
uv run python -m pfdenoise run \
  --shape sphere -n 800 --noise gaussian --seed 7 \
  --solvers none laplacian pf_ac_conserved \
  --prereg ../fieldmate/examples/prereg_exp-pfdenoise-003_loop.json \
  --experiment-id exp-pfdenoise-003 \
  --json experiments/exp-pfdenoise-003/results.json
```

`--out` 仍可另存 CSV。然后在 `fieldmate` 目录：

```bash
uv run python -m fieldmate verify \
  --prereg examples/prereg_exp-pfdenoise-003_loop.json \
  --results ../pfdenoise/experiments/exp-pfdenoise-003/results.json \
  --format json \
  --out ../pfdenoise/experiments/exp-pfdenoise-003/verdict.json
```

退出码 5 表示至少一条假设被推翻，不是命令崩溃。工作树不干净时，结果 JSON 的 `provenance.git.dirty` 为 true。

相同种子再跑一次，比较用的指标应一致。`created` 和 `seconds` 可以不同。

## 本次归档（2026-11-02，种子 7）

两次运行的 Chamfer、半径漂移、Hausdorff、法向误差和 volume_drift 一致。当时没有 SciPy，`volume_drift` 是半径代理。`res_floor` = 0.0636。工作树不干净（含双边滤波的未提交改动）。三条假设全部 **REFUTED**，没有改预注册：

| 假设 | 实测 | 判定 |
|---|---|---|
| H1 | \|radius_drift\| 守恒相场 2.05，拉普拉斯 0.070 | REFUTED |
| H2 | Chamfer 拉普拉斯 0.0383，none 0.0161 | REFUTED |
| H3 | Chamfer 守恒相场 0.145，none 0.0161；约为 res_floor 的 2.3 倍 | REFUTED |

拉普拉斯在这个点数和噪声上把球抹得更差，而不是更干净。守恒相场也没有比拉普拉斯更保住半径。这是这一次小实验的负结果，不能外推到其他形状、噪声或分辨率。

无法判定的路径不靠改这次结果来凑：缺指标、求解器失败、误差落在 `res_floor` 的 1.5 倍以内，分别由 `fieldmate/tests/test_result_schema.py` 覆盖。不兼容 schema 会直接报错，并且不会打印 SUPPORTED。

## 噪声 × 种子矩阵（exp-pfdenoise-004）

预注册在跑之前写好：`fieldmate/examples/prereg_exp-pfdenoise-004_matrix.json`。假设仍是上面三条，没有改成「负结果会重复」。矩阵只改噪声和种子：

- 曲面 `sphere`，点数 `800`，求解器仍是 `none`、`laplacian`、`pf_ac_conserved`
- 噪声 `gaussian` 与 `aniso`，种子 `7`、`11`、`19`，共 6 格

在 `pfdenoise` 目录：

```bash
uv run python -m pfdenoise matrix \
  --prereg ../fieldmate/examples/prereg_exp-pfdenoise-004_matrix.json \
  --out experiments/exp-pfdenoise-004 \
  --fieldmate ../fieldmate
```

每格写入 `experiments/exp-pfdenoise-004/<噪声>/seed-<种子>/results.json` 和 `verdict.json`。`summary.json` 只计数。退出码 5 表示该格有假设被推翻，矩阵命令本身仍以 0 结束。求解器抛错时该格三行都只有 `error`，不补 0，对应假设记为 UNTESTED。

## 矩阵归档（2026-11-02）

6 格全部跑完，没有求解器失败，`backfilled` 都是 false。`gaussian / seed 7` 的 Chamfer 和半径漂移与 exp-003 一致。当时仍没有 SciPy，`volume_drift` 还是半径代理。三条假设在 6 格上全部 **REFUTED**（每条 0 支持、6 推翻）。H3 里较大的 Chamfer 是 `res_floor` 的 2.2 倍或 2.3 倍，不是分辨率噪声。

| 格 | \|radius_drift\| 相场 vs 拉普拉斯 | Chamfer 拉普拉斯 vs none | Chamfer 相场 vs none |
|---|---|---|---|
| gaussian / 7 | 2.054 vs 0.070 | 0.0383 vs 0.0161 | 0.145 vs 0.0161 |
| gaussian / 11 | 2.137 vs 0.016 | 0.0374 vs 0.0158 | 0.138 vs 0.0158 |
| gaussian / 19 | 1.588 vs 0.028 | 0.0375 vs 0.0157 | 0.137 vs 0.0157 |
| aniso / 7 | 2.344 vs 0.016 | 0.0388 vs 0.0124 | 0.147 vs 0.0124 |
| aniso / 11 | 2.193 vs 0.044 | 0.0380 vs 0.0120 | 0.138 vs 0.0120 |
| aniso / 19 | 2.512 vs 0.032 | 0.0383 vs 0.0122 | 0.139 vs 0.0122 |

在这张矩阵里，拉普拉斯的 Chamfer 稳定地差于不做处理，守恒相场的半径漂移和 Chamfer 也稳定地更差。这仍只覆盖球面、800 点和这两种噪声。不把 6 格计数写成一条新的合并假设，也不扩大到其他形状。

核对之后的结论：守恒相场在这个基准里会把曲面薄壳演成占满包围盒一半以上的正相，提取又使用正相体素中心，所以 Chamfer 远大于噪声本身。零等值面投影同样离真值更远。它没有在这条基准上打败 `none`。

## 局部平面一步（exp-pfdenoise-005）

`plane` 只沿邻域平面的法向走向高度中位数，步长 `lam=0.2`、邻域 `k=8` 在种子 0 上选定。预注册 `fieldmate/examples/prereg_exp-pfdenoise-005_plane.json` 使用种子 101、202、303，噪声是库里的 `gaussian` 和 `gaussian_hi`，求解器是 `none`、`laplacian`、`bilateral`、`plane`。

```bash
uv run python -m pfdenoise matrix \
  --prereg ../fieldmate/examples/prereg_exp-pfdenoise-005_plane.json \
  --out experiments/exp-pfdenoise-005 \
  --fieldmate ../fieldmate
```

6 格的 Chamfer 假设全部 **SUPPORTED**：`plane` 小于 `none`、`laplacian` 和 `bilateral`。半径漂移没有稳定获胜：相对 `none` 是 3 支持 3 推翻，相对 `laplacian` 是 2 支持 4 推翻，相对 `bilateral` 是 3 支持 3 推翻。曲率把这一步带向球心，几乎不动的对照仍可能更接近真实半径。

## 去偏半径（exp-pfdenoise-006）

`restored` 沿用 `plane` 的一步，再把平均半径收到输入点云的 `mean(d) - var(d) / mean(d)`。点数、步长和修正都写在预注册 `fieldmate/examples/prereg_exp-pfdenoise-006_restored.json` 里，确认种子是 707、808、909。

```bash
uv run python -m pfdenoise matrix \
  --prereg ../fieldmate/examples/prereg_exp-pfdenoise-006_restored.json \
  --out experiments/exp-pfdenoise-006 \
  --fieldmate ../fieldmate
```

球面、32 万点、`gaussian` 与 `gaussian_hi` 的 6 格上，Chamfer 和半径漂移绝对值都小于 `none`、`laplacian`、`bilateral`，H1–H6 全部 **SUPPORTED**。Chamfer 相对 `none` 的差距约 0.00007–0.00009。这仍只覆盖这张预注册矩阵。

## 历史条件（005 / 006，不要回填）

这两次以及更早的 003 / 004 都走 `run_benchmark`。求解器收到的是干净曲面的法向，不是从带噪坐标估计的法向。结果 JSON 里当时没有写下 `normal_source`；现在再跑旧命令会标成 `oracle`。`p2m` 当时把稀疏真值点的索引用到了密集参考云上，数值等于到稀疏点云的距离。这些文件保持原样。主协议使用新编号 `exp-pfdenoise-007`，schema 是 `pfdenoise.fieldmate.results/2`，拒绝写回 003–006。

工作树当时不干净。高斯噪声的 `sigma` 一直是坐标上的绝对长度；旧说明写成了「相对 bbox 半宽」，代码并没有按包围盒再缩放。

## 主协议（exp-pfdenoise-007）

只使用已核对的几何：`plane`、`sphere`、`torus`、`bilayer`。干净样本到解析曲面的距离是数值噪声。`superquadric` 的采样接受 F≤1，点落在体积内部，主协议拒绝它。`bumpy` 没有解析距离，也拒绝。

求解器只收到带噪坐标，以及由这些坐标估计的法向。计时包含这次估计。评分用无符号解析距离 `p2s`。`p2c` 是到密集采样的点到点距离，索引建在那份采样上。`h/2` 不是 `p2s` 的下界。

`aniso` 仍是空间相关的切向场。逐点独立的各向异性噪声是 `aniso_indep`。

```bash
uv run python -m pfdenoise protocol \
  --shape sphere -n 2000 --noise gaussian --seed 7 \
  --solvers none plane xyz_bilateral \
  --experiment-id exp-pfdenoise-007 \
  --json experiments/exp-pfdenoise-007/results.json
```

`xyz_bilateral` 是库内双边滤波，法向从输入坐标估计。本机没有跑 CGAL Jet，也没有跑 IPOL 的程序。这张表只说明同一份输入上的测量路径，不是候选算子的确认结果。

## 007 归档（2026-11-09，球面，2000 点，高斯，种子 7）

实测位移 RMS 是 0.0175。`sigma=0.01` 的绝对长度对应约 `0.01√3`，`sigma_over_bbox` 是 0.0100。当时没有 SciPy，`volume_drift` 仍是半径代理。工作树不干净。`p2c` 大于到稀疏真值点的 thickness，索引没有再用错。

| 求解器 | p2s | Chamfer |
|---|---|---|
| none | 0.0079 | 0.0155 |
| plane | 0.0067 | 0.0147 |
| xyz_bilateral | 0.0039 | 0.0227 |

`xyz_bilateral` 的解析距离更小，Chamfer 更大。这里不解释成方法胜负。外部程序没有跑，G0 的「外部基线」还没有完成。

## 预注册绑定（exp-pfdenoise-008）

预注册写在 `fieldmate/examples/prereg_exp-pfdenoise-008_protocol.json`。它重复 007 的输入，用来把结果文件对回预注册，不是一份新的独立样本。省略 `--experiment-id` 时使用预注册里的 id。几何、点数、噪声、种子或求解器与 `reproduce` 不一致时，命令直接停止。

```bash
uv run python -m pfdenoise protocol \
  --shape sphere -n 2000 --noise gaussian --seed 7 \
  --solvers none plane xyz_bilateral \
  --prereg ../fieldmate/examples/prereg_exp-pfdenoise-008_protocol.json \
  --json experiments/exp-pfdenoise-008/results.json
```

严格核验的绑定是 `matched`。H1、H2 支持，H3 推翻，所以核验退出码是 5。退出码 5 表示有假设被推翻，绑定本身已经对齐。工作树仍不干净。

## IPOL 2017.179（exp-pfdenoise-009 / 010）

外部程序是 Digne 与 de Franchis 的 bilateralfilter 1.0，许可 GPL-3.0-or-later，源码包 `https://www.ipol.im/pub/art/2017/179/BilateralFilter.zip`。源码放在 git 忽略的 `third_party/`，不随 pfdenoise 发行。本机没有 cmake，用 `clang++ -O2 -std=c++98` 编译，没有 OpenMP。官方 sample 以 `-R -r 0.04 -n 0.04 -N 1` 重跑后点数同为 30000，与随包结果的 Chamfer 约 0.002，不是逐点相同。

主协议只写不带法向的 XYZ。半径 0.20、法向半径 0.20、1 次迭代，在球面、2000 点、形状种子 0 上选定，因为这个半径保留了全部点并且解析距离低于更大的 0.25。确认使用种子 7。

```bash
uv run python -m pfdenoise protocol \
  --shape sphere -n 2000 --noise gaussian --seed 7 \
  --solvers none ipol_bilateral \
  --prereg ../fieldmate/examples/prereg_exp-pfdenoise-009_ipol.json \
  --json experiments/exp-pfdenoise-009/results.json
```

种子 7 上两点假设都 **SUPPORTED**，严格绑定 `matched`，退出码 0。解析距离 0.00419 对不做处理 0.00795，Chamfer 0.0133 对 0.0155。输出 2000 点。

同一半径直接用到薄双层，不再重选，见 `exp-pfdenoise-010`。跨层率两边都是 0，H1 **SUPPORTED**。这一格的解析距离是 0.0117，高于不做处理的 0.0082；预注册没有把这一点写成假设，所以不把它算成另一条结论。CGAL Jet 仍然没有跑。

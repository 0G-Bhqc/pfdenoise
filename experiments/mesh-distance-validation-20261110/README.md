# 点到网格距离的开发验证

## 来源与数据角色

`stanford-drill-report.json` 使用 Stanford Computer Graphics Laboratory 发布的 [钻头扫描重建数据](https://graphics.stanford.edu/data/3Dscanrep/)中的 `drill/reconstruction/drill_shaft_zip.ply`。数据源注明可用于研究并需致谢；免费再分发获准，商业用途须获许可。该模型是扫描数据的重建结果，不是原始扫描输入。本次仅用于测量实现开发。**Stanford drill 整个物理对象及其其他重建版本均不得用于后续独立确认**；这一排除要求必须在确认对象台账和执行器中落实，现有 023 锁尚未自动按文件或对象身份执行该排除。

原始包 `https://graphics.stanford.edu/pub/3Dscanrep/drill.tar.gz` 的 SHA-256 为 `2da2acaba36903a9893c920c11506e1bd01c531bdf738d037bc505b313df5e1b`；所用文件 SHA-256 为 `b47bef76b4a890b8e7186eb3abdb28c137ae1804f1a31bcd8ded26405159b84e`。文件有 881 个顶点和 1288 个三角形，没有精确零面积面；不对其修复、滤面或重采样。非退化不代表已经覆盖退化面，退化面仍需单独验证。

## 方法与观察

固定随机种子，生成 64 个包围盒附近点、32 个面内附近点、32 个边附近点、32 个顶点附近点；对网格统一平移并除以包围盒对角线。在同一双精度坐标上比较项目的逐三角搜索与 trimesh 5.2.0 的逐三角搜索，并对 20 个独立库选中的三角面以 SLSQP 优化补充验证。两种读取器的坐标差异单独记录；面索引一致。比较阈值在运行前设为归一化坐标的 1e-6，详细配置和软件版本见报告。

- 项目与独立库逐三角结果的最大绝对差为 2.53e-14；20 个选中面的 SLSQP 最大差为 1.40e-11。后者不独立证明全局最近面选择。
- trimesh 的 R-tree 路径与其逐三角路径最大差为 8.14e-7，接近预设阈值；例如第 158 点分别为 0.0037096532 和 0.0037088400（归一化单位）。检查 trimesh 5.2.0 源码发现近似距离的候选面会按法线方向重新选择，因此该加速路径不应视为与全搜索完全等价的高精度真值。此差异在本次阈值内，并非该方法在其他网格或尺度也达标的证据。
- 单次计时含 R-tree 首次建索引：项目逐面约 0.032 秒、trimesh 逐面约 0.028 秒、trimesh R-tree 约 0.005 秒。该小网格单次数字仅作预算线索，不能代表吞吐或项目自身加速性能；报告的峰值内存是整个进程的共同峰值，不能拆成各方法内存。

`random-triangle-report.json` 是另外 500 个合成非退化单三角形与 SLSQP 的交叉检查。两份结果仍不足以放行独立确认：需覆盖更多真实网格、真实格式、退化面以及项目自己的加速路径，并将来源和对象排除绑定到确认执行器。

## 复现

取得原始包并核对上述两个摘要；在包经过核对后只提取指定成员。下列命令假设在 pfdenoise 仓库根目录、具有 `uv`，输出文件尚不存在：

```sh
curl -fL https://graphics.stanford.edu/pub/3Dscanrep/drill.tar.gz -o /tmp/pfd-stanford-drill.tar.gz
shasum -a 256 /tmp/pfd-stanford-drill.tar.gz
tar -xzf /tmp/pfd-stanford-drill.tar.gz -C /tmp drill/reconstruction/drill_shaft_zip.ply
shasum -a 256 /tmp/drill/reconstruction/drill_shaft_zip.ply
UV_PROJECT_ENVIRONMENT=/tmp/goal-pfd-venv uv run --with trimesh==5.2.0 --with scipy==1.18.1 --with numpy==2.5.4 --with rtree==1.4.1 python scripts/validate_real_mesh.py --mesh /tmp/drill/reconstruction/drill_shaft_zip.ply --out /tmp/stanford-drill-rerun.json
```

首次运行的 NumPy 为 2.5.4、Python 为 3.14.9。脚本输出的点集摘要依赖原生 float64 字节序；不同平台和依赖版本的耗时与数值可能不同。该命令不会覆盖已有报告。

同机按上述固定版本复跑一次，见 `stanford-drill-replay.json`；输入点与网格摘要、脚本与实现摘要、各组误差和两种距离差的结果逐项一致。计时及进程内存是独立测量，不要求相同。

## 三种格式的同网格交叉检查（2026-11-11）

使用相同钻头重建文件，通过 trimesh 导出 ASCII PLY、binary little-endian PLY 和 OBJ，分别由项目读取器和 trimesh 读取，再在各自读取的坐标上比较逐面距离。160 个查询点以固定种子在归一化包围盒附近生成，比较前确定的归一化容差为 1e-6。每种格式均为 881 个顶点、1288 个面，面索引一致。

| 格式 | 坐标最大差 | 距离最大差 |
|---|---:|---:|
| ASCII PLY | 1.743×10⁻⁷ | 1.237×10⁻⁷ |
| binary PLY | 0 | 4.164×10⁻¹⁷ |
| OBJ | 0 | 4.164×10⁻¹⁷ |

数值以原模型包围盒对角线为单位。ASCII PLY 比较包括两个读取器坐标差异，不能将其全部归因于距离算法。trimesh 读取 OBJ 时使用 `maintain_order=True`，保留源数据的 13 个未被面引用的顶点。同机复跑的输入、代码摘要与非计时结果逐项一致。环境、各文件摘要、耗时及误差分位数见 [首次结果](formats-20261111.json) 和 [复跑结果](formats-20261111-replay.json)。此结果覆盖同一重建对象的三种派生文件和包围盒附近点，已有的边、顶点和 SLSQP 检查见上文，尚不能代表其他真实网格、项目加速路径或独立确认。

取得并验证上文钻头文件后，可用下列命令复跑。依赖和 Python 版本与报告一致，输出路径应为新文件。

```sh
uv run --no-sync --with scipy==1.18.1 --with trimesh==5.2.0 \
  python scripts/validate_mesh_formats.py \
  --mesh /tmp/drill/reconstruction/drill_shaft_zip.ply \
  --out /tmp/pfd-mesh-formats-rerun.json
```

## 退化面与细长三角形（2026-11-11）

评测入口 `metrics.evaluate(..., triangles=(vertices, faces))` 的 `p2t` 现经由 `point_to_triangles` 调用上述分块逐面实现。回归覆盖细长面、共线退化面、空面集和越界索引。非空网格的面索引必须是有效整数，不再把负索引或浮点索引静默当成顶点编号。原有验证记录绑定的是距离实现及输入文件；评测入口接入以后仍需验证完整的确认执行链。

发现细长三角形的重心坐标计算在接近共线时会因浮点消去而将面外点判为面内。例如顶点为 `(0,0,0), (1,0,0), (1,1e-10,0)`，查询点为 `(0.75,1e-10,0)`，旧实现返回零，解析距离约为 `2.5e-11`。面内判定改为叉积计算，回归测试覆盖面内与两个面外点。

固定种子下将 200 个点与三类轴对齐退化面比较，三类分别是共线、重复顶点和完全重合，每类按 1e-6、1 和 1e6 三个尺度运行。参考距离由解析点到线段或点的公式计算，比较前设定的尺度归一化容差为 1e-12。九组最大误差不超过 8.89e-16，同机复跑除耗时外逐项一致。记录为 [首次结果](degenerate-20261111.json) 和 [复跑结果](degenerate-20261111-replay.json)。

修复后重跑 500 组随机非退化三角形的 SLSQP 对照，最大绝对差为 6.98e-14，见 [结果](random-thin-fix-20261111.json)。同一钻头重建的三格式比较也通过，见 [结果](formats-thin-fix-20261111.json)。这些文件绑定修复后的实现摘要，前文的历史结果绑定各自运行时的旧摘要。退化面验证覆盖轴对齐的精确退化和一个细长三角形回归，其他尺度、方向与真实退化网格仍待验证。

```sh
python scripts/validate_degenerate_mesh.py --out /tmp/pfd-degenerate-rerun.json
uv run --no-sync --with scipy==1.18.1 python scripts/validate_mesh_distance.py \
  --out /tmp/pfd-random-rerun.json
```

## 真实网格输入的开发路径（2026-11-11）

对上文 Stanford 钻头重建文件按摘要读取同一份内存字节快照，再解析三角面。将坐标平移并除以包围盒对角线，按三角面面积抽取 2,000 点，以种子 42 采样、种子 43 加入坐标标准差 0.01 的独立高斯噪声。零面积面不参与采样，仍保留在距离网格中。三个方法使用同一带噪点集，法向从带噪坐标估计，评分使用点到全部参考三角面的无符号距离。

| 方法 | 平均点到网格距离 | p95 |
|---|---:|---:|
| none | 0.0070212 | 0.0173181 |
| fixed_plane | 0.0047266 | 0.0117436 |
| fixed_quadric | 0.0049116 | 0.0118881 |

距离均以原模型包围盒对角线归一化。该对象此前用于开发，属于单对象、单种子开发演示。三个方法各输出 2,000 点，同机复跑的输入、输出摘要和非计时指标一致；耗时受并行测试影响，方法计时包含距离计算，法向估计另计。[首次结果](mesh-development-2000.json) 和 [复跑结果](mesh-development-2000-replay.json) 包含环境与源码摘要。三角面面积采样、尺度和噪声设定是本开发路径的选择，023 尚未冻结这些网格预处理细节，不能将本结果作为确认。

取得并校验上文钻头文件后，可以在新输出路径重跑：

```sh
uv run --no-sync --with scipy python scripts/run_mesh_development.py \
  --mesh /tmp/drill/reconstruction/drill_shaft_zip.ply \
  --sha256 b47bef76b4a890b8e7186eb3abdb28c137ae1804f1a31bcd8ded26405159b84e \
  --n 2000 --noise gaussian --seed 42 --out /tmp/pfd-mesh-dev-rerun.json
```

## 逐面距离的资源测量（2026-11-11）

在运行前登记 [设计](budget-design-20261111.json)，使用同一开发钻头网格，将其 1,288 个三角面按原顺序重复至目标面数，固定种子生成归一化包围盒内的点。每格在新进程中运行一次，只计时 `point_mesh_distance`，子进程峰值 RSS 包含解释器、输入和库。机器为 Apple M6、16 GiB 内存、macOS 27.0.1，Python 3.12.16，NumPy 2.5.4。四格重复运行一次，点和距离摘要逐项一致。

| 点数 | 三角面数 | 首次 / 复跑秒数 | 首次 / 复跑峰值 RSS |
|---:|---:|---:|---:|
| 2,000 | 1,288 | 0.296 / 0.296 | 44.7 / 44.6 MiB |
| 2,000 | 10,000 | 2.327 / 2.300 | 46.0 / 45.3 MiB |
| 10,000 | 1,288 | 1.503 / 1.451 | 44.2 / 44.3 MiB |
| 10,000 | 10,000 | 12.110 / 11.551 | 48.9 / 47.3 MiB |

针对当前 20 个未审核候选的最大面数，另在运行前登记 [大规模设计](budget-large-design-20261111.json)，以同样方式扩展到 66,390 个面。10,000 点的单次计算耗时 80.751 秒，峰值 RSS 为 52.2 MiB；其点和距离摘要与 1,288 面运行一致。记录分别见 [首次四格](budget-20261111.json)、[复跑四格](budget-20261111-replay.json) 和 [大规模单次](budget-large-20261111.json)。

作为粗略预算线索，以 20 个候选的原始面数总和 367,744、023 的两档点数、两档噪声、三个种子及两个主比较方法计算，共 480 次距离调用。按 10,000 面两档点数的每面耗时线性估算，首次测量约 1.77 小时，复跑约 1.70 小时。这只是当前候选、当前机器、仅距离函数的外推；实际网格的运算、预处理后的面数、求解器、外部基线、护栏、失败重试和并发条件均可能改变总耗时。重复面并不能代表真实复杂几何的全部内存或数值行为，候选也尚未审核或冻结。

```sh
python scripts/measure_mesh_distance_budget.py \
  --mesh /tmp/drill/reconstruction/drill_shaft_zip.ply \
  --design experiments/mesh-distance-validation-20261110/budget-design-20261111.json \
  --out /tmp/pfd-budget-rerun.json
```

## 真实网格与独立路径比较（2026-11-11）

使用另一件 [Google Scanned Objects 鞋模型](../gso-shoe-development-20261111/README.md) 的原始网格，13,532 个顶点、27,160 个面，其中 2 个零面积面，未滤除。该对象已列为开发数据并从 023 排除。运行前登记 [设计](budget-real-shoe-design-20261111.json)，按面面积均匀采样，加归一化坐标标准差 0.01 的高斯噪声，固定种子并比较相同查询点。项目逐面搜索和 trimesh R-tree 路径分别在独立进程执行，计时仅包括距离查询，R-tree 包含首次建索引。

| 点数 | 项目逐面首次 / 复跑 | trimesh R-tree 首次 / 复跑 |
|---:|---:|---:|
| 2,000 | 5.876 / 5.925 秒 | 0.060 / 0.058 秒 |
| 10,000 | 30.303 / 30.514 秒 | 0.199 / 0.179 秒 |

10,000 点时子进程峰值 RSS 分别约 129 / 124 MiB 和 186 / 183 MiB。两个子进程都加载了项目及 trimesh 解析器，峰值包含完整进程，不能当作各算法的增量内存。每格两次输出的点和距离摘要一致。距离及误差以原网格包围盒对角线归一化。

使用预设的 1e-6 容差，R-tree 相对项目逐面的最大差在 2,000 点为 1.44e-5，有 5 点超过容差；10,000 点为 2.16e-5，有 37 点超过容差。两组差异的 p95 均小于 5e-17。前 160 个固定点另用 trimesh 逐面搜索对照，项目实现的最大差为 7.12e-17。

差异出现后，额外选取 10,000 点中差异最大的 8 点，逐点用 trimesh 逐面搜索复核。8 点的项目结果与该独立逐面结果最大差约 3.19e-17，R-tree 在这 8 点均较大。这 8 点是事后选出的诊断样本；它们和前 160 点不能证明其他点或其他网格的全局正确性。R-tree 当前未通过本次预设容差，尚不能用于替代确认距离。

原始记录见 [首次结果](budget-real-shoe-initial.json) 和 [复跑及事后诊断](budget-real-shoe-diagnostic.json)。前者的脚本字节快照为 [初始脚本](compare-real-mesh-initial.py)，后者使用当前脚本；两次点和距离摘要逐项一致。解释器、库版本、各子进程峰值及源码摘要均保存在报告中。

```sh
uv run --no-sync --with scipy==1.18.1 --with trimesh==5.2.0 --with rtree==1.4.1 \
  python scripts/compare_real_mesh_budget.py \
  --mesh experiments/gso-shoe-development-20261111/model.obj \
  --design experiments/mesh-distance-validation-20261110/budget-real-shoe-design-20261111.json \
  --out /tmp/pfd-real-shoe-rerun.json
```

## 包围盒树与逐面搜索多轮对照

按 [预先登记的设计](tree-design-20261111.json) 在鞋模型上运行五轮，交替调整执行顺序，每次启动新进程。原始结果、输入与源码摘要见 [结果文件](tree-shoe-20261111.json)，脚本为 `scripts/compare_mesh_tree.py`。分别确认 160 点独立参考与 2,000、10,000 点输入的前 160 个坐标完全一致。

| 查询点数 | 树建树中位秒 | 树查询中位秒 | 逐面查询中位秒 | 树 / 逐面进程峰值 RSS 最大值 MiB |
|---:|---:|---:|---:|---:|
| 2,000 | 0.019 | 0.514 | 6.021 | 75.63 / 80.53 |
| 10,000 | 0.019 | 2.343 | 30.483 | 77.19 / 83.95 |

两组各五轮树与逐面的最大逐点差均为 0，超过归一化容差 1e-6 的点数均为 0。独立 trimesh 逐面搜索覆盖前 160 点，最大差 7.12e-17。10,000 点将建树和查询中位值相加后约为逐面中位时间的 1/12.9。RSS 包含进程导入和输入准备，各项为五个进程峰值的最大值。

此次验证只覆盖一个开发网格，尚需其他真实几何、边界与数值极端条件、替代夹具下的指标归约，以及正式数据和环境绑定。上述结果为开发对照，023 确认入口仍需完成既有放行检查。

### Stanford 钻头的树搜索对照

使用原始文件摘要固定的 Stanford 钻头网格，按面积加权采样 2,000 点并添加归一化标准差 0.01 的高斯噪声，具体种子、坐标摘要、环境和计时保存在 [结果文件](tree-drill-20261111.json)。树搜索与全量逐面搜索的最大逐点差为 0，前 160 点与 trimesh 独立逐面参考的最大差为 5.21e-17。该次为单轮开发测量，1,288 面的模型比鞋模型小。

`tests/test_mesh_distance.py` 另覆盖薄三角形、相邻薄层、共线退化面与重复顶点，并在 1e-6、1、1e6 三种尺度下对照逐面搜索。开发数据的对象排除要求继续适用。

### 开发执行入口的后端对照

`scripts/run_mesh_development.py` 支持 `--distance-backend exhaustive` 和 `--distance-backend tree`，默认采用逐面搜索。树在单个网格的三种求解器之间复用，报告记录选用的后端及包源码摘要。

以钻头、2,000 点、`gaussian` 和种子 20261111 分别运行两种后端，输入、采样、噪声、三种输出的摘要一致。三种方法的点到三角形距离均值和 95 分位数逐项一致，固定二次方法相对于输入的改善均为约 35.08%。这些结果仅用于验证测量链。原始报告见 [树搜索](development-tree-drill-20261111.json) 和 [逐面搜索](development-exhaustive-drill-20261111.json)。合成平面夹具另验证退化面及相对改善一致。

### Stanford Bunny 大网格对照

Stanford 三维扫描仓库的 `bunny/reconstruction/bun_zipper.ply` 为扫描重建网格，35,947 顶点、69,451 三角面。原始包 `https://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz` 的 SHA-256 为 `a5720bd96d158df403d153381b8411a727a1d73cff2f33dc9b212d6f75455b84`，所用网格摘要为 `b1acc63bece78444aa2e15bdcc72371a201279b98c6f5d4b74c993d02f0566fe`。来源及使用条件见 [Stanford 数据说明](https://graphics.stanford.edu/data/3Dscanrep/)。该物理对象及其其他重建版本为开发数据，排除在独立确认之外。

[2,000 点结果](tree-bunny-2000-20261111.json) 与 [10,000 点结果](tree-bunny-10000-20261111.json) 均使用面积加权采样、归一化尺度、种子 20261111 与标准差 0.01 的高斯扰动。两轮树搜索与逐面的逐点最大差均为 0，前 32 点的独立 trimesh 逐面最大差为 6.68e-17。10,000 点一次测量的建树、查询与逐面分别约 0.092、4.068、97.972 秒。独立参考分批计算以控制内存。此处为单轮测量，未单独测进程峰值内存。

### IPOL 外部基线在鞋网格上的开发对照

网格开发入口可显式添加 `--include-ipol`。它在运行前后核对可执行文件的路径和 SHA-256，并记录参数、来源和许可。IPOL 按原程序的输出点集评分，输出可能重排或丢点。

使用鞋网格、2,000 点、`gaussian`、种子 20261111、树搜索和 IPOL 已冻结开发参数 `radius=0.20`、`normal_radius=0.20`、`iterations=1` 测量。IPOL 输出 2,000 点，平均点到面距离为 0.0094922，原始带噪输入为 0.0069982，固定二次拟合为 0.0086941。两次运行的采样、各方法输出摘要与非计时距离指标一致。原始记录为 [首次](development-ipol-shoe-20261111.json) 和 [复跑](development-ipol-shoe-20261111-replay.json)。这是单个开发对象与一组参数的结果，CGAL Jet 适配及 023 外部对照冻结仍待完成。

### CGAL Jet 开发对照

使用隔离环境的 CGAL 6.1.1 与 Eigen 3.4.0 编译 `tools/cgal_jet`，以 `PF_CGAL_JET` 显式指定生成的程序。CGAL 点集处理模块使用 GPL-3.0-or-later 或商业许可。固定开发设置为二次拟合与二次 Monge 曲面、48 邻居、顺序执行。输入输出以 17 位有效数字传递，输出点数和有限坐标均受校验。构建包版本、编译器、源码和可执行文件摘要及链接库见 [构建记录](cgal-build-20261111.json)。 [CGAL 点集处理文档](https://doc.cgal.org/latest/Point_set_processing_3/group__PkgPointSetProcessing3Ref.html) · [CGAL 许可](https://www.cgal.org/license.html)

```bash
cmake -S tools/cgal_jet -B /tmp/pfd-cgal-build -DCMAKE_PREFIX_PATH=CGAL_PREFIX -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/pfd-cgal-build
PF_CGAL_JET=/tmp/pfd-cgal-build/pfdenoise_cgal_jet \
  uv run --extra dev python scripts/run_mesh_development.py \
  --mesh experiments/gso-shoe-development-20261111/model.obj \
  --sha256 3ef1a312213874d230fb49b6de053be3f0050cbd1375c2b7b87edb11efd16bee \
  --n 2000 --noise gaussian --seed 20261111 --distance-backend tree \
  --include-cgal --out NEW_OUTPUT.json
```

单个鞋网格的两次开发运行均保留 2,000 点，CGAL 平均点到面距离 0.0091861，输入为 0.0069982。两次输入、输出摘要和非计时指标一致，原始数据见 [首次](development-cgal-shoe-20261111.json) 和 [复跑](development-cgal-shoe-20261111-replay.json)。依赖环境与二进制位于临时目录，重新构建时须使用实际前缀并核对摘要。该开发结果不冻结 023 外部对照参数，也不覆盖其他几何与参数。

### 同一输入的外部基线对照

钻头和鞋各运行 2,000 点、`gaussian`、种子 20261111，同一采样和带噪输入依次传入所有方法，距离以归一化网格的树搜索计算。两个外部程序均输出 2,000 点。IPOL 输出可能重排，输入文本采用 8 位有效数字，CGAL 输入采用 17 位有效数字。IPOL 参数为半径 0.20、法向半径 0.20、一次迭代，CGAL 使用 48 邻居和二次拟合。

| 开发对象 | 原输入 | 固定平面 | 固定二次 | IPOL bilateral | CGAL Jet |
|---|---:|---:|---:|---:|---:|
| 钻头 | 0.007065 | 0.004549 | 0.004587 | 0.008426 | 0.004863 |
| 鞋 | 0.006998 | 0.008817 | 0.008694 | 0.009492 | 0.009186 |

表中为平均点到三角面距离，完整的 p95、输出摘要、二进制摘要和参数见 [钻头记录](development-baselines-drill-20261111.json) 与 [鞋记录](development-baselines-shoe-20261111.json)。这些为一组开发条件下的观察。外部程序的动态依赖尚未完整绑定到正式执行清单。

### CGAL 实际加载库快照

macOS 上使用 `scripts/snapshot_cgal_runtime.py` 执行 64 点固定探针，通过 dyld 的实际加载列表记录可执行文件与非系统库 SHA-256。当前 [运行时快照](cgal-runtime-20261111.json) 包含 GMP、GMPXX、MPFR 和隔离环境 libc++，系统共享缓存条目记录其 dyld UUID。快照同时保留系统版本与常用 DYLD 路径变量。相同探针二次检查一致。

```bash
uv run --extra dev python scripts/snapshot_cgal_runtime.py \
  --binary /tmp/pfd-cgal-build/pfdenoise_cgal_jet --check \
  experiments/mesh-distance-validation-20261110/cgal-runtime-20261111.json
```

该探针当前仅支持 macOS。实际实验需要在运行前后分别核对；它记录探针时的加载情况和所列环境变量，不能保证其他输入触发的动态加载与系统环境完全相同。正式执行器尚未自动调用该检查。

开发实验可以使用 `--include-cgal --cgal-runtime-snapshot PATH`，在计算前后自动执行加载探针并比对快照字节及内容。变化时中止，结果记录快照摘要。钻头网格的实际执行见 [带运行库校验的记录](development-cgal-runtime-drill-20261111.json)。该选项目前依赖 macOS dyld，且对动态依赖的覆盖范围与上述探针限制相同。

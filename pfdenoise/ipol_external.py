"""调用 IPOL 2017.179 的 bilateralfilter 可执行文件。

程序本身是 GPL-3.0-or-later，留在 third_party/，不随本包发行。
这里只传不带法向的 XYZ，让它按自己的流程估计法向。
半径 0.20、法向半径 0.20、1 次迭代，是在球面 n=2000、形状种子 0 上
为了保留全部点并降低解析距离选定的，确认种子 7 没有参与选择。
邻居少于 5 个的点会被原程序丢掉，输出点数可以小于输入。
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

FROZEN_RADIUS = 0.20
FROZEN_NORMAL_RADIUS = 0.20
FROZEN_ITERATIONS = 1
SOURCE_URL = "https://www.ipol.im/pub/art/2017/179/BilateralFilter.zip"
LICENSE = "GPL-3.0-or-later"
VERSION = "1.0"
CITATION = "Digne and de Franchis, IPOL 2017, https://doi.org/10.5201/ipol.2017.179"


def binary_path() -> Path | None:
    env = os.environ.get("PF_IPOL_BILATERAL")
    if env:
        path = Path(env)
        return path if path.is_file() else None
    default = (Path(__file__).resolve().parents[1]
               / "third_party/ipol-2017.179/BilateralFilter/build-bilateralfilter")
    return default if default.is_file() else None


def status() -> dict:
    path = binary_path()
    present = path is not None
    return {
        "name": "ipol_2017_179_bilateral",
        "present": present,
        "path": str(path) if path else None,
        "version": VERSION,
        "license": LICENSE,
        "source": SOURCE_URL,
        "citation": CITATION,
        "build": "clang++ -O2 -std=c++98，没有 OpenMP，没有 -Werror。本机没有 cmake。",
        "parameters": {
            "radius": FROZEN_RADIUS,
            "normal_radius": FROZEN_NORMAL_RADIUS,
            "iterations": FROZEN_ITERATIONS,
            "oriented": False,
            "parallel": False,
        },
        "sample_check": (
            "用官方 sample 和 -R -r 0.04 -n 0.04 -N 1 重跑，点数同为 30000，"
            "与随包 sphere_denoised.txt 的 Chamfer 约 0.002，最大约 0.024。"
            "不把这次构建说成与作者随包结果逐点相同。"
        ),
        "limitation": (
            "原程序在邻居少于 5 时不写出该点，并且按八叉树顺序输出。"
            "评分把输出当作点集。跨层率用来源点的最近带噪点继承层号。"
        ),
    }


def ipol_bilateral(P, N, radius=FROZEN_RADIUS, normal_radius=FROZEN_NORMAL_RADIUS,
                   iterations=FROZEN_ITERATIONS, **kw):
    """忽略传入法向。二进制不在时直接失败，不改用库内滤波顶替。"""
    del N, kw
    path = binary_path()
    if path is None:
        raise RuntimeError(
            "找不到 IPOL bilateralfilter。设置 PF_IPOL_BILATERAL，"
            "或按文档在 third_party 里编译 2017.179。"
        )
    points = np.asarray(P, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"IPOL 需要 (N,3)，收到 {points.shape}")
    with tempfile.TemporaryDirectory(prefix="ipol-") as folder:
        src = Path(folder) / "in.xyz"
        dst = Path(folder) / "out.xyz"
        src.write_text("".join(
            f"{x:.8g}\t{y:.8g}\t{z:.8g}\n" for x, y, z in points
        ), encoding="ascii")
        proc = subprocess.run(
            [str(path), str(src), str(dst),
             "-r", str(radius), "-n", str(normal_radius), "-N", str(int(iterations))],
            check=False, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise RuntimeError(f"IPOL bilateralfilter 退出 {proc.returncode}：{tail}")
        if not dst.is_file() or dst.stat().st_size == 0:
            raise RuntimeError("IPOL bilateralfilter 没有写出点。半径可能小于邻域要求。")
        out = np.atleast_2d(np.loadtxt(dst))
    if out.shape[1] < 3 or not np.isfinite(out[:, :3]).all():
        raise RuntimeError("IPOL 输出不是有限的坐标")
    return out[:, :3]

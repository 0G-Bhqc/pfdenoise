"""命令行入口：python -m pfdenoise <子命令>"""

import argparse
import json
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

from .benchmark import (
    DEFAULT_SOLVERS,
    make_bv_table,
    make_table,
    run_benchmark,
    run_bias_variance,
    run_n2n,
)
from .mesh_io import denoise_file
from .noise import NOISE_MODELS
from .shapes import SHAPES, VERIFIED_SHAPES
from .solvers import DESCRIPTIONS, SOLVERS


def _listing():
    print("曲面 :", ", ".join(SHAPES))
    print("噪声 :", ", ".join(NOISE_MODELS))
    print("求解器:")
    for k in SOLVERS:
        print(f"   {k:<18} {DESCRIPTIONS.get(k, '')}")


def cmd_list(args):
    _listing()


def _locked_prereg(args):
    from .prereg_lock import PreregLockError, prereg_snapshot, resolve_run
    try:
        raw = prereg_snapshot(args.prereg)
        experiment_id = resolve_run(
            args.prereg, shape=args.shape, n=args.n, noise=args.noise,
            seed=args.seed, solvers=list(args.solvers),
            experiment_id=args.experiment_id, dense_mult=args.dense, prereg_bytes=raw,
        )
    except PreregLockError as exc:
        raise SystemExit(str(exc)) from exc
    return experiment_id, raw


def cmd_run(args):
    experiment_id, prereg_bytes = _locked_prereg(args)
    rows = run_benchmark(shape=args.shape, n=args.n, noise=args.noise,
                         seed=args.seed, solver_names=args.solvers,
                         solver_kwargs={s: {} for s in args.solvers},
                         dense_mult=args.dense)
    print()
    print(make_table(rows, title=f"{args.shape} / {args.noise} / n={args.n}"))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(make_table(rows, fmt="csv"))
        print(f"\nCSV 已写入 {args.out}")
    if args.json:
        import json
        from pathlib import Path

        from .exchange import build_exchange, validate_exchange
        doc = build_exchange(
            rows, shape=args.shape, n=args.n, noise=args.noise,
            seed=args.seed, solvers=list(args.solvers), dense_mult=args.dense,
            prereg_path=args.prereg, experiment_id=experiment_id,
            prereg_bytes=prereg_bytes,
        )
        validate_exchange(doc)
        dest = Path(args.json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=True) + "\n",
                        encoding="utf-8")
        print(f"\n结果 JSON 已写入 {dest}")


def cmd_n2n(args):
    rows = run_n2n(shape=args.shape, n=args.n, noise=args.noise,
                   seed=args.seed, solver_names=args.solvers,
                   solver_kwargs={s: {} for s in args.solvers})
    print()
    print("| solver | 一致性↓ |")
    print("|---|---|")
    for r in rows:
        if "error" in r:
            print(f"| {r['solver']} | FAILED |")
        else:
            print(f"| {r['solver']} | {r['consistency']:.4f} |")


def cmd_noise(args):
    print("噪声模型与其统计假设：\n")
    for name, ctor in NOISE_MODELS.items():
        m = ctor()
        ok = "✓ 适用" if m.n2n_compatible else "✗ 不适用"
        print(f"[{name}]  N2N: {ok}")
        print(f"   {m.assumption_text()}\n")


def cmd_bv(args):
    if args.k < 2:
        raise SystemExit("bv 协议需要至少 K=2 次独立观测（偏差-方差分解的数学前提）")
    rows = run_bias_variance(shape=args.shape, n=args.n, noise=args.noise,
                             k_runs=args.k, seed=args.seed,
                             solver_names=args.solvers,
                             solver_kwargs={s: {} for s in args.solvers})
    print()
    print(make_bv_table(
        rows,
        title=f"偏差-方差分解协议: {args.shape} / {args.noise} / n={args.n} / K={args.k}"))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(make_bv_table(rows, fmt="csv"))
        print(f"\nCSV 已写入 {args.out}")


def cmd_protocol(args):
    import json
    from pathlib import Path

    from .protocol import ProtocolError, run_main_protocol

    try:
        doc = run_main_protocol(
            shape=args.shape, n=args.n, noise=args.noise, seed=args.seed,
            solver_names=args.solvers, dense_mult=args.dense,
            experiment_id=args.experiment_id, prereg_path=args.prereg,
            verbose=True,
        )
    except ProtocolError as exc:
        raise SystemExit(str(exc)) from exc
    print()
    print(make_table(doc["rows"], title=f"主协议 {doc['experiment_id']}"))
    dest = Path(args.json)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=True) + "\n",
                    encoding="utf-8")
    print(f"\n结果 JSON 已写入 {dest}")
    print(doc["external_baseline"]["limitation"])


def cmd_confirm(args):
    from .confirm_lock import ConfirmRefused, load_protocol, refusal_reasons
    try:
        doc = load_protocol(args.prereg)
    except (OSError, json.JSONDecodeError, ConfirmRefused) as exc:
        raise SystemExit(str(exc)) from exc
    reasons = refusal_reasons(doc)
    if args.object_ledger:
        from .confirm_evidence import audit_object_ledger
        ledger_reasons = audit_object_ledger(doc, args.object_ledger)
        if ledger_reasons:
            print("对象台账机械检查：" + "；".join(ledger_reasons))
        else:
            print("对象台账机械检查通过；来源、许可、物理独立性和测量证据仍须核验。")
    if args.measurement_manifest:
        if not args.object_ledger:
            print("测量清单检查需要同时提供 --object-ledger。")
        else:
            from .confirm_evidence import audit_measurement_manifest
            measurement_reasons = audit_measurement_manifest(
                args.prereg, args.object_ledger, args.measurement_manifest)
            if measurement_reasons:
                print("测量清单机械检查：" + "；".join(measurement_reasons))
            else:
                print("测量清单内容绑定检查通过；报告内容和确认条件仍须核验。")
    if reasons:
        print("；".join(reasons) + "。不采样，不写结果。")
    else:
        print("冻结条件已经齐备。这条命令仍不执行确认，避免未另行登记就消耗唯一一次确认。")
    raise SystemExit(2)


def cmd_confirm_plan(args):
    from .confirm_lock import ConfirmRefused
    from .confirm_plan import build_confirm_plan

    try:
        plan = build_confirm_plan(args.prereg, object_ledger=args.object_ledger,
                                  measurement_manifest=args.measurement_manifest)
    except (OSError, ValueError, ConfirmRefused) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False))
    raise SystemExit(0 if plan["executable"] else 2)


def cmd_matrix(args):
    from pathlib import Path

    from .matrix_run import MatrixSpecError, run_matrix

    project = None
    if args.fieldmate:
        project = Path(args.fieldmate)
        if not project.is_dir():
            raise SystemExit(f"找不到 FieldMate 项目目录：{project}")

    try:
        summary = run_matrix(args.prereg, args.out, fieldmate_project=project,
                             resume=args.resume, retry_failed=args.retry_failed)
    except MatrixSpecError as exc:
        raise SystemExit(f"预注册矩阵无效：{exc}") from exc
    print(f"矩阵已写入 {args.out}")
    for hid, counts in summary["counts"].items():
        parts = " ".join(f"{name}={counts[name]}" for name in counts)
        print(f"  {hid}: {parts}")
    print(summary["interpretation"])
    bad = [c for c in summary["cells"] if c.get("verify_error")]
    if bad:
        raise SystemExit(f"{len(bad)} 格核验没有完成，详见 summary.json")


def cmd_denoise(args):
    print(f"正在对文件 {args.input} 运行去噪（求解器：{args.solver}）...")
    res = denoise_file(args.input, args.output, solver=args.solver)
    print(f"✓ 去噪完成：输入点数={res['input_points']}，输出点数={res['output_points']}")
    print(f"  已保存至：{args.output}")


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="pfdenoise",
        description="物理先验驱动的点云/网格去噪基准与工具箱（零训练，纯 numpy）")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="列出可用的曲面/噪声/求解器")
    pl.set_defaults(func=cmd_list)

    pr = sub.add_parser("run", help="跑有标签基准并出表")
    pr.add_argument("--shape", default="bumpy", choices=list(SHAPES))
    pr.add_argument("--noise", default="realistic", choices=list(NOISE_MODELS))
    pr.add_argument("-n", type=int, default=6000)
    pr.add_argument("--seed", type=int, default=0)
    pr.add_argument("--dense", type=int, default=4, help="P2M 代理的参考点密度倍数")
    pr.add_argument("--solvers", nargs="+", default=DEFAULT_SOLVERS,
                    choices=list(SOLVERS))
    pr.add_argument("--out", default=None, help="额外导出 CSV 到该路径")
    pr.add_argument("--json", default=None, help="导出 FieldMate 可核验的结果 JSON")
    pr.add_argument("--prereg", default=None, help="预注册文件路径，只记录摘要，不修改该文件")
    pr.add_argument("--experiment-id", default=None, help="写入结果 JSON 的实验标识")
    pr.set_defaults(func=cmd_run)

    pn = sub.add_parser("n2n", help="跑无标签 N2N 一致性协议")
    pn.add_argument("--shape", default="bumpy", choices=list(SHAPES))
    pn.add_argument("--noise", default="gaussian", choices=list(NOISE_MODELS))
    pn.add_argument("-n", type=int, default=6000)
    pn.add_argument("--seed", type=int, default=0)
    pn.add_argument("--solvers", nargs="+", default=DEFAULT_SOLVERS,
                    choices=list(SOLVERS))
    pn.set_defaults(func=cmd_n2n)

    pb = sub.add_parser("bv", help="跑多次独立观测的偏差-方差分解协议")
    pb.add_argument("--shape", default="bumpy", choices=list(SHAPES))
    pb.add_argument("--noise", default="realistic", choices=list(NOISE_MODELS))
    pb.add_argument("-n", type=int, default=3000)
    pb.add_argument("-k", type=int, default=3, help="独立观测次数 K (>=2)")
    pb.add_argument("--seed", type=int, default=0)
    pb.add_argument("--solvers", nargs="+", default=DEFAULT_SOLVERS,
                    choices=list(SOLVERS))
    pb.add_argument("--out", default=None, help="额外导出 CSV 到该路径")
    pb.set_defaults(func=cmd_bv)

    pg = sub.add_parser("protocol", help="主协议：只把带噪坐标交给求解器，用解析距离评分")
    pg.add_argument("--shape", default="sphere", choices=list(VERIFIED_SHAPES))
    pg.add_argument("--noise", default="gaussian", choices=list(NOISE_MODELS))
    pg.add_argument("-n", type=int, default=2000)
    pg.add_argument("--seed", type=int, default=7)
    pg.add_argument("--dense", type=int, default=4)
    pg.add_argument("--solvers", nargs="+", default=["none", "plane", "xyz_bilateral"],
                    choices=list(SOLVERS))
    pg.add_argument("--json", required=True, help="schema v2 结果路径")
    pg.add_argument("--prereg", default=None, help="预注册文件。实验 ID 和冻结条件以它为准")
    pg.add_argument("--experiment-id", default=None,
                    help="省略时使用预注册 id；没有预注册时默认 exp-pfdenoise-007")
    pg.set_defaults(func=cmd_protocol)

    pc = sub.add_parser("confirm", help="检查固定二次拟合的独立确认协议，不运行确认")
    pc.add_argument("--prereg", required=True, help="exp-pfdenoise-023 的预注册")
    pc.add_argument("--object-ledger", default=None,
                    help="仅做对象台账文件与摘要机械检查，不解除确认阻断")
    pc.add_argument("--measurement-manifest", default=None,
                    help="检查测量报告与协议、台账、源码及环境的内容绑定")
    pc.set_defaults(func=cmd_confirm)

    pp = sub.add_parser("confirm-plan", help="只读展开 023 工况并检查证据")
    pp.add_argument("--prereg", required=True)
    pp.add_argument("--object-ledger", default=None)
    pp.add_argument("--measurement-manifest", default=None)
    pp.set_defaults(func=cmd_confirm_plan)

    pm = sub.add_parser("matrix", help="按预注册 matrix 逐格跑基准并汇总")
    pm.add_argument("--prereg", required=True, help="含 matrix 的预注册 JSON")
    pm.add_argument("--out", required=True, help="结果目录，每格一个子目录")
    pm.add_argument("--fieldmate", default=None,
                    help="FieldMate 项目目录。给出后逐格核验；退出码 5 记为推翻，不是崩溃")
    pm.add_argument("--resume", action="store_true", help="仅恢复 manifest 匹配的运行")
    pm.add_argument("--retry-failed", action="store_true", help="恢复时重试失败格并保留旧结果")
    pm.set_defaults(func=cmd_matrix)

    pd = sub.add_parser("denoise", help="对输入 3D 文件 (.ply/.obj/.xyz) 运行去噪并导出")
    pd.add_argument("-i", "--input", required=True, help="输入 3D 点云或网格文件路径")
    pd.add_argument("-o", "--output", required=True, help="输出 3D 点云或网格文件路径")
    pd.add_argument("--solver", default="pf_ac_conserved", choices=list(SOLVERS),
                    help="去噪求解器名称（默认：pf_ac_conserved）")
    pd.set_defaults(func=cmd_denoise)

    pz = sub.add_parser("noise", help="打印各噪声模型的统计假设")
    pz.set_defaults(func=cmd_noise)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

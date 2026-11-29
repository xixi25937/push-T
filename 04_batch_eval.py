import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
LLM_LINE_RE = re.compile(
    r"\[(llm|vdm)\]\s+(\S+)\s+.*?done\s+\(in=(\?|\d+)(?:,\s*cache=(\?|\d+))?,\s*out=(\?|\d+),\s*([\d.]+)s\)"
)


def _to_int(val: str | None) -> int:
    return int(val) if val and val.isdigit() else 0


def parse_run_log(text: str) -> dict:
    """Aggregate LLM token usage and latency split into code vs VDM calls."""
    vdm_model = os.environ.get("VDM_MODEL", "claude-haiku-5-5")
    stats = {
        k: {"calls": 0, "in": 0, "cache": 0, "out": 0, "sec": 0.0}
        for k in ("code", "vdm")
    }
    for m in LLM_LINE_RE.finditer(text or ""):
        kind, tag, tok_in, tok_cache, tok_out, sec = m.groups()
        bucket = "vdm" if kind == "vdm" or (kind == "llm" and tag == vdm_model) else "code"
        s = stats[bucket]
        s["calls"] += 1
        s["in"] += _to_int(tok_in)
        s["cache"] += _to_int(tok_cache)
        s["out"] += _to_int(tok_out)
        s["sec"] += float(sec)
    stats["code"]["sec"] = round(stats["code"]["sec"], 1)
    stats["vdm"]["sec"] = round(stats["vdm"]["sec"], 1)
    return stats


def inspect_init_poses(seeds: list[int]) -> dict[int, dict]:
    """Read initial block/goal difficulty metrics for each seed before running agents."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    cap_gym = importlib.import_module("02_cap_gym")
    gym_env = cap_gym.PushTCaPGym(max_sim_steps=10)
    poses = {}
    try:
        for s in seeds:
            gym_env.reset(seed=s)
            blk = gym_env._pose(gym_env.env.unwrapped.tee)
            goal = gym_env._pose(gym_env.env.unwrapped.goal_tee)
            prog = gym_env._progress()
            dyaw = (goal["yaw"] - blk["yaw"] + math.pi) % (2 * math.pi) - math.pi
            poses[s] = {
                "init_dist": round(math.hypot(goal["x"] - blk["x"], goal["y"] - blk["y"]), 4),
                "init_dyaw": round(dyaw, 4),
                "init_dyaw_deg": round(math.degrees(dyaw), 1),
                "init_overlap": round(prog["overlap"], 4),
            }
    finally:
        gym_env.close()
    return poses


def run_one_seed(
    seed: int,
    init_info: dict,
    out_dir: Path,
    turns: int,
    steps_per_turn: int,
    seed_timeout: int,
    agent_script: str = "03_cap_agent_v4.py",
    extra_args: list[str] | None = None,
) -> dict:
    """Execute one isolated Push-T episode subprocess and return parsed metrics."""
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    summary_path = seed_dir / "summary.json"
    log_path = seed_dir / "run.log"

    t0 = time.monotonic()
    rc, error = 0, None
    if summary_path.exists() and log_path.exists():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        wall_sec = 0.0
    else:
        cmd = [
            sys.executable, "-u", str(ROOT / agent_script),
            "--seed", str(seed),
            "--turns", str(turns),
            "--steps-per-turn", str(steps_per_turn),
            "--out-dir", str(seed_dir),
            *(extra_args or []),
        ]
        try:
            proc = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=seed_timeout
            )
            log_text = proc.stdout or ""
            rc = proc.returncode
            if rc != 0:
                tail = " | ".join(log_text.strip().splitlines()[-3:])
                error = f"exit={rc}: {tail}" if tail else f"exit={rc}"
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            log_text = partial + f"\n[batch] TIMEOUT after {seed_timeout}s\n"
            rc, error = -1, f"timeout after {seed_timeout}s"
        log_path.write_text(log_text, encoding="utf-8")
        wall_sec = round(time.monotonic() - t0, 1)

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if not summary and not error:
        error = "missing summary.json"
    llm = parse_run_log(log_text)
    return {
        "seed": seed,
        **init_info,
        "success": bool(summary.get("success", False)),
        "ever_succeeded": summary.get("ever_succeeded"),
        "final_overlap": round(float(summary.get("final_overlap", 0.0)), 4),
        "peak_overlap": round(float(summary["peak_overlap"]), 4) if "peak_overlap" in summary else None,
        "stop_reason": summary.get("stop_reason"),
        "turns": int(summary.get("turns", 0)),
        "steps_used": int(summary.get("steps_used", 0)),
        "code_calls": llm["code"]["calls"],
        "code_in": llm["code"]["in"],
        "code_cache": llm["code"]["cache"],
        "code_out": llm["code"]["out"],
        "code_sec": llm["code"]["sec"],
        "vdm_calls": llm["vdm"]["calls"],
        "vdm_in": llm["vdm"]["in"],
        "vdm_out": llm["vdm"]["out"],
        "vdm_sec": llm["vdm"]["sec"],
        "wall_sec": wall_sec,
        "returncode": rc,
        "error": error,
        "summary_path": str(summary_path) if summary_path.exists() else None,
        "episode_video": summary.get("episode_video"),
        "log_path": str(log_path),
    }


def summarize_results(rows: list[dict]) -> dict:
    """Compute aggregate statistics across all evaluated seeds."""
    rows = sorted(rows, key=lambda r: r["seed"])
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    ov = [r["final_overlap"] for r in rows]
    turns_all = [r["turns"] for r in rows]
    steps_all = [r["steps_used"] for r in rows]
    return {
        "total_seeds": n,
        "success_count": len(succ),
        "success_rate": round(len(succ) / n, 4) if n else 0.0,
        "overlap_mean": round(statistics.mean(ov), 4) if ov else 0.0,
        "overlap_median": round(statistics.median(ov), 4) if ov else 0.0,
        "overlap_min": round(min(ov), 4) if ov else 0.0,
        "overlap_max": round(max(ov), 4) if ov else 0.0,
        "turns_mean_all": round(statistics.mean(turns_all), 2) if turns_all else 0.0,
        "turns_median_all": round(statistics.median(turns_all), 2) if turns_all else 0.0,
        "turns_mean_succ": round(statistics.mean(r["turns"] for r in succ), 2) if succ else None,
        "turns_median_succ": round(statistics.median(r["turns"] for r in succ), 2) if succ else None,
        "steps_mean_all": round(statistics.mean(steps_all), 1) if steps_all else 0.0,
        "steps_median_all": round(statistics.median(steps_all), 1) if steps_all else 0.0,
        "steps_mean_succ": round(statistics.mean(r["steps_used"] for r in succ), 1) if succ else None,
        "steps_median_succ": round(statistics.median(r["steps_used"] for r in succ), 1) if succ else None,
        "code_in_total": sum(r["code_in"] for r in rows),
        "code_cache_total": sum(r["code_cache"] for r in rows),
        "code_out_total": sum(r["code_out"] for r in rows),
        "code_out_mean": round(statistics.mean(r["code_out"] for r in rows), 1) if rows else 0.0,
        "vdm_out_total": sum(r["vdm_out"] for r in rows),
        "vdm_out_mean": round(statistics.mean(r["vdm_out"] for r in rows), 1) if rows else 0.0,
        "wall_sec_total": round(sum(r["wall_sec"] for r in rows), 1),
        "wall_sec_mean": round(statistics.mean(r["wall_sec"] for r in rows), 1) if rows else 0.0,
        "error_count": sum(1 for r in rows if r.get("error")),
    }


def format_report(rows: list[dict], agg: dict) -> str:
    """Format aggregate metrics and per-seed breakdown as Markdown."""
    rows = sorted(rows, key=lambda r: r["seed"])
    lines = [
        "# Push-T Batch Evaluation Report",
        "",
        "## Aggregate Metrics",
        "",
        f"- **Success**: {agg['success_count']}/{agg['total_seeds']} ({agg['success_rate'] * 100:.1f}%)",
        f"- **Final Overlap**: mean={agg['overlap_mean']:.4f}, median={agg['overlap_median']:.4f}, min={agg['overlap_min']:.4f}, max={agg['overlap_max']:.4f}",
        f"- **Turns (all / success)**: mean={agg['turns_mean_all']} / {agg['turns_mean_succ']}, median={agg['turns_median_all']} / {agg['turns_median_succ']}",
        f"- **Sim Steps (all / success)**: mean={agg['steps_mean_all']} / {agg['steps_mean_succ']}, median={agg['steps_median_all']} / {agg['steps_median_succ']}",
        f"- **Code LLM Tokens**: in={agg['code_in_total']}, cache={agg['code_cache_total']}, out={agg['code_out_total']} (mean {agg['code_out_mean']}/seed)",
        f"- **VDM Tokens**: out={agg['vdm_out_total']} (mean {agg['vdm_out_mean']}/seed)",
        f"- **Wall Time**: sum={agg['wall_sec_total']}s (mean {agg['wall_sec_mean']}s/seed), errors={agg['error_count']}",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | dist (m) | dyaw (deg) | ov0 | Success | Final Overlap | Turns | Steps | Code Out | Wall (s) | Error |",
        "| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        err = (r.get("error") or "-").replace("|", "/").replace("\n", " ")[:60]
        lines.append(
            f"| {r['seed']} | {r['init_dist']:.3f} | {r['init_dyaw_deg']:+.1f} | {r['init_overlap']:.4f} | "
            f"{'PASS' if r['success'] else 'FAIL'} | {r['final_overlap']:.4f} | {r['turns']} | {r['steps_used']} | "
            f"{r['code_out']} | {r['wall_sec']:.1f} | {err} |"
        )
    lines.append("")
    return "\n".join(lines)


def _self_check() -> None:
    sample_log = (
        "[llm] claude-haiku-5-5 ...... done (in=2636, out=802, 6.0s)\n"
        "[llm] gemini-4-neon(medium) ... done (in=11442, out=18702, 81.9s)\n"
        "[llm] gemini-4-neon(medium) ..... done (in=12729, cache=11443, out=12738, 59.0s)\n"
        "[vdm] claude-haiku-5-5 ...... done (in=?, out=550, 9.0s)\n"
        "[llm] claude-haiku-5-5-thinking(xhigh) ... done (in=5000, out=1000, 5.0s)\n"
    )
    parsed = parse_run_log(sample_log)
    assert parsed["code"] == {"calls": 3, "in": 29171, "cache": 11443, "out": 32440, "sec": 145.9}, parsed
    assert parsed["vdm"] == {"calls": 2, "in": 2636, "cache": 0, "out": 1352, "sec": 15.0}, parsed

    mock_rows = [
        {"seed": 1, "init_dist": 0.1, "init_dyaw": 0.5, "init_dyaw_deg": 28.6, "init_overlap": 0.2,
         "success": True, "final_overlap": 0.92, "turns": 2, "steps_used": 100,
         "code_in": 1000, "code_cache": 500, "code_out": 2000, "vdm_out": 400, "wall_sec": 60.0, "error": None},
        {"seed": 2, "init_dist": 0.2, "init_dyaw": -2.5, "init_dyaw_deg": -143.2, "init_overlap": 0.1,
         "success": False, "final_overlap": 0.40, "turns": 10, "steps_used": 1800,
         "code_in": 3000, "code_cache": 1500, "code_out": 6000, "vdm_out": 1200, "wall_sec": 300.0, "error": None},
    ]
    agg = summarize_results(mock_rows)
    assert agg["success_rate"] == 0.5 and agg["overlap_mean"] == 0.66, agg
    assert agg["code_out_total"] == 8000 and agg["turns_mean_succ"] == 2.0, agg
    assert "Per-Seed Results" in format_report(mock_rows, agg)
    print("BATCH_EVAL_SELF_CHECK_OK")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--steps-per-turn", type=int, default=200)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--agent", type=str, default="03_cap_agent_v4.py")
    p.add_argument("--agent-args", type=str, default="")
    p.add_argument("--seed-timeout", type=int, default=900)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()
    extra_args = shlex.split(args.agent_args) if args.agent_args else []

    if args.self_check:
        _self_check()
        return

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "outputs" / f"step4_batch_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[batch] agent={args.agent} args={extra_args} out_dir={out_dir} seeds={args.seeds} workers={args.workers}")

    init_poses = inspect_init_poses(args.seeds)
    for s in args.seeds:
        p0 = init_poses[s]
        print(f"[init] seed={s:2d} dist={p0['init_dist']:.3f}m dyaw={p0['init_dyaw_deg']:+6.1f}deg ov0={p0['init_overlap']:.4f}")

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                run_one_seed, s, init_poses[s], out_dir, args.turns, args.steps_per_turn, args.seed_timeout, args.agent, extra_args
            ): s
            for s in args.seeds
        }
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            status = "PASS" if r["success"] else "FAIL"
            print(
                f"[done] seed={r['seed']:2d} {status} ov={r['init_overlap']:.4f}->{r['final_overlap']:.4f} "
                f"turns={r['turns']} steps={r['steps_used']} code_out={r['code_out']} wall={r['wall_sec']:.1f}s"
                + (f" err={r['error']}" if r["error"] else "")
            )

    rows.sort(key=lambda r: r["seed"])
    agg = summarize_results(rows)
    (out_dir / "batch_summary.json").write_text(
        json.dumps({"aggregate": agg, "results": rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "report.md").write_text(format_report(rows, agg), encoding="utf-8")
    print(
        f"[batch] DONE: {agg['success_count']}/{agg['total_seeds']} ({agg['success_rate']*100:.1f}%), "
        f"mean_ov={agg['overlap_mean']:.4f}, code_out={agg['code_out_total']}, report={out_dir / 'report.md'}"
    )


if __name__ == "__main__":
    main()

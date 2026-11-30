import argparse
import ast
import importlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

cap_gym = importlib.import_module("02_cap_gym")
cap_v1 = importlib.import_module("03_cap_agent")
compile_skills = importlib.import_module("05_compile_skills")
from llm_client import chat

REQUIRED_SKILLS = {
    "get_pose_error",
    "safe_approach",
    "rotate_block_to_goal",
    "push_block_toward_goal",
    "fine_align_block",
    "align_block_to_goal",
}
ENPIRE_SYSTEM = (
    "You are an ENPIRE robotics skill-library scientist. Perform incremental, surgical edits "
    "to an existing unprivileged Python skill library based on rollout scoreboards and evolution history. "
    "Output ONLY executable Python code."
)


def _is_literal_default(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_literal_default(elt) for elt in node.elts)
    return False


def _check_defaults(tree: ast.Module) -> None:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            for d in defaults:
                if not _is_literal_default(d):
                    raise ValueError(f"Public skill {node.name}() uses non-literal default: {ast.unparse(d)}")


def evaluate_skill_library(
    code: str, dev_seeds: list[int], max_turns: int = 5, steps_per_turn: int = 200, strict_defaults: bool = True
) -> dict:
    """Validate skill code and roll out align_block_to_goal() across all dev_seeds."""
    names = compile_skills.validate_skill_code(code)
    missing = sorted(REQUIRED_SKILLS - set(names))
    if missing:
        raise ValueError(f"Missing required skill functions: {missing}")
    if strict_defaults:
        _check_defaults(ast.parse(code))

    total_steps = max_turns * steps_per_turn
    env = cap_gym.PushTCaPGym(max_sim_steps=total_steps, privileged=False)
    rows = []
    try:
        globs = compile_skills.load_skill_globals(code, env)
        align_fn = globs["align_block_to_goal"]
        fine_fn = globs["fine_align_block"]
        err_fn = globs["get_pose_error"]
        for s in dev_seeds:
            env.reset(seed=s)
            ov0 = float(env._progress()["overlap"])
            err, run_err, turns_used = {}, None, 0
            try:
                for t in range(1, max_turns + 1):
                    turns_used = t
                    env.max_sim_steps = min(total_steps, env.sim_steps + steps_per_turn)
                    if t == 1:
                        align_fn()
                    else:
                        cur = err_fn()
                        if isinstance(cur, dict) and cur.get("aligned"):
                            err = cur
                            break
                        if isinstance(cur, dict) and cur.get("dist", 1.0) <= 0.035 and abs(cur.get("dyaw", 1.0)) <= 0.30:
                            fine_fn()
                        else:
                            align_fn()
                    out = err_fn()
                    err = out if isinstance(out, dict) else {}
                    if err.get("aligned"):
                        break
            except Exception as exc:
                run_err = f"{type(exc).__name__}: {exc}"

            p = env._progress()
            blk = env._pose(env.env.unwrapped.tee)
            goal = env._pose(env.env.unwrapped.goal_tee)
            dist = math.hypot(goal["x"] - blk["x"], goal["y"] - blk["y"])
            dyaw = (goal["yaw"] - blk["yaw"] + math.pi) % (2.0 * math.pi) - math.pi
            aligned = bool(err.get("aligned", False))
            succ = bool(p["success"])
            rows.append({
                "seed": int(s),
                "ov0": round(ov0, 4),
                "ov_final": round(float(p["overlap"]), 4),
                "success": succ,
                "aligned": aligned,
                "false_aligned": bool(aligned and not succ),
                "dist": round(dist, 4),
                "dyaw": round(dyaw, 4),
                "est_iou": round(float(err["est_iou"]), 4) if isinstance(err.get("est_iou"), (int, float)) else None,
                "steps": int(env.sim_steps),
                "turns": int(turns_used),
                "ee_z": round(float(env.get_ee_pos()[2]), 4),
                "ok": run_err is None,
                "error": run_err,
            })
    finally:
        env.close()

    ovs = [r["ov_final"] for r in rows]
    succ_n = sum(r["success"] for r in rows)
    return {
        "total": len(rows),
        "success_count": succ_n,
        "success_rate": round(succ_n / len(rows), 4) if rows else 0.0,
        "false_aligned_count": sum(r["false_aligned"] for r in rows),
        "error_count": sum(not r["ok"] for r in rows),
        "mean_overlap": round(statistics.mean(ovs), 4) if ovs else 0.0,
        "median_overlap": round(statistics.median(ovs), 4) if ovs else 0.0,
        "min_overlap": round(min(ovs), 4) if ovs else 0.0,
        "mean_steps": round(statistics.mean(r["steps"] for r in rows), 1) if rows else 0.0,
        "per_seed": rows,
    }


def _seed_diff(cand: dict, best: dict) -> tuple[list[int], list[int]]:
    bmap = {r["seed"]: r for r in best.get("per_seed", [])}
    imp, reg = [], []
    for r in cand.get("per_seed", []):
        prev = bmap.get(r["seed"])
        if not prev:
            continue
        if (r["success"] and not prev["success"]) or (r["ov_final"] - prev["ov_final"] > 0.03):
            imp.append(r["seed"])
        elif (not r["success"] and prev["success"]) or (prev["ov_final"] - r["ov_final"] > 0.03):
            reg.append(r["seed"])
    return imp, reg


def should_keep(cand: dict, best: dict) -> tuple[bool, str]:
    """ENPIRE Keep/Revert gate: strictly require no regression in success_count and errors."""
    imp, reg = _seed_diff(cand, best)
    tag = f"(improved={imp}, regressed={reg})"
    if cand["error_count"] > 0:
        return False, f"REVERT: runtime errors={cand['error_count']} {tag}"
    if cand["success_count"] < best["success_count"]:
        return False, f"REVERT: success {cand['success_count']}/{cand['total']} < {best['success_count']}/{best['total']} {tag}"
    if cand["success_count"] > best["success_count"]:
        return True, f"KEEP: success {best['success_count']}->{cand['success_count']}, mean_ov {best['mean_overlap']:.4f}->{cand['mean_overlap']:.4f} {tag}"
    if cand["mean_overlap"] > best["mean_overlap"] + 0.002:
        return True, f"KEEP: same success ({cand['success_count']}), mean_ov +{cand['mean_overlap'] - best['mean_overlap']:.4f} {tag}"
    if cand["mean_overlap"] >= best["mean_overlap"] - 0.001 and cand["mean_steps"] < best["mean_steps"] * 0.90:
        return True, f"KEEP: same success, steps {best['mean_steps']:.1f}->{cand['mean_steps']:.1f} {tag}"
    if cand["mean_overlap"] >= best["mean_overlap"] - 0.001 and cand["false_aligned_count"] < best["false_aligned_count"]:
        return True, f"KEEP: same success, false_aligned {best['false_aligned_count']}->{cand['false_aligned_count']} {tag}"
    return False, f"REVERT: no sufficient gain (mean_ov {best['mean_overlap']:.4f}->{cand['mean_overlap']:.4f}, steps {best['mean_steps']:.1f}->{cand['mean_steps']:.1f}) {tag}"


def format_scoreboard(ev: dict) -> str:
    """Format aggregate metrics, per-seed outcomes, and highlighted bottlenecks."""
    lines = [
        f"Aggregate ({ev['total']} dev seeds): success={ev['success_count']}/{ev['total']} ({ev['success_rate']*100:.1f}%), "
        f"mean_ov={ev['mean_overlap']:.4f}, median_ov={ev['median_overlap']:.4f}, min_ov={ev['min_overlap']:.4f}, "
        f"false_aligned={ev['false_aligned_count']}, errors={ev['error_count']}, mean_steps={ev['mean_steps']:.1f}",
        "",
        "Per-seed results:",
    ]
    fails, false_al, slow = [], [], []
    for r in ev["per_seed"]:
        flag = "PASS" if r["success"] else "FAIL"
        iou_s = f" est_iou={r['est_iou']:.4f}" if r["est_iou"] is not None else ""
        err_s = f" ERR={r['error']}" if r["error"] else ""
        lines.append(
            f"  seed={r['seed']:2d} {flag} ov={r['ov0']:.4f}->{r['ov_final']:.4f} aligned={r['aligned']} "
            f"dist={r['dist']:.4f} dyaw={r['dyaw']:+.3f}{iou_s} steps={r['steps']:4d} turns={r['turns']} ee_z={r['ee_z']:.3f}{err_s}"
        )
        if not r["success"]:
            fails.append(r["seed"])
        if r["false_aligned"]:
            false_al.append(r["seed"])
        if r["steps"] >= 700:
            slow.append(r["seed"])
    lines.append(f"\nHighlights: failing_seeds={fails}, false_aligned_seeds={false_al}, slow_seeds(>=700steps)={slow}")
    return "\n".join(lines)


def _extract_hypothesis(code: str) -> str:
    for ln in code.splitlines():
        s = ln.strip()
        if s.startswith("# HYPOTHESIS:"):
            return s[len("# HYPOTHESIS:"):].strip()
    return "No # HYPOTHESIS comment provided"


def run_enpire(
    base_path: Path, out_path: Path, dev_seeds: list[int], iters: int, max_turns: int, steps_per_turn: int, run_dir: Path
) -> list[dict]:
    """Run closed-loop ENPIRE evolution with Keep/Revert selection over dev_seeds."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = run_dir / "ledger.json"
    if ledger_path.exists() and (run_dir / "iter0_eval.json").exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        kept_it = max((e["iter"] for e in ledger if e.get("status") in ("BASELINE", "KEEP")), default=0)
        best_code = out_path.read_text(encoding="utf-8") if out_path.exists() else base_path.read_text(encoding="utf-8")
        best_eval = json.loads((run_dir / f"iter{kept_it}_eval.json").read_text(encoding="utf-8"))
        start_iter = max((e["iter"] for e in ledger), default=0) + 1
        print(f"[enpire resume] from iter {start_iter} (best=iter{kept_it}, succ={best_eval['success_count']}/{best_eval['total']})")
    else:
        best_code = base_path.read_text(encoding="utf-8")
        (run_dir / "iter0_baseline.py").write_text(best_code, encoding="utf-8")
        best_eval = evaluate_skill_library(best_code, dev_seeds, max_turns=max_turns, steps_per_turn=steps_per_turn, strict_defaults=False)
        (run_dir / "iter0_eval.json").write_text(json.dumps(best_eval, indent=2), encoding="utf-8")
        print(f"[enpire iter0] {format_scoreboard(best_eval).splitlines()[0]}")

        ledger = [{
            "iter": 0, "status": "BASELINE", "hypothesis": f"Base {base_path.name}",
            "success_count": best_eval["success_count"], "total": best_eval["total"],
            "mean_overlap": best_eval["mean_overlap"], "mean_steps": best_eval["mean_steps"],
            "false_aligned_count": best_eval["false_aligned_count"], "error_count": best_eval["error_count"],
            "reason": "Initial baseline",
        }]
        ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        out_path.write_text(best_code.rstrip() + "\n", encoding="utf-8")
        start_iter = 1

    for it in range(start_iter, iters + 1):
        if best_eval["success_count"] == len(dev_seeds) and best_eval["mean_overlap"] >= 0.96:
            print(f"[enpire] Early stop at iter {it-1}: 100% pass & mean_ov >= 0.96")
            break
        hist_txt = "\n".join(
            f"- iter {e['iter']} [{e['status']}]: {e['hypothesis']} -> succ={e.get('success_count','?')}/{e.get('total','?')}, "
            f"mean_ov={e.get('mean_overlap','?')}, steps={e.get('mean_steps','?')} | {e['reason']}"
            for e in ledger
        )
        prompt = (
            f"ENPIRE Iteration {it}/{iters}: Evolve the current best unprivileged PushT-v1 skill library incrementally.\n\n"
            f"{cap_gym.PRIMITIVES_DOC_UNPRIVILEGED}\n"
            "Strict Evolution Rules:\n"
            "- Make FOCUSED, INCREMENTAL surgical improvements to Current Best Skill Library targeting the top 1-2 "
            "remaining failure, false-aligned, or slow-step bottlenecks in the scoreboard below.\n"
            "- DO NOT rewrite working functions from scratch or remove working overshoot/zero-crossing stops, dynamic "
            "yaw steering, or small micro-steps + back-off before lifting!\n"
            "- Do NOT create a separate private polish loop that only runs inside align_block_to_goal(). Merge all "
            "precision/micro-polish improvements directly into fine_align_block() (called by align_block_to_goal()), "
            "and put tighter stopping criteria / pure-geometry est_iou directly inside get_pose_error().\n"
            "- Rollout evaluation mirrors real agent usage: Turn 1 calls align_block_to_goal(), Turns 2+ call "
            "fine_align_block() directly when dist <= 0.035 and |dyaw| <= 0.30, and early stopping checks get_pose_error()['aligned'].\n"
            "- Keep all 6 required public function names: get_pose_error, safe_approach, rotate_block_to_goal, "
            "push_block_toward_goal, fine_align_block, align_block_to_goal.\n"
            "- Public signatures MUST use numeric literal defaults (e.g., z_push=0.020, z_safe=0.110), NEVER module "
            "constant names like z_push=Z_PUSH.\n"
            "- Strictly UNPRIVILEGED: NEVER use string literals 'overlap' or 'success' ANYWHERE in code (AST bans them). "
            "Never cap cumulative 'steps_used'; check only get_progress()['steps_left']. Zero hardcoded seed coordinates.\n"
            "- Put a single-line `# HYPOTHESIS: <what you changed and why>` comment on line 1. Output ONLY executable Python code.\n\n"
            f"## Current Rollout Scoreboard (best so far)\n{format_scoreboard(best_eval)}\n\n"
            f"## Evolution Ledger (learn from prior KEEP/REVERT outcomes)\n{hist_txt}\n\n"
            f"## Current Best Skill Library\n```python\n{best_code.strip()}\n```"
        )
        try:
            reply = chat([{"role": "user", "content": prompt}], system=ENPIRE_SYSTEM, max_tokens=32768)
        except RuntimeError as exc:
            if "HTTP 403" in str(exc) or any(tok in str(exc).lower() for tok in ("forbidden", "waf", "guard")):
                raise
            print(f"[enpire iter{it}] stream retry after: {exc}")
            time.sleep(10)
            reply = chat([{"role": "user", "content": prompt}], system=ENPIRE_SYSTEM, max_tokens=32768)
        cand_code = cap_v1.extract_code(reply)
        hyp = _extract_hypothesis(cand_code)
        (run_dir / f"iter{it}_candidate.py").write_text(cand_code.rstrip() + "\n", encoding="utf-8")

        try:
            cand_eval = evaluate_skill_library(cand_code, dev_seeds, max_turns=max_turns, steps_per_turn=steps_per_turn, strict_defaults=True)
        except Exception as exc:
            entry = {"iter": it, "status": "INVALID", "hypothesis": hyp, "reason": f"Validation error: {exc}"}
            ledger.append(entry)
            (run_dir / "ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
            print(f"[enpire iter{it}] INVALID: {exc}")
            continue

        (run_dir / f"iter{it}_eval.json").write_text(json.dumps(cand_eval, indent=2), encoding="utf-8")
        keep, reason = should_keep(cand_eval, best_eval)
        status = "KEEP" if keep else "REVERT"
        entry = {
            "iter": it, "status": status, "hypothesis": hyp,
            "success_count": cand_eval["success_count"], "total": cand_eval["total"],
            "mean_overlap": cand_eval["mean_overlap"], "mean_steps": cand_eval["mean_steps"],
            "false_aligned_count": cand_eval["false_aligned_count"], "error_count": cand_eval["error_count"],
            "reason": reason,
        }
        ledger.append(entry)
        (run_dir / "ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        print(f"[enpire iter{it}] {reason}")
        if keep:
            best_code, best_eval = cand_code, cand_eval
            out_path.write_text(best_code.rstrip() + "\n", encoding="utf-8")

    print("\n=== ENPIRE EVOLUTION SUMMARY ===")
    for e in ledger:
        print(f"  iter{e['iter']} [{e['status']:8s}] succ={e.get('success_count','-')}/{e.get('total','-')} ov={e.get('mean_overlap','-')} steps={e.get('mean_steps','-')} | {e['hypothesis'][:80]}")
    return ledger


def _self_check() -> None:
    b = {"total": 20, "success_count": 16, "error_count": 0, "mean_overlap": 0.9200, "mean_steps": 450.0, "per_seed": []}
    assert should_keep({**b, "success_count": 17, "mean_overlap": 0.9150}, b)[0]
    assert not should_keep({**b, "success_count": 15, "mean_overlap": 0.9500}, b)[0]
    assert not should_keep({**b, "error_count": 1}, b)[0]
    assert should_keep({**b, "mean_overlap": 0.9230}, b)[0]
    assert should_keep({**b, "mean_steps": 400.0}, b)[0]

    v1_code = (ROOT / "skill_library.py").read_text(encoding="utf-8")
    ev = evaluate_skill_library(v1_code, [1, 2], max_turns=5, steps_per_turn=200, strict_defaults=False)
    assert ev["total"] == 2 and ev["error_count"] == 0, ev
    try:
        evaluate_skill_library(v1_code, [1], max_turns=1, steps_per_turn=20, strict_defaults=True)
        raise AssertionError("Expected strict_defaults=True to reject Z_PUSH default in v1")
    except ValueError:
        pass
    print("ENPIRE_SELF_CHECK_OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-skill-lib", type=str, default=str(ROOT / "skill_library.py"))
    p.add_argument("--out", type=str, default=str(ROOT / "skill_library_enpire.py"))
    p.add_argument("--dev-seeds", type=int, nargs="+", default=list(range(1, 21)))
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--max-turns", type=int, default=5)
    p.add_argument("--steps-per-turn", type=int, default=200)
    p.add_argument("--run-dir", type=str, default=None)
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()

    if args.self_check:
        _self_check()
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        rdir = Path(args.run_dir) if args.run_dir else ROOT / "outputs" / f"enpire_evolve_{ts}"
        run_enpire(Path(args.base_skill_lib), Path(args.out), args.dev_seeds, args.iters, args.max_turns, args.steps_per_turn, rdir)

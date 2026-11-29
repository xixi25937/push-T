import argparse
import importlib
import inspect
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

cap_gym = importlib.import_module("02_cap_gym")
cap_v1 = importlib.import_module("03_cap_agent")
compile_skills = importlib.import_module("05_compile_skills")
from llm_client import chat

DEFAULT_FAIL_DIRS = [
    ROOT / "outputs" / "step4_v678_ds_haiku_20261129_011956" / "1_v6_full_skills" / "seed_16",
    ROOT / "outputs" / "step4_v678_ds_haiku_20261129_011956" / "2_v7_ensemble_k3" / "seed_11",
]
EVOLVE_SYSTEM = (
    "You are an ENPIRE robotics skill-library evolver. Diagnose cross-episode failures "
    "and synthesize an upgraded, general-purpose, unprivileged Python skill library. "
    "Output ONLY executable Python code."
)


def _vdm_head(vdm: str) -> str:
    lines = [ln.strip() for ln in (vdm or "").splitlines() if ln.strip()]
    return " | ".join(lines[:2])


def load_failure_dossier(fail_dirs: list[Path], max_stdout: int = 700) -> str:
    """Format failure summaries, code, stdout/errors, and VDM highlights for reflection."""
    sections = []
    for sdir in fail_dirs:
        summary = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
        parts = [
            f"### Failure Episode: seed={summary['seed']} ({sdir.parent.name}/{sdir.name}) | "
            f"turns={summary['turns']} steps={summary['steps_used']} "
            f"final_overlap={summary['final_overlap']:.4f} peak_overlap={summary['peak_overlap']:.4f} "
            f"stop_reason={summary['stop_reason']}"
        ]
        for h in summary.get("history", []):
            t = h["turn"]
            code_file = sdir / f"turn{t}_code.py"
            code_txt = code_file.read_text(encoding="utf-8").strip() if code_file.exists() else "<missing>"
            stdout = (h.get("stdout") or "").strip()
            if len(stdout) > max_stdout:
                stdout = stdout[:max_stdout] + "\n... [truncated]"
            parts.append(
                f"#### Turn {t} | ok={h['ok']} steps_used={h['steps_used']} "
                f"overlap={h['overlap_before']:.4f}->{h['overlap_after']:.4f} decision={h.get('decision')}\n"
                f"```python\n{code_txt}\n```\n"
                f"stdout:\n{stdout or '<empty>'}\n"
                f"error: {h.get('error') or 'None'}\n"
                f"vdm_summary: {_vdm_head(h.get('vdm', ''))}"
            )
        sections.append("\n\n".join(parts))
    return "\n\n---\n\n".join(sections)


def _pose_delta(gym_env, goal) -> tuple[float, float]:
    b = gym_env._pose(gym_env.env.unwrapped.tee)
    dist = math.hypot(goal["x"] - b["x"], goal["y"] - b["y"])
    abs_dyaw = abs((goal["yaw"] - b["yaw"] + math.pi) % (2.0 * math.pi) - math.pi)
    return dist, abs_dyaw


def _validate_and_bind(code: str, require_est_iou: bool = True) -> list[str]:
    names = compile_skills.validate_skill_code(code)
    gym_env = cap_gym.PushTCaPGym(max_sim_steps=200, privileged=False)
    try:
        loaded = compile_skills.load_skill_globals(code, gym_env)
        assert set(loaded) == set(names)
        for req in ("get_pose_error", "align_block_to_goal"):
            if req not in loaded:
                raise ValueError(f"Missing {req} in evolved skill library")
        p_dist = inspect.signature(loaded["align_block_to_goal"]).parameters.get("dist_tol")
        if p_dist is not None and isinstance(p_dist.default, (int, float)) and float(p_dist.default) > 0.005:
            raise ValueError("align_block_to_goal default dist_tol must be <= 0.005 to avoid stopping below 0.90 overlap")
        gym_env.reset(seed=1)
        gym_env.sim_steps = 800
        gym_env.max_sim_steps = 1000
        err0 = loaded["get_pose_error"]()
        if require_est_iou:
            est = err0.get("est_iou") if isinstance(err0, dict) else None
            if not isinstance(est, (int, float)) or not (0.0 <= float(est) <= 1.0):
                raise ValueError("get_pose_error() must return a valid float 'est_iou' in [0, 1]")
        g0 = gym_env._pose(gym_env.env.unwrapped.goal_tee)
        dist0, abs_dyaw0 = _pose_delta(gym_env, g0)
        loaded["align_block_to_goal"]()
        dist1, abs_dyaw1 = _pose_delta(gym_env, g0)
        steps = gym_env.sim_steps - 800
        if not (steps > 0 and (dist1 < dist0 - 0.015 or abs_dyaw1 < abs_dyaw0 - 0.25)):
            raise ValueError(
                f"Training smoke check (seed=1, turn-5 sim_steps=800, steps_left=200) showed no meaningful "
                f"alignment progress: dist {dist0:.4f}->{dist1:.4f}, |dyaw| {abs_dyaw0:.3f}->{abs_dyaw1:.3f}, steps={steps}"
            )
    finally:
        gym_env.close()
    return names


def _synthesize_and_write(messages: list[dict], out_path: Path, max_retries: int = 2, tag: str = "evolve") -> str:
    code, names = "", []
    for attempt in range(max_retries + 1):
        reply = chat(messages, system=EVOLVE_SYSTEM, max_tokens=32768)
        code = cap_v1.extract_code(reply)
        try:
            names = _validate_and_bind(code)
            break
        except (SyntaxError, ValueError, AssertionError) as exc:
            if attempt >= max_retries:
                raise
            if not reply.strip():
                messages.append({
                    "role": "user",
                    "content": "Previous output was empty due to token exhaustion; keep reasoning brief and output ONLY concise executable Python code.",
                })
            else:
                messages.append({"role": "assistant", "content": reply})
                messages.append({
                    "role": "user",
                    "content": f"Validation failed with error: {exc}\nFix the code to satisfy all requirements and output ONLY executable Python code.",
                })

    out_path.write_text(code.rstrip() + "\n", encoding="utf-8")
    _, skill_doc = compile_skills.extract_skill_doc(code)
    print(f"[{tag}] saved {len(names)} evolved skills to {out_path}:\n{skill_doc}")
    return code


def repair_skill_file(path: Path, max_retries: int = 2) -> str:
    """Fix only failing validation checks in an existing skill library via LLM."""
    code = path.read_text(encoding="utf-8")
    try:
        _validate_and_bind(code)
        print(f"[repair] already valid: {path}")
        return code
    except (SyntaxError, ValueError, AssertionError) as exc:
        err = str(exc)

    prompt = (
        f"Fix the failing validation error in {path.name} with the minimal necessary change.\n\n"
        f"{cap_gym.PRIMITIVES_DOC_UNPRIVILEGED}\n"
        "Important Notes:\n"
        "- In get_progress(), 'steps_used' is cumulative episode-wide across turns (up to ~2000), while 'steps_left' "
        "is the remaining budget. Check ONLY 'steps_left', NEVER cap 'steps_used'.\n"
        "- Preserve all working code, numeric literal defaults in public signatures, geometric 'est_iou', and zero "
        "string literals 'overlap' or 'success'. Output ONLY executable Python code.\n\n"
        f"Validation error:\n{err}\n\n"
        f"Current {path.name}:\n```python\n{code.strip()}\n```"
    )
    return _synthesize_and_write([{"role": "user", "content": prompt}], path, max_retries=max_retries, tag="repair")


def evolve_skills(base_path: Path, fail_dirs: list[Path], out_path: Path, max_retries: int = 2) -> str:
    """Reflect on failed episodes and evolve base_path into an upgraded skill library."""
    base_code = base_path.read_text(encoding="utf-8")
    dossier = load_failure_dossier(fail_dirs)
    prompt = (
        "Task: Perform ENPIRE cross-episode failure reflection on ManiSkill3 PushT-v1 and evolve "
        "the current unprivileged skill library into an upgraded, general-purpose version.\n\n"
        f"{cap_gym.PRIMITIVES_DOC_UNPRIVILEGED}\n"
        "Strict Requirements:\n"
        "- Diagnose the general root causes evidenced in the failure dossiers below and upgrade the "
        "skills so they generalize across arbitrary seeds (ZERO hardcoded seed coordinates).\n"
        "- Preserve working mechanics from the base library (do not remove working free-space-approach-"
        "until-contact before closed-loop stall detection) while fixing the failure modes shown in the dossiers.\n"
        "- get_pose_error() must compute a pure-geometry unprivileged 'est_iou' float in [0.0, 1.0] from "
        "the documented T-block geometry (bar 0.20x0.05, stem 0.05x0.15, com_y=0.0375, e.g., 2D point-grid "
        "sampling of block vs goal) and keep tight alignment defaults (dist_tol <= 0.004, yaw_tol <= 0.025, "
        "and align_block_to_goal dist_tol <= 0.004, yaw_tol <= 0.025).\n"
        "- Every approach/push helper MUST check the reached/clear-descent flag returned by approach and actively "
        "fall back to alternate reachable standoffs/angles/smaller radii when descent fails (not reached) "
        "instead of discarding the flag.\n"
        "- Target the UNPRIVILEGED environment: get_progress() returns ONLY {'steps_used': int, 'steps_left': int}. "
        "NEVER use string literals 'overlap' or 'success' ANYWHERE in the code (not even as dict keys — "
        "AST validation rejects those literals; use keys like 'est_iou' or 'aligned' if returning geometric estimates).\n"
        "- Public function signatures MUST use numeric literal defaults (e.g., z_push=0.020, z_safe=0.110), "
        "NEVER module constant names like z_push=Z_PUSH, because only public functions are exposed in the caller namespace.\n"
        "- Produce 4 to 7 reusable top-level public functions using ONLY the 5 primitives, math, and numpy as np; "
        "private helpers start with '_'; no top-level execution statements; every loop checks get_progress()['steps_left'] (never cap cumulative steps_used).\n"
        "- Keep concise 1-2 line docstrings explaining parameters and returned fields so callers can compose them accurately.\n"
        "- Keep code concise (~220-320 lines) so it finishes comfortably within the token budget.\n"
        "- Output ONLY executable Python code.\n\n"
        f"## Current Skill Library ({base_path.name})\n```python\n{base_code.strip()}\n```\n\n"
        f"## Failure Episode Dossiers\n{dossier}"
    )

    return _synthesize_and_write([{"role": "user", "content": prompt}], out_path, max_retries=max_retries, tag="evolve")


def _self_check() -> None:
    dossier = load_failure_dossier(DEFAULT_FAIL_DIRS)
    assert "seed=16" in dossier and "Turn 5" in dossier, "Missing seed=16 turns in dossier"
    assert "seed=11" in dossier and "final_overlap=0.8691" in dossier, "Missing seed=11 metadata in dossier"

    good = (
        "import math\n"
        "def get_pose_error(dist_tol=0.004, yaw_tol=0.03):\n"
        '    """Return pose error and alignment flag."""\n'
        "    return {'dist': 0.0, 'dyaw': 0.0, 'aligned': True, 'est_iou': 1.0}\n"
        "def safe_approach(x, y, z_push=0.020, z_safe=0.110):\n"
        '    """Approach with numeric defaults."""\n'
        "    return get_ee_pos(), get_progress()['steps_left'] > 0\n"
    )
    assert compile_skills.validate_skill_code(good) == ["get_pose_error", "safe_approach"]

    bad = (
        "def a(z_push=0.020):\n"
        '    """Uses banned key literal."""\n'
        "    return {'overlap': 0.9}\n"
        "def b():\n"
        '    """Helper."""\n'
        "    return 1\n"
    )
    try:
        compile_skills.validate_skill_code(bad)
        raise AssertionError("Expected ValueError for banned 'overlap' literal")
    except ValueError:
        pass

    v1_names = _validate_and_bind((ROOT / "skill_library.py").read_text(encoding="utf-8"), require_est_iou=False)
    assert "align_block_to_goal" in v1_names

    noop = (
        "def get_pose_error(dist_tol=0.004, yaw_tol=0.020):\n"
        '    """Read pose error."""\n'
        "    return {'dist': 1.0, 'dyaw': 0.0, 'aligned': False, 'est_iou': 0.0}\n"
        "def align_block_to_goal(dist_tol=0.004, yaw_tol=0.020):\n"
        '    """No-op stub."""\n'
        "    return get_pose_error()\n"
    )
    for snippet, req_iou, expected_err in (
        (noop, True, "no meaningful alignment progress"),
        (noop.replace(", 'est_iou': 0.0", ""), True, "est_iou"),
    ):
        try:
            _validate_and_bind(snippet, require_est_iou=req_iou)
            raise AssertionError(f"Expected ValueError ({expected_err})")
        except ValueError as exc:
            assert expected_err in str(exc), str(exc)
    print("SKILL_EVOLVER_SELF_CHECK_OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-skill-lib", type=str, default=str(ROOT / "skill_library.py"))
    p.add_argument("--fail-dirs", nargs="+", default=[str(d) for d in DEFAULT_FAIL_DIRS])
    p.add_argument("--out", type=str, default=str(ROOT / "skill_library_v2.py"))
    p.add_argument("--repair", action="store_true")
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()

    if args.self_check:
        _self_check()
    elif args.repair:
        repair_skill_file(Path(args.out))
    else:
        evolve_skills(Path(args.base_skill_lib), [Path(d) for d in args.fail_dirs], Path(args.out))

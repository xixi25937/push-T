import argparse
import importlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

cap_gym = importlib.import_module("02_cap_gym")
cap_v1 = importlib.import_module("03_cap_agent")
from llm_client import chat


def build_prompt_v2(privileged=True) -> str:
    base = cap_v1.build_initial_prompt()
    if not privileged:
        base = base.replace(cap_gym.PRIMITIVES_DOC, cap_gym.PRIMITIVES_DOC_UNPRIVILEGED)
    return base + "\n- No other constants, functions, or variables are pre-defined; define any numeric bounds yourself."


def run_exp2(seed=0, max_sim_steps=800, save_dir=None, live_view=False, privileged=True) -> dict:
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(save_dir) if save_dir is not None else ROOT / "outputs" / f"step3_exp2_seed{seed}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    reply = chat([{"role": "user", "content": build_prompt_v2(privileged=privileged)}], system=cap_v1.SYSTEM_PROMPT)
    code = cap_v1.extract_code(reply)
    (out_dir / "turn1_code.py").write_text(code + "\n", encoding="utf-8")

    gym_env = cap_gym.PushTCaPGym(max_sim_steps=max_sim_steps, live_view=live_view, privileged=privileged)
    try:
        res = gym_env.run_code(code, seed=seed, save_dir=out_dir, run_name="turn1")
    finally:
        gym_env.close()

    print(
        f"ok={res['ok']}, success={res['success']}, steps={res['steps_used']}, "
        f"overlap={res['overlap_before']:.4f}->{res['overlap_after']:.4f}"
    )
    print(f"saved: {out_dir / 'turn1_code.py'} | {res['video_path']}")
    if res["stdout"].strip():
        print("stdout:\n" + res["stdout"].rstrip())
    if res["error"]:
        print("error:\n" + res["error"].rstrip())

    summary = {
        "seed": seed,
        "privileged": privileged,
        "turns": 1,
        "success": res["success"],
        "ever_succeeded": res["success"],
        "final_overlap": res["overlap_after"],
        "peak_overlap": res["overlap_after"],
        "stop_reason": "single_turn",
        "steps_used": res["steps_used"],
        "output_dir": str(out_dir),
        "episode_video": res["video_path"],
        "history": [{
            "turn": 1, "ok": res["ok"], "success": res["success"],
            "overlap_before": res["overlap_before"], "overlap_after": res["overlap_after"],
            "steps_used": res["steps_used"], "stdout": res["stdout"],
            "error": res["error"], "video_path": res["video_path"],
        }],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--turns", type=int, default=1)
    p.add_argument("--steps-per-turn", type=int, default=800)
    p.add_argument("--max-steps", type=int, default=800)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--unprivileged", action="store_true")
    p.add_argument("--view", action="store_true")
    args = p.parse_args()

    res = run_exp2(
        seed=args.seed,
        max_sim_steps=args.max_steps,
        save_dir=args.out_dir,
        live_view=args.view,
        privileged=not args.unprivileged,
    )
    out_dir = Path(res["video_path"]).parent
    for name in ("turn1_code.py", "turn1.mp4", "summary.json"):
        f = out_dir / name
        assert f.exists() and f.stat().st_size > 0, f"Missing {f}"

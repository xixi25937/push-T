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
cap_v2 = importlib.import_module("03_cap_agent_v2")
from llm_client import chat, chat_vision


def describe_initial_scene(frame) -> str:
    """Ask the VLM for an objective description of the initial tabletop scene."""
    prompt = (
        "Goal: push the red T-shaped block into the gray target T-shaped region so that overlap >= 0.90.\n"
        "Describe the initial state of the environment with the goal of the task in mind. "
        "Provide objective visual information (positions, orientations, clearance) and no assumptions. "
        "Do NOT write any code."
    )
    return chat_vision(prompt, [frame], max_tokens=512).strip()


def run_exp3(seed=0, max_sim_steps=800, save_dir=None, live_view=False, privileged=True) -> dict:
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(save_dir) if save_dir is not None else ROOT / "outputs" / f"step3_exp3_seed{seed}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    gym_env = cap_gym.PushTCaPGym(max_sim_steps=max_sim_steps, live_view=live_view, privileged=privileged)
    try:
        gym_env.reset(seed=seed)
        frame0 = gym_env.render_frame()
        scene_desc = describe_initial_scene(frame0)
        (out_dir / "initial_vdm.txt").write_text(scene_desc + "\n", encoding="utf-8")
        print("[initial_vdm]\n" + scene_desc)

        prompt = cap_v2.build_prompt_v2(privileged=privileged) + "\n\nInitial visual observation of the scene:\n" + scene_desc
        reply = chat([{"role": "user", "content": prompt}], system=cap_v1.SYSTEM_PROMPT)
        code = cap_v1.extract_code(reply)
        (out_dir / "turn1_code.py").write_text(code + "\n", encoding="utf-8")

        res = gym_env.run_code(code, seed=None, save_dir=out_dir, run_name="turn1")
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

    res = run_exp3(
        seed=args.seed,
        max_sim_steps=args.max_steps,
        save_dir=args.out_dir,
        live_view=args.view,
        privileged=not args.unprivileged,
    )
    out_dir = Path(res["video_path"]).parent
    for name in ("initial_vdm.txt", "turn1_code.py", "turn1.mp4", "summary.json"):
        f = out_dir / name
        assert f.exists() and f.stat().st_size > 0, f"Missing {f}"

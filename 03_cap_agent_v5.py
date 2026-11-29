import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

cap_gym = importlib.import_module("02_cap_gym")
cap_v1 = importlib.import_module("03_cap_agent")
cap_v2 = importlib.import_module("03_cap_agent_v2")
cap_v3 = importlib.import_module("03_cap_agent_v3")
cap_v4 = importlib.import_module("03_cap_agent_v4")
from llm_client import chat


def format_state_v5(gym_env) -> str:
    """Read objective sensor poses only (strictly unprivileged: no overlap/success)."""
    ee = gym_env._ee()
    blk = gym_env._pose(gym_env.env.unwrapped.tee)
    goal = gym_env._pose(gym_env.env.unwrapped.goal_tee)
    dx, dy = goal["x"] - blk["x"], goal["y"] - blk["y"]
    dyaw = (goal["yaw"] - blk["yaw"] + math.pi) % (2 * math.pi) - math.pi
    return (
        f"- ee_pos: ({ee[0]:.4f}, {ee[1]:.4f}, {ee[2]:.4f})\n"
        f"- block_pose: x={blk['x']:.4f}, y={blk['y']:.4f}, z={blk['z']:.4f}, yaw={blk['yaw']:.4f} rad\n"
        f"- goal_pose:  x={goal['x']:.4f}, y={goal['y']:.4f}, z={goal['z']:.4f}, yaw={goal['yaw']:.4f} rad\n"
        f"- delta (goal - block): dx={dx:+.4f}, dy={dy:+.4f}, dist={math.hypot(dx, dy):.4f}, dyaw={dyaw:+.4f} rad\n"
        f"- steps_used: {gym_env.sim_steps}"
    )


def build_turn1_prompt_v5(state_text: str, scene_desc: str, max_turns: int, steps_per_turn: int) -> str:
    base = cap_v2.build_prompt_v2().replace(cap_gym.PRIMITIVES_DOC, cap_gym.PRIMITIVES_DOC_UNPRIVILEGED)
    return (
        base
        + f"\n- Multi-turn loop: up to {max_turns} turns ({steps_per_turn} sim steps per turn via get_progress()['steps_left']).\n"
        "- After each turn executes, stdout, stderr, sensor poses, and a before/after visual description are returned so you can refine from the current state.\n"
        "- Ground-truth overlap/success values are NOT provided; judge completion from block/goal poses and visual feedback, and respond 'FINISH' once aligned.\n\n"
        f"Initial sensor state:\n{state_text}\n\n"
        f"Initial visual observation of the scene:\n{scene_desc}"
    )


def build_feedback_prompt_v5(
    code: str, res: dict, state_text: str, vdm_text: str, turn: int, max_turns: int, total_steps: int
) -> str:
    err = (res["error"] or "(none)").strip()
    out = res["stdout"].strip() or "(empty)"
    return (
        f"Turn {turn}/{max_turns} executed:\n```python\n{code}\n```\n"
        f"Steps used: {res['steps_used']} / {total_steps}\n"
        f"Current sensor state:\n{state_text}\n"
        f"stdout:\n```\n{out}\n```\nstderr:\n```\n{err}\n```\n"
        f"Visual difference (before vs after this turn):\n{vdm_text}\n\n"
        "Based on the output, errors, and visual observation, respond with EXACTLY ONE of:\n"
        "- 'REGENERATE' followed immediately by new Python code in ```python ... ``` to continue from the current state.\n"
        "- 'FINISH' if the task appears complete."
    )


def run_exp5(seed=0, max_turns=10, steps_per_turn=200, save_dir=None, live_view=False) -> dict:
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(save_dir) if save_dir is not None else ROOT / "outputs" / f"step3_exp5_seed{seed}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps = max_turns * steps_per_turn
    history, summary, stop_reason = [], None, "empty_code"

    gym_env = cap_gym.PushTCaPGym(max_sim_steps=total_steps, live_view=live_view, privileged=False)
    if live_view:
        print("[view] GUI window may appear unresponsive while waiting for LLM responses; omit --view and watch episode.mp4 for smooth runs.")
    try:
        gym_env.reset(seed=seed)
        frame0 = gym_env.render_frame()
        scene_desc = cap_v3.describe_initial_scene(frame0)
        (out_dir / "initial_vdm.txt").write_text(scene_desc + "\n", encoding="utf-8")
        print("[initial_vdm]\n" + scene_desc)

        messages = [{"role": "user", "content": build_turn1_prompt_v5(format_state_v5(gym_env), scene_desc, max_turns, steps_per_turn)}]
        reply = chat(messages, system=cap_v1.SYSTEM_PROMPT)
        messages.append({"role": "assistant", "content": reply})
        code = cap_v1.extract_code(reply)

        for turn in range(1, max_turns + 1):
            if not code.strip():
                stop_reason = "empty_code"
                break
            (out_dir / f"turn{turn}_code.py").write_text(code + "\n", encoding="utf-8")
            gym_env.max_sim_steps = min(total_steps, gym_env.sim_steps + steps_per_turn)
            res = gym_env.run_code(code, seed=None, save_dir=out_dir, run_name=f"turn{turn}")
            print(
                f"[turn {turn}] ok={res['ok']}, gt_success={res['success']}, "
                f"steps={res['steps_used']}, gt_overlap={res['overlap_before']:.4f}->{res['overlap_after']:.4f}"
            )
            vdm_text = cap_v4.describe_visual_diff(res["frame_before"], res["frame_after"])
            (out_dir / f"turn{turn}_vdm.txt").write_text(vdm_text + "\n", encoding="utf-8")
            print(f"[turn {turn} vdm] {vdm_text.splitlines()[0][:140]}")

            entry = {
                "turn": turn, "ok": res["ok"], "success": res["success"],
                "overlap_before": res["overlap_before"], "overlap_after": res["overlap_after"],
                "steps_used": res["steps_used"], "stdout": res["stdout"],
                "error": res["error"], "vdm": vdm_text, "decision": None, "video_path": res["video_path"],
            }
            history.append(entry)
            if turn == max_turns:
                stop_reason = "max_turns"
                break
            if gym_env.sim_steps >= total_steps:
                stop_reason = "step_budget"
                break

            messages.append({
                "role": "user",
                "content": build_feedback_prompt_v5(code, res, format_state_v5(gym_env), vdm_text, turn, max_turns, total_steps),
            })
            reply = chat(messages, system=cap_v1.SYSTEM_PROMPT)
            messages.append({"role": "assistant", "content": reply})
            decision, new_code = cap_v4.parse_decision(reply)
            entry["decision"] = decision
            print(f"[turn {turn}] decision={decision}")
            if decision != "regenerate":
                print(f"[turn {turn} raw_reply] {reply[:240]!r}")
            if decision != "regenerate" or not new_code:
                stop_reason = "finish" if decision == "finish" else "empty_code"
                break
            code = new_code
    finally:
        gym_env.close()
        if history:
            episode_video = cap_v4.stitch_videos([h["video_path"] for h in history if h["video_path"]], out_dir / "episode.mp4")
            last = history[-1]
            summary = {
                "seed": seed,
                "privileged": False,
                "turns": len(history),
                "success": last["success"],
                "ever_succeeded": any(h["success"] for h in history),
                "final_overlap": last["overlap_after"],
                "peak_overlap": max(h["overlap_after"] for h in history),
                "stop_reason": stop_reason,
                "steps_used": last["steps_used"],
                "output_dir": str(out_dir),
                "episode_video": episode_video,
                "history": history,
            }
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"FINAL: turns={summary['turns']}, success={summary['success']}, ever={summary['ever_succeeded']}, "
                f"overlap={summary['final_overlap']:.4f} (peak={summary['peak_overlap']:.4f}), "
                f"stop={stop_reason}, steps={summary['steps_used']}, video={episode_video}"
            )

    return summary or {
        "seed": seed, "privileged": False, "turns": 0, "success": False, "ever_succeeded": False,
        "final_overlap": 0.0, "peak_overlap": 0.0, "stop_reason": stop_reason, "steps_used": 0,
        "output_dir": str(out_dir), "episode_video": None, "history": [],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--steps-per-turn", type=int, default=200)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--view", action="store_true")
    args = p.parse_args()

    summary = run_exp5(
        seed=args.seed,
        max_turns=args.turns,
        steps_per_turn=args.steps_per_turn,
        save_dir=args.out_dir,
        live_view=args.view,
    )
    out_dir = Path(summary["output_dir"])
    for name in ("initial_vdm.txt", "turn1_code.py", "turn1_vdm.txt", "turn1.mp4", "episode.mp4", "summary.json"):
        f = out_dir / name
        assert f.exists() and f.stat().st_size > 0, f"Missing {f}"

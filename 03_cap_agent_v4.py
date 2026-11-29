import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import time

import imageio.v2 as imageio

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

cap_gym = importlib.import_module("02_cap_gym")
cap_v1 = importlib.import_module("03_cap_agent")
cap_v2 = importlib.import_module("03_cap_agent_v2")
cap_v3 = importlib.import_module("03_cap_agent_v3")
from llm_client import chat, chat_vision


def describe_visual_diff(frame_before, frame_after) -> str:
    """Ask the VLM to compare before/after images objectively without writing code."""
    prompt = (
        "Goal: push the red T-shaped block into the gray target T-shaped region so that overlap >= 0.90.\n"
        "Compare Image 1 (previous state) and Image 2 (current state). Objectively describe how the red T-block "
        "moved and rotated, where the robot arm is now, and whether overlap >= 0.90 appears reached. Do NOT write code."
    )
    return chat_vision(prompt, [frame_before, frame_after], max_tokens=512).strip()


def parse_decision(text: str) -> tuple[str, str | None]:
    if not text or not text.strip():
        return "finish", None
    up = text.upper()
    if "REGENERATE" in up:
        idx = up.find("REGENERATE") + len("REGENERATE")
        code = cap_v1.extract_code(text[idx:])
        if code.strip():
            return "regenerate", code
    if text.strip().upper().startswith("FINISH"):
        return "finish", None
    if "```" in text:
        code = cap_v1.extract_code(text)
        if code.strip():
            return "regenerate", code
    if any(k in text for k in ("move_ee(", "get_block_pose(", "align_block_to_goal(", "rotate_block_to_goal(", "push_block_toward_goal(", "fine_align_block(")):
        return "regenerate", text.strip()
    return "finish", None


def format_state(gym_env) -> str:
    """Read objective sensor poses without consuming sim_steps or call budget."""
    ee = gym_env._ee()
    blk = gym_env._pose(gym_env.env.unwrapped.tee)
    goal = gym_env._pose(gym_env.env.unwrapped.goal_tee)
    prog = gym_env._progress()
    dx, dy = goal["x"] - blk["x"], goal["y"] - blk["y"]
    dyaw = (goal["yaw"] - blk["yaw"] + math.pi) % (2 * math.pi) - math.pi
    return (
        f"- ee_pos: ({ee[0]:.4f}, {ee[1]:.4f}, {ee[2]:.4f})\n"
        f"- block_pose: x={blk['x']:.4f}, y={blk['y']:.4f}, z={blk['z']:.4f}, yaw={blk['yaw']:.4f} rad\n"
        f"- goal_pose:  x={goal['x']:.4f}, y={goal['y']:.4f}, z={goal['z']:.4f}, yaw={goal['yaw']:.4f} rad\n"
        f"- delta (goal - block): dx={dx:+.4f}, dy={dy:+.4f}, dist={math.hypot(dx, dy):.4f}, dyaw={dyaw:+.4f} rad\n"
        f"- progress: overlap={prog['overlap']:.4f}, success={prog['success']}, total_steps={prog['steps_used']}"
    )


def build_turn1_prompt(state_text: str, scene_desc: str, max_turns: int, steps_per_turn: int) -> str:
    return (
        cap_v2.build_prompt_v2()
        + f"\n- Multi-turn loop: up to {max_turns} turns ({steps_per_turn} sim steps per turn via get_progress()['steps_left']).\n"
        "- After each turn executes, stdout, stderr, sensor poses, and a before/after visual description are returned so you can refine from the current state.\n\n"
        f"Initial sensor state:\n{state_text}\n\n"
        f"Initial visual observation of the scene:\n{scene_desc}"
    )


def build_feedback_prompt(code: str, res: dict, state_text: str, vdm_text: str, turn: int, max_turns: int) -> str:
    err = (res["error"] or "(none)").strip()
    out = res["stdout"].strip() or "(empty)"
    return (
        f"Turn {turn}/{max_turns} executed:\n```python\n{code}\n```\n"
        f"Progress: overlap {res['overlap_before']:.4f} -> {res['overlap_after']:.4f}, "
        f"success={res['success']}, total_steps={res['steps_used']}\n"
        f"Current sensor state:\n{state_text}\n"
        f"stdout:\n```\n{out}\n```\nstderr:\n```\n{err}\n```\n"
        f"Visual difference (before vs after this turn):\n{vdm_text}\n\n"
        "Based on the output, errors, and visual observation, respond with EXACTLY ONE of:\n"
        "- 'REGENERATE' followed immediately by new Python code in ```python ... ``` to continue from the current state.\n"
        "- 'FINISH' if the task appears complete."
    )


def stitch_videos(video_paths, out_path, fps=20) -> str | None:
    """Concatenate per-turn mp4 clips into one continuous episode video."""
    frames = []
    for p in video_paths:
        if not p or not Path(p).exists():
            continue
        with imageio.get_reader(str(p)) as reader:
            clip = [f for f in reader]
        if clip:
            frames.extend(clip[1:] if frames else clip)
    if not frames:
        return None
    imageio.mimsave(str(out_path), frames, fps=fps)
    return str(out_path)


def run_exp4(seed=0, max_turns=10, steps_per_turn=200, save_dir=None, live_view=False) -> dict:
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(save_dir) if save_dir is not None else ROOT / "outputs" / f"step3_exp4_seed{seed}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps = max_turns * steps_per_turn
    history, summary = [], None

    gym_env = cap_gym.PushTCaPGym(max_sim_steps=total_steps, live_view=live_view)
    if live_view:
        print("[view] GUI window may appear unresponsive while waiting for LLM responses; omit --view and watch episode.mp4 for smooth runs.")
    try:
        gym_env.reset(seed=seed)
        frame0 = gym_env.render_frame()
        scene_desc = cap_v3.describe_initial_scene(frame0)
        (out_dir / "initial_vdm.txt").write_text(scene_desc + "\n", encoding="utf-8")
        print("[initial_vdm]\n" + scene_desc)

        messages = [{"role": "user", "content": build_turn1_prompt(format_state(gym_env), scene_desc, max_turns, steps_per_turn)}]
        reply = chat(messages, system=cap_v1.SYSTEM_PROMPT)
        messages.append({"role": "assistant", "content": reply})
        code = cap_v1.extract_code(reply)

        for turn in range(1, max_turns + 1):
            if not code.strip():
                break
            (out_dir / f"turn{turn}_code.py").write_text(code + "\n", encoding="utf-8")
            gym_env.max_sim_steps = min(total_steps, gym_env.sim_steps + steps_per_turn)
            res = gym_env.run_code(code, seed=None, save_dir=out_dir, run_name=f"turn{turn}")
            print(
                f"[turn {turn}] ok={res['ok']}, success={res['success']}, "
                f"steps={res['steps_used']}, overlap={res['overlap_before']:.4f}->{res['overlap_after']:.4f}"
            )
            vdm_text = describe_visual_diff(res["frame_before"], res["frame_after"])
            (out_dir / f"turn{turn}_vdm.txt").write_text(vdm_text + "\n", encoding="utf-8")
            print(f"[turn {turn} vdm] {vdm_text.splitlines()[0][:140]}")

            entry = {
                "turn": turn, "ok": res["ok"], "success": res["success"],
                "overlap_before": res["overlap_before"], "overlap_after": res["overlap_after"],
                "steps_used": res["steps_used"], "stdout": res["stdout"],
                "error": res["error"], "vdm": vdm_text, "decision": None, "video_path": res["video_path"],
            }
            history.append(entry)
            if res["success"] or turn == max_turns or gym_env.sim_steps >= total_steps:
                break

            messages.append({"role": "user", "content": build_feedback_prompt(code, res, format_state(gym_env), vdm_text, turn, max_turns)})
            reply = chat(messages, system=cap_v1.SYSTEM_PROMPT)
            messages.append({"role": "assistant", "content": reply})
            decision, new_code = parse_decision(reply)
            entry["decision"] = decision
            print(f"[turn {turn}] decision={decision}")
            if decision != "regenerate" or not new_code:
                break
            code = new_code
    finally:
        gym_env.close()
        if history:
            episode_video = stitch_videos([h["video_path"] for h in history if h["video_path"]], out_dir / "episode.mp4")
            last = history[-1]
            summary = {
                "seed": seed, "turns": len(history), "success": last["success"],
                "final_overlap": last["overlap_after"], "steps_used": last["steps_used"],
                "output_dir": str(out_dir), "episode_video": episode_video, "history": history,
            }
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"FINAL: turns={summary['turns']}, success={summary['success']}, overlap={summary['final_overlap']:.4f}, steps={summary['steps_used']}, video={episode_video}")

    return summary or {
        "seed": seed, "turns": 0, "success": False, "final_overlap": 0.0,
        "steps_used": 0, "output_dir": str(out_dir), "episode_video": None, "history": [],
    }


if __name__ == "__main__":
    assert parse_decision("REGENERATE\n```python\nx=1\n```") == ("regenerate", "x=1")
    assert parse_decision("FINISH")[0] == "finish"

    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--steps-per-turn", type=int, default=200)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--view", action="store_true")
    args = p.parse_args()

    summary = run_exp4(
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

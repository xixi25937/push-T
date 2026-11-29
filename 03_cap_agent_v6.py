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
cap_v3 = importlib.import_module("03_cap_agent_v3")
cap_v4 = importlib.import_module("03_cap_agent_v4")
cap_v5 = importlib.import_module("03_cap_agent_v5")
compile_skills = importlib.import_module("05_compile_skills")
from llm_client import chat


def build_turn1_prompt_v6(
    state_text: str, scene_desc: str, max_turns: int, steps_per_turn: int, skill_doc: str
) -> str:
    base = cap_v5.build_turn1_prompt_v5(state_text, scene_desc, max_turns, steps_per_turn)
    skill_block = (
        "\nSynthesized Skill Library (already imported in global scope; built on the 5 primitives):\n"
        f"{skill_doc}\n"
    )
    marker = cap_gym.PRIMITIVES_DOC_UNPRIVILEGED
    assert marker in base, "Missing unprivileged primitives doc marker"
    return base.replace(marker, marker + skill_block, 1)


def filter_skills(skill_names: list[str], skill_doc: str, skill_globals: dict, exclude_skills=()) -> tuple[list[str], str, dict]:
    """Optionally hide specific functions from both the prompt doc and runtime namespace."""
    exclude = set(exclude_skills or ())
    if not exclude:
        return skill_names, skill_doc, skill_globals
    names = [n for n in skill_names if n not in exclude]
    doc = "\n".join(line for line in skill_doc.splitlines() if not any(line.startswith(f"- {e}(") for e in exclude))
    globs = {k: v for k, v in skill_globals.items() if k not in exclude}
    return names, doc, globs


def run_exp6(
    seed=0,
    max_turns=10,
    steps_per_turn=200,
    save_dir=None,
    skill_lib=str(ROOT / "skill_library.py"),
    exclude_skills=(),
    live_view=False,
) -> dict:
    skill_path = Path(skill_lib)
    skill_code = skill_path.read_text(encoding="utf-8")
    skill_names, skill_doc = compile_skills.extract_skill_doc(skill_code)

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(save_dir) if save_dir is not None else ROOT / "outputs" / f"step3_exp6_seed{seed}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps = max_turns * steps_per_turn
    history, summary, stop_reason = [], None, "empty_code"

    gym_env = cap_gym.PushTCaPGym(max_sim_steps=total_steps, live_view=live_view, privileged=False)
    if live_view:
        print("[view] GUI window may appear unresponsive while waiting for LLM responses; omit --view and watch episode.mp4 for smooth runs.")
    try:
        skill_globals = compile_skills.load_skill_globals(skill_code, gym_env)
        skill_names, skill_doc, skill_globals = filter_skills(skill_names, skill_doc, skill_globals, exclude_skills)
        gym_env.reset(seed=seed)
        frame0 = gym_env.render_frame()
        scene_desc = cap_v3.describe_initial_scene(frame0)
        (out_dir / "initial_vdm.txt").write_text(scene_desc + "\n", encoding="utf-8")
        print("[initial_vdm]\n" + scene_desc)

        prompt1 = build_turn1_prompt_v6(cap_v5.format_state_v5(gym_env), scene_desc, max_turns, steps_per_turn, skill_doc)
        messages = [{"role": "user", "content": prompt1}]
        reply = chat(messages, system=cap_v1.SYSTEM_PROMPT)
        messages.append({"role": "assistant", "content": reply})
        code = cap_v1.extract_code(reply)

        for turn in range(1, max_turns + 1):
            if not code.strip():
                stop_reason = "empty_code"
                break
            (out_dir / f"turn{turn}_code.py").write_text(code + "\n", encoding="utf-8")
            gym_env.max_sim_steps = min(total_steps, gym_env.sim_steps + steps_per_turn)
            res = gym_env.run_code(code, seed=None, save_dir=out_dir, run_name=f"turn{turn}", extra_globals=skill_globals)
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
                "content": cap_v5.build_feedback_prompt_v5(
                    code, res, cap_v5.format_state_v5(gym_env), vdm_text, turn, max_turns, total_steps
                ),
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
                "skill_lib": str(skill_path),
                "skills_exposed": skill_names,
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
        "seed": seed, "privileged": False, "skill_lib": str(skill_path), "skills_exposed": skill_names,
        "turns": 0, "success": False, "ever_succeeded": False, "final_overlap": 0.0, "peak_overlap": 0.0,
        "stop_reason": stop_reason, "steps_used": 0, "output_dir": str(out_dir), "episode_video": None, "history": [],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--turns", type=int, default=10)
    p.add_argument("--steps-per-turn", type=int, default=200)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--skill-lib", type=str, default=str(ROOT / "skill_library.py"))
    p.add_argument("--exclude-skills", nargs="*", default=[])
    p.add_argument("--view", action="store_true")
    args = p.parse_args()

    summary = run_exp6(
        seed=args.seed,
        max_turns=args.turns,
        steps_per_turn=args.steps_per_turn,
        save_dir=args.out_dir,
        skill_lib=args.skill_lib,
        exclude_skills=args.exclude_skills,
        live_view=args.view,
    )
    out_dir = Path(summary["output_dir"])
    for name in ("initial_vdm.txt", "turn1_code.py", "turn1_vdm.txt", "turn1.mp4", "episode.mp4", "summary.json"):
        f = out_dir / name
        assert f.exists() and f.stat().st_size > 0, f"Missing {f}"

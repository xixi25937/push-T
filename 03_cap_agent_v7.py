import argparse
from concurrent.futures import ThreadPoolExecutor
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
cap_v6 = importlib.import_module("03_cap_agent_v6")
compile_skills = importlib.import_module("05_compile_skills")
from llm_client import chat


def ensemble_chat(messages, system: str, k: int = 3, is_turn1: bool = True) -> str:
    """Sample k independent candidate responses in parallel and aggregate into one reply."""
    if k <= 1:
        return chat(messages, system=system)

    with ThreadPoolExecutor(max_workers=k) as pool:
        futs = [pool.submit(chat, messages, system=system) for _ in range(k)]
        candidates, errors = [], []
        for f in futs:
            try:
                txt = f.result()
                if txt and txt.strip():
                    candidates.append(txt.strip())
            except Exception as exc:
                errors.append(str(exc))

    if not candidates:
        raise RuntimeError(f"All {k} ensemble candidates failed: {errors}")
    if len(candidates) == 1:
        return candidates[0]

    cand_text = "\n\n".join(f"--- Candidate {i} ---\n{c}" for i, c in enumerate(candidates, 1))
    if is_turn1:
        agg_block = (
            "Multiple candidate solutions were generated independently below. "
            "Select or synthesize the SINGLE cleanest, bug-free executable Python solution respecting all constraints "
            "(no 'overlap'/'success' access, check steps_left). Output ONLY executable Python code.\n\n"
            + cand_text
        )
    else:
        agg_block = (
            "Multiple candidate decisions were generated independently below. "
            "Cross-check all candidates against the exact sensor errors (dist, dyaw) and visual feedback above. "
            "Output EXACTLY ONE of:\n"
            "- 'REGENERATE' followed immediately by the single best/synthesized Python code in ```python ... ```.\n"
            "- 'FINISH' ONLY if block/goal poses and alignment clearly satisfy overlap >= 0.90.\n\n"
            + cand_text
        )

    agg_msgs = list(messages[:-1]) + [
        {"role": "user", "content": messages[-1]["content"] + "\n\n" + agg_block}
    ]
    return chat(agg_msgs, system=system)


def run_exp7(
    seed=0,
    max_turns=10,
    steps_per_turn=200,
    save_dir=None,
    skill_lib=str(ROOT / "skill_library.py"),
    exclude_skills=(),
    ensemble_k=3,
    live_view=False,
) -> dict:
    skill_path = Path(skill_lib)
    skill_code = skill_path.read_text(encoding="utf-8")
    skill_names, skill_doc = compile_skills.extract_skill_doc(skill_code)

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(save_dir) if save_dir is not None else ROOT / "outputs" / f"step3_exp7_seed{seed}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    total_steps = max_turns * steps_per_turn
    history, summary, stop_reason = [], None, "empty_code"

    gym_env = cap_gym.PushTCaPGym(max_sim_steps=total_steps, live_view=live_view, privileged=False)
    if live_view:
        print("[view] GUI window may appear unresponsive while waiting for LLM responses; omit --view and watch episode.mp4 for smooth runs.")
    try:
        skill_globals = compile_skills.load_skill_globals(skill_code, gym_env)
        skill_names, skill_doc, skill_globals = cap_v6.filter_skills(skill_names, skill_doc, skill_globals, exclude_skills)
        gym_env.reset(seed=seed)
        frame0 = gym_env.render_frame()
        scene_desc = cap_v3.describe_initial_scene(frame0)
        (out_dir / "initial_vdm.txt").write_text(scene_desc + "\n", encoding="utf-8")
        print("[initial_vdm]\n" + scene_desc)

        prompt1 = cap_v6.build_turn1_prompt_v6(
            cap_v5.format_state_v5(gym_env), scene_desc, max_turns, steps_per_turn, skill_doc
        )
        messages = [{"role": "user", "content": prompt1}]
        reply = ensemble_chat(messages, cap_v1.SYSTEM_PROMPT, k=ensemble_k, is_turn1=True)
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
            reply = ensemble_chat(messages, cap_v1.SYSTEM_PROMPT, k=ensemble_k, is_turn1=False)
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
                "ensemble_k": ensemble_k,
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
        "seed": seed, "privileged": False, "ensemble_k": ensemble_k,
        "skill_lib": str(skill_path), "skills_exposed": skill_names,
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
    p.add_argument("--ensemble-k", type=int, default=3)
    p.add_argument("--view", action="store_true")
    args = p.parse_args()

    summary = run_exp7(
        seed=args.seed,
        max_turns=args.turns,
        steps_per_turn=args.steps_per_turn,
        save_dir=args.out_dir,
        skill_lib=args.skill_lib,
        exclude_skills=args.exclude_skills,
        ensemble_k=args.ensemble_k,
        live_view=args.view,
    )
    out_dir = Path(summary["output_dir"])
    for name in ("initial_vdm.txt", "turn1_code.py", "turn1_vdm.txt", "turn1.mp4", "episode.mp4", "summary.json"):
        f = out_dir / name
        assert f.exists() and f.stat().st_size > 0, f"Missing {f}"

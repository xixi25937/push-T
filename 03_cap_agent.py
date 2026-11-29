import importlib
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

cap_gym = importlib.import_module("02_cap_gym")
PushTCaPGym, PRIMITIVES_DOC = cap_gym.PushTCaPGym, cap_gym.PRIMITIVES_DOC
from llm_client import chat

SYSTEM_PROMPT = "You are controlling a robot arm in simulation by writing Python code."


def build_initial_prompt() -> str:
    return (
        "Goal: push the red T-shaped block into the gray target T-shaped region so that overlap >= 0.90.\n\n"
        f"{PRIMITIVES_DOC}\n"
        "Rules:\n"
        "- The primitives above, math, and numpy as np are already imported.\n"
        "- You may write brief Python comments for reasoning, and print observations/progress.\n"
        "- Output ONLY executable Python code (no explanations outside code)."
    )


def extract_code(text: str) -> str:
    """Return code inside the first markdown code fence, or the stripped text."""
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def run_single_turn(seed=0, max_sim_steps=400, save_dir=None, live_view=False) -> dict:
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(save_dir) if save_dir is not None else ROOT / "outputs" / f"step3_single_seed{seed}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    reply = chat([{"role": "user", "content": build_initial_prompt()}], system=SYSTEM_PROMPT)
    code = extract_code(reply)
    (out_dir / "turn1_code.py").write_text(code + "\n", encoding="utf-8")

    gym_env = PushTCaPGym(max_sim_steps=max_sim_steps, live_view=live_view)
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
    return res


if __name__ == "__main__":
    assert extract_code("```python\nx = 1\n```") == "x = 1"
    assert extract_code("x = 2") == "x = 2"

    live = "--view" in sys.argv
    res = run_single_turn(seed=0, live_view=live)
    out_dir = Path(res["video_path"]).parent
    for name in ("turn1_code.py", "turn1.mp4"):
        p = out_dir / name
        assert p.exists() and p.stat().st_size > 0, f"Missing {p}"

import argparse
import ast
import importlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

cap_gym = importlib.import_module("02_cap_gym")
cap_v1 = importlib.import_module("03_cap_agent")
from llm_client import chat

ALLOWED_IMPORTS = {"math", "numpy"}


def extract_skill_doc(code: str) -> tuple[list[str], str]:
    """Return (public_function_names, formatted_doc) from top-level functions in code."""
    tree = ast.parse(code)
    names, lines = [], []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            names.append(node.name)
            sig = ast.unparse(node.args)
            doc = " ".join((ast.get_docstring(node) or "Helper function.").split())
            lines.append(f"- {node.name}({sig}): {doc}")
    return names, "\n".join(lines)


def validate_skill_code(code: str) -> list[str]:
    """Verify synthesized skills are valid, unprivileged-safe Python helpers."""
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign, ast.AnnAssign)):
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        raise ValueError(f"Disallowed top-level statement in skill library: {type(node).__name__}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise ValueError(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in ALLOWED_IMPORTS:
                raise ValueError(f"Disallowed import from: {node.module}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in ("overlap", "success"):
            raise ValueError(f"Privileged key literal {node.value!r} not allowed in unprivileged skill library")

    names, _ = extract_skill_doc(code)
    if len(names) < 2:
        raise ValueError(f"Expected >= 2 public skill functions, got {names}")
    return names


def load_skill_globals(code: str, gym_env) -> dict:
    """Validate and bind synthesized skill functions against gym_env primitives."""
    names = validate_skill_code(code)
    ns = {
        "math": math,
        "np": np,
        "get_ee_pos": gym_env.get_ee_pos,
        "get_block_pose": gym_env.get_block_pose,
        "get_goal_pose": gym_env.get_goal_pose,
        "get_progress": gym_env.get_progress,
        "move_ee": gym_env.move_ee,
    }
    exec(code, ns)
    return {name: ns[name] for name in names}


def load_training_trajectories(batch_dir: Path, seeds: list[int]) -> str:
    """Load successful multi-turn trajectories from disjoint training seeds."""
    sections = []
    for s in seeds:
        sdir = batch_dir / f"seed_{s}"
        summary = json.loads((sdir / "summary.json").read_text(encoding="utf-8"))
        assert summary.get("success") is True, f"Training seed {s} did not succeed"
        blocks = [
            f"### Training Seed {s} (turns={summary['turns']}, steps={summary['steps_used']}, "
            f"final_overlap={summary['final_overlap']:.4f})"
        ]
        for h in summary["history"]:
            t = h["turn"]
            code_txt = (sdir / f"turn{t}_code.py").read_text(encoding="utf-8").strip()
            blocks.append(f"# Turn {t} (overlap {h['overlap_before']:.4f} -> {h['overlap_after']:.4f})\n{code_txt}")
        sections.append("\n".join(blocks))
    return "\n\n".join(sections)


def compile_skills(batch_dir: Path, train_seeds: list[int], out_path: Path) -> str:
    """Synthesize a reusable, unprivileged skill library via one LLM call."""
    traj_text = load_training_trajectories(batch_dir, train_seeds)
    prompt = (
        "Goal: synthesize a concise, general-purpose Python skill library for ManiSkill3 PushT-v1 "
        "by distilling recurring, verified sub-behaviors from successful multi-turn trajectories below.\n\n"
        f"{cap_gym.PRIMITIVES_DOC_UNPRIVILEGED}\n"
        "Strict Requirements:\n"
        "- Target the UNPRIVILEGED environment: get_progress() returns ONLY {'steps_used': int, 'steps_left': int}. "
        "NEVER access 'overlap' or 'success'.\n"
        "- Produce 4 to 6 reusable, general-purpose top-level Python functions with clear parameters, defaults, "
        "return values, and concise 1-2 line docstrings.\n"
        "- Use ONLY the 5 primitives above, math, and numpy as np (no external imports, no hardcoded seed coordinates).\n"
        "- Keep helper/private functions prefixed with '_' if needed; keep public skill names clear and descriptive.\n"
        "- No top-level execution statements (only imports from math/numpy, constants, and function definitions).\n"
        "- Every motion/control loop must check get_progress()['steps_left'] so it exits cleanly before exhausting the budget.\n"
        "- Output ONLY executable Python code.\n\n"
        f"Successful Training Trajectories (seeds {train_seeds}):\n\n{traj_text}"
    )
    reply = chat(
        [{"role": "user", "content": prompt}],
        system="You are synthesizing a reusable Python robotics skill library from successful trajectories. Output ONLY executable Python code.",
        max_tokens=8192,
    )
    code = cap_v1.extract_code(reply)
    names = validate_skill_code(code)

    gym_env = cap_gym.PushTCaPGym(max_sim_steps=20, privileged=False)
    try:
        loaded = load_skill_globals(code, gym_env)
        assert set(loaded) == set(names)
    finally:
        gym_env.close()

    out_path.write_text(code.rstrip() + "\n", encoding="utf-8")
    _, skill_doc = extract_skill_doc(code)
    print(f"[compile] saved {len(names)} skills to {out_path}:\n{skill_doc}")
    return code


def _self_check() -> None:
    good = (
        "import math\n"
        "def helper_a(dx, dy=0.0):\n"
        '    """Move relative to pose."""\n'
        "    return get_ee_pos(), get_progress()['steps_left'], math.hypot(dx, dy)\n"
        "def helper_b():\n"
        '    """Read poses."""\n'
        "    return get_block_pose(), get_goal_pose()\n"
        "def _priv():\n"
        "    return 1\n"
    )
    names, doc = extract_skill_doc(good)
    assert names == ["helper_a", "helper_b"], names
    assert "helper_a(dx, dy=0.0): Move relative to pose." in doc and "_priv" not in doc, doc

    class DummyEnv:
        def get_ee_pos(self): return (0.0, 0.0, 0.1)
        def get_block_pose(self): return {"x": 0.0, "y": 0.0, "z": 0.02, "yaw": 0.0}
        def get_goal_pose(self): return {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}
        def get_progress(self): return {"steps_used": 0, "steps_left": 10}
        def move_ee(self, x, y, z, tol=0.005, max_steps=40, speed=1.0): return (x, y, z)

    g = load_skill_globals(good, DummyEnv())
    assert g["helper_a"](3.0, 4.0) == ((0.0, 0.0, 0.1), 10, 5.0)

    for bad in (
        "import os\ndef a():\n    return 1\ndef b():\n    return 2\n",
        "def a():\n    return get_progress()['overlap']\ndef b():\n    return 2\n",
        "def a():\n    return 1\n",
    ):
        try:
            validate_skill_code(bad)
            raise AssertionError(f"Expected failure for: {bad}")
        except ValueError:
            pass
    print("SKILL_COMPILER_SELF_CHECK_OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch-dir", type=str, default=str(ROOT / "outputs" / "step4_batch_20261128_220734"))
    p.add_argument("--train-seeds", type=int, nargs="+", default=[1, 4, 7, 8, 9])
    p.add_argument("--out", type=str, default=str(ROOT / "skill_library.py"))
    p.add_argument("--self-check", action="store_true")
    args = p.parse_args()

    if args.self_check:
        _self_check()
    else:
        compile_skills(Path(args.batch_dir), args.train_seeds, Path(args.out))

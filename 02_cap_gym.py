import ast
import builtins
import contextlib
import io
import math
from pathlib import Path
import sys
import time
import traceback

import gymnasium as gym
import imageio.v2 as imageio
import mani_skill.envs  # noqa: F401
import numpy as np
from scipy.spatial.transform import Rotation

# Objective geometry & API spec only — zero pushing strategy.
PRIMITIVES_DOC = """Environment & Hardware Facts (ManiSkill3 PushT-v1):
- World frame: table top at z = 0.0 m; reachable bounds x in [-0.55, 0.25], y in [-0.45, 0.45], z in [0.005, 0.35].
- T-block geometry: height 0.04 m (center z ~ 0.021 m), composed of horizontal bar (0.20 m x 0.05 m) and vertical stem (0.05 m x 0.15 m); COM offset com_y = 0.0375 m.
- Success criterion: overlap >= 0.90 between the T-block and the goal region.

Available Primitives & Modules (already in global scope; math and numpy as np are imported):
- get_ee_pos() -> tuple[float, float, float]: current end-effector (x, y, z) in meters.
- get_block_pose() -> dict: {'x': float, 'y': float, 'z': float, 'yaw': float} (yaw in [0, 2*pi] rad).
- get_goal_pose() -> dict: {'x': float, 'y': float, 'z': float, 'yaw': float} (yaw in [0, 2*pi] rad).
- get_progress() -> dict: {'overlap': float, 'success': bool, 'steps_used': int, 'steps_left': int}.
- move_ee(x, y, z, tol=0.005, max_steps=40, speed=1.0) -> tuple[float, float, float]:
    Closed-loop straight-line motion toward (x, y, z); does NOT avoid obstacles automatically.
"""

PRIMITIVES_DOC_UNPRIVILEGED = PRIMITIVES_DOC.replace(
    "{'overlap': float, 'success': bool, 'steps_used': int, 'steps_left': int}",
    "{'steps_used': int, 'steps_left': int}",
)

ALLOWED_IMPORTS = {"math", "numpy"}
BANNED_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "getattr", "setattr",
    "delattr", "globals", "locals", "vars", "dir", "breakpoint", "input",
    "__builtins__", "type", "object",
}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    top = (name or "").split(".")[0]
    if level != 0 or top not in ALLOWED_IMPORTS:
        raise ImportError(f"Disallowed import in CaP-Gym sandbox: {name!r}")
    return builtins.__import__(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "max": max, "min": min, "pow": pow,
    "print": print, "range": range, "round": round, "set": set,
    "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "Exception": Exception, "ValueError": ValueError, "RuntimeError": RuntimeError,
    "KeyError": KeyError, "IndexError": IndexError, "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError, "__import__": _safe_import,
}


def validate_agent_code(code: str, privileged: bool = False) -> None:
    """AST pre-check blocking extra simulators, file I/O, reflection, and unprivileged oracle probing."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise ValueError(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if node.level != 0 or mod not in ALLOWED_IMPORTS:
                raise ValueError(f"Disallowed import from: {node.module}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise ValueError(f"Disallowed builtin/name: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute access: {node.attr}")
        elif not privileged:
            if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                if node.slice.value in ("overlap", "success"):
                    raise ValueError(f"Privileged key subscript {node.slice.value!r} disallowed in unprivileged mode")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                args_to_check = list(node.args[:1]) + [kw.value for kw in node.keywords if kw.arg == "key"]
                if any(isinstance(a, ast.Constant) and a.value in ("overlap", "success") for a in args_to_check):
                    raise ValueError("Privileged key .get() disallowed in unprivileged mode")


def make_safe_primitives(gym_env) -> dict:
    """Wrap primitive methods in plain closures so agent code cannot traverse __self__."""
    return {
        "get_ee_pos": lambda: gym_env.get_ee_pos(),
        "get_block_pose": lambda: gym_env.get_block_pose(),
        "get_goal_pose": lambda: gym_env.get_goal_pose(),
        "get_progress": lambda: gym_env.get_progress(),
        "move_ee": lambda x, y, z, tol=0.005, max_steps=40, speed=1.0: gym_env.move_ee(
            x, y, z, tol=tol, max_steps=max_steps, speed=speed
        ),
    }


class PushTCaPGym:
    """Minimal CaP-Gym wrapper and code runner for ManiSkill3 PushT-v1."""

    def __init__(self, max_sim_steps=800, live_view=False, step_delay=0.02, privileged=True):
        self.max_sim_steps = int(max_sim_steps)
        self.live_view = live_view
        self.step_delay = float(step_delay)
        self.privileged = bool(privileged)
        self.env = gym.make(
            "PushT-v1",
            num_envs=1,
            obs_mode="state_dict",
            control_mode="pd_ee_delta_pose",
            render_mode="rgb_array",
            max_episode_steps=self.max_sim_steps + 50,
            sim_backend="cpu",
            render_backend="cpu",
        )
        self.sim_steps = 0
        self._calls = 0
        self._recording = False
        self._frames = []
        self._R0 = None

    def reset(self, seed=0):
        self.env.reset(seed=int(seed))
        self.sim_steps = 0
        self._calls = 0
        self._recording = False
        self._frames = []
        self._R0 = self._ee_rot()
        if self.live_view:
            self.env.unwrapped.render_human()

    def render_frame(self):
        return self.env.unwrapped.render_rgb_array()[0].cpu().numpy()

    def _tick(self):
        self._calls += 1
        limit = self.max_sim_steps * 4
        if self._calls > limit:
            raise RuntimeError(f"Exceeded primitive call budget ({limit}).")

    def _step_sim(self, action):
        if self.sim_steps >= self.max_sim_steps:
            raise RuntimeError(f"Exceeded step budget ({self.max_sim_steps} sim steps).")
        self.env.step(np.asarray(action, dtype=np.float32))
        self.sim_steps += 1
        if self._recording and self.sim_steps % 2 == 0:
            self._frames.append(self.render_frame())
        if self.live_view:
            self.env.unwrapped.render_human()
            if self.step_delay > 0:
                time.sleep(self.step_delay)

    def _ee(self):
        p = self.env.unwrapped.agent.tcp.pose.p[0].cpu().numpy()
        return (float(p[0]), float(p[1]), float(p[2]))

    def _ee_rot(self):
        q = self.env.unwrapped.agent.tcp.pose.q[0].cpu().numpy()  # wxyz
        return Rotation.from_quat([q[1], q[2], q[3], q[0]])

    def _pose(self, actor):
        p = actor.pose.p[0].cpu().numpy()
        yaw = float(self.env.unwrapped.quat_to_z_euler(actor.pose.q).item())
        return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "yaw": yaw}

    def _progress(self):
        u = self.env.unwrapped
        return {
            "overlap": float(u.pseudo_render_intersection().item()),
            "success": bool(u.evaluate()["success"].item()),
            "steps_used": self.sim_steps,
            "steps_left": self.max_sim_steps - self.sim_steps,
        }

    def get_ee_pos(self):
        self._tick()
        return self._ee()

    def get_block_pose(self):
        self._tick()
        return self._pose(self.env.unwrapped.tee)

    def get_goal_pose(self):
        self._tick()
        return self._pose(self.env.unwrapped.goal_tee)

    def get_progress(self):
        self._tick()
        prog = self._progress()
        if self.privileged:
            return prog
        return {"steps_used": prog["steps_used"], "steps_left": prog["steps_left"]}

    def move_ee(self, x, y, z, tol=0.005, max_steps=40, speed=1.0):
        self._tick()
        target = np.clip([x, y, z], [-0.55, -0.45, 0.005], [0.25, 0.45, 0.35]).astype(np.float32)
        spd = float(np.clip(speed, 0.1, 1.0))
        stall = 0
        for _ in range(int(max_steps)):
            p = np.array(self._ee(), dtype=np.float32)
            err = target - p
            if float(np.linalg.norm(err)) <= tol:
                break
            act = np.zeros(6, dtype=np.float32)
            act[:3] = np.clip(err / 0.1, -spd, spd)
            rot_err = (self._ee_rot() * self._R0.inv()).as_rotvec()
            act[3:] = np.clip(rot_err / 0.1, -1.0, 1.0)
            self._step_sim(act)
            p_after = np.array(self._ee(), dtype=np.float32)
            if float(np.linalg.norm(p_after - p)) < 0.001:
                stall += 1
                if stall >= 4:
                    break
            else:
                stall = 0
        return self._ee()

    def run_code(self, code, seed=0, save_dir=None, run_name="run", extra_globals=None):
        if seed is not None:
            self.reset(seed)
        self._calls = 0
        frame_before = self.render_frame()
        overlap_before = self._progress()["overlap"]
        self._frames = [frame_before]
        self._recording = True

        ns = {
            "__builtins__": SAFE_BUILTINS,
            "math": math,
            "np": np,
            **make_safe_primitives(self),
        }
        if extra_globals:
            ns.update(extra_globals)
        buf, ok, error = io.StringIO(), True, None
        try:
            validate_agent_code(code, privileged=self.privileged)
            with contextlib.redirect_stdout(buf):
                exec(code, ns)
        except Exception:
            ok = False
            error = traceback.format_exc()
        finally:
            self._recording = False
            frame_after = self.render_frame()
            self._frames.append(frame_after)

        prog = self._progress()
        video_path = None
        if save_dir is not None:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(out / f"{run_name}_before.png", frame_before)
            imageio.imwrite(out / f"{run_name}_after.png", frame_after)
            mp4 = out / f"{run_name}.mp4"
            imageio.mimsave(str(mp4), self._frames, fps=20)
            video_path = str(mp4)

        return {
            "ok": ok,
            "success": prog["success"],
            "overlap_before": overlap_before,
            "overlap_after": prog["overlap"],
            "steps_used": self.sim_steps,
            "stdout": buf.getvalue(),
            "error": error,
            "frame_before": frame_before,
            "frame_after": frame_after,
            "video_path": video_path,
        }

    def close(self):
        self.env.close()


if __name__ == "__main__":
    live = "--view" in sys.argv
    out_dir = Path(__file__).resolve().parent / "outputs" / "step2_smoke"
    gym_env = PushTCaPGym(max_sim_steps=200, live_view=live)
    try:
        gym_env.reset(seed=0)
        b0 = gym_env.get_block_pose()
        res = gym_env.run_code(
            "b = get_block_pose()\n"
            "move_ee(b['x'], b['y'] + 0.12, 0.08)\n"
            "move_ee(b['x'], b['y'] + 0.12, 0.02)\n"
            "move_ee(b['x'], b['y'] - 0.10, 0.02, max_steps=50)\n"
            "print('pushed_to:', get_block_pose())\n",
            seed=0,
            save_dir=out_dir,
            run_name="smoke",
        )
        b1 = gym_env.get_block_pose()
        disp = math.hypot(b1["x"] - b0["x"], b1["y"] - b0["y"])
        print(f"ok={res['ok']}, steps={res['steps_used']}, disp={disp:.4f} m, overlap={res['overlap_before']:.4f}->{res['overlap_after']:.4f}")
        assert res["ok"], res["error"]
        assert disp > 0.02, f"Block barely moved: {disp:.4f} m"
        for f in ("smoke_before.png", "smoke_after.png", "smoke.mp4"):
            p = out_dir / f
            assert p.exists() and p.stat().st_size > 0, f"Missing {p}"

        # Collision self-check: pressing block top should stall early without wrist flipping.
        gym_env.reset(seed=0)
        gym_env.move_ee(-0.196, 0.122, 0.12)
        for _ in range(3):
            gym_env.move_ee(-0.196, 0.122, 0.02)
        tilt_deg = float(np.degrees(np.linalg.norm((gym_env._ee_rot() * gym_env._R0.inv()).as_rotvec())))
        print(f"collision check: steps={gym_env.sim_steps}, tilt={tilt_deg:.2f} deg")
        assert tilt_deg < 10.0, f"Wrist flipped during collision: {tilt_deg:.2f} deg"
        assert gym_env.sim_steps < 80, f"Did not stall early: {gym_env.sim_steps} steps"

        if live:
            input("Press Enter to close viewer...")
    finally:
        gym_env.close()

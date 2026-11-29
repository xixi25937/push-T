from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import mani_skill.envs
import numpy as np

np.set_printoptions(precision=4, suppress=True) #保留四位小数，禁止科学计数法


def print_obs_tree(d, prefix="obs"):
    for k, v in d.items():
        if isinstance(v, dict):
            print_obs_tree(v, f"{prefix}[{k}]")
        else:
            print(f"  {prefix}[{k}]: shape={tuple(v.shape)}, dtype={v.dtype}")


env = gym.make(
    "PushT-v1",
    num_envs=1,
    obs_mode="state_dict",
    control_mode="pd_ee_delta_pos",
    render_mode="rgb_array",
)
obs, info = env.reset(seed=0)
u = env.unwrapped

print("=== 1. State-dict & Initial Poses ===")
print("action_space:", env.action_space)
print_obs_tree(obs)
print("info:", info)

tcp_p = u.agent.tcp.pose.p[0].cpu().numpy()
tee_p = u.tee.pose.p[0].cpu().numpy()
tee_yaw = u.quat_to_z_euler(u.tee.pose.q).item()
goal_p = u.goal_tee.pose.p[0].cpu().numpy()
print(f"tcp_p  : {tcp_p}")
print(f"tee    : p={tee_p}, yaw={tee_yaw:.3f} rad ({np.degrees(tee_yaw):.1f}°)")
print(f"goal   : p={goal_p}, yaw={u.goal_z_rot:.3f} rad ({np.degrees(u.goal_z_rot):.1f}°)")
print(f"overlap: {u.pseudo_render_intersection().item():.4f}")

frame = env.render()[0].cpu().numpy()
print(f"render : shape={frame.shape}, dtype={frame.dtype}, min={frame.min()}, max={frame.max()}")
view_path = Path(__file__).resolve().parent / "step1_view.png"
imageio.imwrite(view_path, frame)
print(f"saved  : {view_path}")

print("\n=== 2. pd_ee_delta_pos 1-Step Response ===")
for act in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.0, 0.0]):
    env.reset(seed=0)
    p0 = u.agent.tcp.pose.p[0].cpu().numpy().copy()
    env.step(np.array(act, dtype=np.float32))
    p1 = u.agent.tcp.pose.p[0].cpu().numpy()
    print(f"  action={act} -> delta_p={p1 - p0}")

print("\n=== 3. Vertical Clearance (z_safe) & Table Floor (z_push) ===")
env.reset(seed=0)
tee_p0 = u.tee.pose.p[0].cpu().numpy().copy()
for _ in range(5):
    env.step(np.array([0.0, 0.0, 1.0], dtype=np.float32))
z_lifted = u.agent.tcp.pose.p[0, 2].item()

for _ in range(15):
    cur = u.agent.tcp.pose.p[0].cpu().numpy()
    dx = np.clip((tee_p0[0] - cur[0]) / 0.1, -1.0, 1.0)
    dy = np.clip((tee_p0[1] - cur[1]) / 0.1, -1.0, 1.0)
    dz = np.clip((0.10 - cur[2]) / 0.1, -1.0, 1.0)
    env.step(np.array([dx, dy, dz], dtype=np.float32))
cur = u.agent.tcp.pose.p[0].cpu().numpy()
tee_disp = np.linalg.norm(u.tee.pose.p[0].cpu().numpy()[:2] - tee_p0[:2])
print(f"after 5x [0,0,1]: z={z_lifted:.4f} m | over tee: tcp={cur}, tee_disp={tee_disp:.6f} m")

env.reset(seed=0)
for i in range(5):
    env.step(np.array([0.0, 0.0, -0.5], dtype=np.float32))
    print(f"  down step {i+1}: z={u.agent.tcp.pose.p[0, 2].item():.4f} m")
env.close()

print("\n=== 4. RGB-D Observation Tree ===")
rgbd_env = gym.make(
    "PushT-v1",
    num_envs=1,
    obs_mode="rgbd",
    control_mode="pd_ee_delta_pos",
    render_mode="rgb_array",
)
rgbd_obs, _ = rgbd_env.reset(seed=0)
print_obs_tree(rgbd_obs, "rgbd_obs")
rgbd_env.close()

import math
import numpy as np


def _clamp(v, lo, hi):
    return max(lo, min(hi, float(v)))


def _clamp_xyz(x, y, z):
    return (
        _clamp(x, -0.54, 0.24),
        _clamp(y, -0.44, 0.44),
        _clamp(z, 0.010, 0.33),
    )


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _ok(min_left=0):
    p = get_progress()
    return int(p.get("steps_left", 0)) > int(min_left)


def _move(x, y, z, tol=0.005, max_steps=10, speed=0.8):
    if not _ok(0):
        return get_ee_pos()
    cx, cy, cz = _clamp_xyz(x, y, z)
    left = int(get_progress().get("steps_left", 0))
    return move_ee(cx, cy, cz, tol=tol, max_steps=min(max_steps, max(1, left - 1)), speed=speed)


def _lift_safe(z_safe=0.110, min_steps_left=4):
    if not _ok(min_steps_left):
        return get_ee_pos()
    ex, ey, ez = get_ee_pos()
    if ez < z_safe - 0.015:
        return _move(ex, ey, z_safe, tol=0.010, max_steps=14, speed=1.0)
    return (ex, ey, ez)


def _est_iou(block, goal, n=41):
    bx, by = float(block["x"]), float(block["y"])
    gx, gy = float(goal["x"]), float(goal["y"])
    dist = math.hypot(gx - bx, gy - by)
    mx, my = 0.5 * (bx + gx), 0.5 * (by + gy)
    half = max(0.13, 0.14 + 0.5 * dist)
    xs = np.linspace(mx - half, mx + half, n)
    ys = np.linspace(my - half, my + half, n)
    X, Y = np.meshgrid(xs, ys)

    def mask(p):
        c, s = math.cos(p["yaw"]), math.sin(p["yaw"])
        dx, dy = X - p["x"], Y - p["y"]
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        bar = (np.abs(lx) <= 0.100) & (np.abs(ly - 0.0375) <= 0.025)
        stem = (np.abs(lx) <= 0.025) & (ly >= -0.125) & (ly <= 0.025)
        return bar | stem

    m_b, m_g = mask(block), mask(goal)
    inter = float(np.count_nonzero(m_b & m_g))
    union = float(np.count_nonzero(m_b | m_g))
    if union <= 0.0:
        return 0.0
    return float(max(0.0, min(1.0, inter / union)))


def get_pose_error(dist_tol=0.004, yaw_tol=0.025):
    """Return block/goal poses, translation, wrapped yaw error, geometric IoU, and tight alignment flag."""
    block = get_block_pose()
    goal = get_goal_pose()
    dx = float(goal["x"] - block["x"])
    dy = float(goal["y"] - block["y"])
    dist = math.hypot(dx, dy)
    dyaw = _wrap(float(goal["yaw"] - block["yaw"]))
    iou = _est_iou(block, goal)
    return {
        "block": block,
        "goal": goal,
        "dx": dx,
        "dy": dy,
        "dist": dist,
        "dyaw": dyaw,
        "est_iou": iou,
        "aligned": dist <= dist_tol and abs(dyaw) <= yaw_tol,
    }


def safe_approach(x, y, z_push=0.020, z_safe=0.110, min_steps_left=8):
    """Lift/transit above the table and descend to (x, y, z_push); return (ee_pos, reached)."""
    if not _ok(min_steps_left):
        return get_ee_pos(), False
    tx, ty, tz = _clamp_xyz(x, y, z_push)
    start = get_ee_pos()
    _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)
    _move(tx, ty, z_safe, tol=0.010, max_steps=22, speed=1.0)
    ee = get_ee_pos()
    moved = math.sqrt((ee[0] - start[0]) ** 2 + (ee[1] - start[1]) ** 2 + (ee[2] - start[2]) ** 2)
    h_err = math.hypot(tx - ee[0], ty - ee[1])
    if h_err > 0.025 and moved < 0.006:
        return ee, False
    if _ok(min_steps_left) and h_err > 0.012:
        _move(tx, ty, z_safe, tol=0.008, max_steps=12, speed=1.0)
    if _ok(min_steps_left):
        _move(tx, ty, tz, tol=0.004, max_steps=14, speed=0.80)
    ee = get_ee_pos()
    reached = math.hypot(tx - ee[0], ty - ee[1]) < 0.012 and abs(ee[2] - tz) < 0.012
    if not reached and _ok(min_steps_left):
        _move(tx, ty, tz, tol=0.004, max_steps=10, speed=0.55)
        ee = get_ee_pos()
        reached = math.hypot(tx - ee[0], ty - ee[1]) < 0.012 and abs(ee[2] - tz) < 0.012
    return ee, reached


def _push_line(bx, by, lx, ly, ux, uy, standoff, z_push, z_safe, min_steps_left, max_pushes=8):
    base = math.atan2(uy, ux)
    chosen = None
    for rad in (standoff, max(0.100, standoff - 0.025), standoff + 0.030):
        for aoff in (0.0, 0.35, -0.35, 0.65, -0.65):
            if not _ok(min_steps_left + 2):
                break
            aa = base + aoff
            vx, vy = math.cos(aa), math.sin(aa)
            sx, sy = lx - rad * vx, ly - rad * vy
            _, reached = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)
            if reached:
                chosen = (vx, vy, rad)
                break
        if chosen is not None:
            break
    if chosen is None:
        return {"contacted": False, "reached": False, "moved": 0.0, "drot": 0.0}

    ux, uy, rad = chosen
    b_start = get_block_pose()
    cur_d = -rad
    contacted = False
    stall = 0
    prev_bx, prev_by, prev_yaw = b_start["x"], b_start["y"], b_start["yaw"]

    for _ in range(max_pushes):
        if not _ok(min_steps_left):
            break
        err = get_pose_error(dist_tol=0.004, yaw_tol=0.025)
        if err["dist"] <= 0.004 and abs(err["dyaw"]) <= 0.025:
            break
        if not contacted:
            step = 0.030
            spd = 0.95
        else:
            step = 0.020 if err["dist"] > 0.025 else 0.011
            spd = 0.65
        cur_d += step
        tx = lx + cur_d * ux
        ty = ly + cur_d * uy
        _move(tx, ty, z_push, tol=0.005, max_steps=10, speed=spd)

        b_now = get_block_pose()
        moved_total = math.hypot(b_now["x"] - b_start["x"], b_now["y"] - b_start["y"])
        drot_total = abs(_wrap(b_now["yaw"] - b_start["yaw"]))
        if not contacted:
            if moved_total > 0.0015 or drot_total > 0.008:
                contacted = True
                prev_bx, prev_by, prev_yaw = b_now["x"], b_now["y"], b_now["yaw"]
            elif cur_d > 0.105:
                break
        else:
            dm = math.hypot(b_now["x"] - prev_bx, b_now["y"] - prev_by)
            dr = abs(_wrap(b_now["yaw"] - prev_yaw))
            if dm < 0.0008 and dr < 0.003:
                stall += 1
                if stall >= 3:
                    break
            else:
                stall = 0
            prev_bx, prev_by, prev_yaw = b_now["x"], b_now["y"], b_now["yaw"]

    return {
        "contacted": contacted,
        "reached": True,
        "moved": math.hypot(get_block_pose()["x"] - b_start["x"], get_block_pose()["y"] - b_start["y"]),
        "drot": abs(_wrap(get_block_pose()["yaw"] - b_start["yaw"])),
    }


def rotate_block_to_goal(yaw_tol=0.025, max_cycles=4, lever=0.075, standoff=0.128,
                         z_push=0.020, z_safe=0.110, min_steps_left=15):
    """Rotate the T-block toward goal yaw with lever-arm pushes on the crossbar; returns pose error."""
    for _ in range(max_cycles):
        if not _ok(min_steps_left + 5):
            break
        err = get_pose_error(yaw_tol=yaw_tol)
        if abs(err["dyaw"]) <= yaw_tol:
            break
        b = err["block"]
        s = 1.0 if err["dyaw"] > 0.0 else -1.0
        c, sn = math.cos(b["yaw"]), math.sin(b["yaw"])
        ex, ey = (c, sn), (-sn, c)
        cands = [
            (ey[0], ey[1], s * lever * ex[0], s * lever * ex[1]),
            (-ey[0], -ey[1], -s * lever * ex[0], -s * lever * ex[1]),
        ]
        if ey[0] * err["dx"] + ey[1] * err["dy"] < 0.0:
            cands = cands[::-1]
        old_dy = abs(err["dyaw"])
        for ux, uy, rx, ry in cands:
            if not _ok(min_steps_left + 3):
                break
            lx, ly = b["x"] + rx, b["y"] + ry
            _push_line(b["x"], b["y"], lx, ly, ux, uy, standoff,
                       z_push, z_safe, min_steps_left, max_pushes=7)
            _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)
            if abs(get_pose_error(yaw_tol=yaw_tol)["dyaw"]) < old_dy - 0.030:
                break
    return get_pose_error(yaw_tol=yaw_tol)


def push_block_toward_goal(dist_tol=0.004, max_yaw_drift=0.32, k_yaw=0.12, max_lat=0.035,
                           standoff=0.135, z_push=0.020, z_safe=0.110, min_steps_left=15):
    """Push the T-block toward the goal using reach-checked standoffs, contact search, and stall fallback."""
    for attempt in range(3):
        if not _ok(min_steps_left + 6):
            break
        err = get_pose_error(dist_tol=dist_tol, yaw_tol=0.025)
        if err["dist"] <= dist_tol and abs(err["dyaw"]) <= 0.025:
            break
        b = err["block"]
        d = max(err["dist"], 1e-6)
        base = math.atan2(err["dy"], err["dx"])
        lat0 = _clamp(-k_yaw * err["dyaw"], -max_lat, max_lat)
        moved_any = False
        for aoff in (0.0, 0.25, -0.25, 0.50, -0.50):
            if not _ok(min_steps_left + 4):
                break
            aa = base + aoff
            ux, uy = math.cos(aa), math.sin(aa)
            px, py = -uy, ux
            lats = (lat0, 0.0, 0.030, -0.030) if abs(aoff) < 1e-9 else (0.0, 0.025, -0.025)
            for lat in lats:
                if not _ok(min_steps_left + 3):
                    break
                lx = b["x"] + lat * px
                ly = b["y"] + lat * py
                res = _push_line(b["x"], b["y"], lx, ly, ux, uy, standoff,
                                 z_push, z_safe, min_steps_left, max_pushes=7)
                if res["contacted"] and (res["moved"] > 0.003 or res["drot"] > 0.012):
                    moved_any = True
                    break
            if moved_any:
                break
        _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)
        if not moved_any and attempt >= 1:
            break
    return get_pose_error(dist_tol=dist_tol, yaw_tol=0.025)


def fine_align_block(dist_tol=0.004, yaw_tol=0.025, max_strokes=8, standoff=0.108,
                     z_push=0.020, z_safe=0.110, min_steps_left=12):
    """Apply small reach-checked translation/rotation strokes for tight residual alignment; returns pose error."""
    for _ in range(max_strokes):
        if not _ok(min_steps_left + 4):
            break
        err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
        if err["aligned"]:
            break
        b = err["block"]
        if err["dist"] > dist_tol:
            d = max(err["dist"], 1e-6)
            ux, uy = err["dx"] / d, err["dy"] / d
            px, py = -uy, ux
            lat = _clamp(-0.12 * err["dyaw"], -0.025, 0.025)
            lx, ly = b["x"] + lat * px, b["y"] + lat * py
            _push_line(b["x"], b["y"], lx, ly, ux, uy, min(standoff, 0.115),
                       z_push, z_safe, min_steps_left, max_pushes=6)
        else:
            s = 1.0 if err["dyaw"] > 0.0 else -1.0
            c, sn = math.cos(b["yaw"]), math.sin(b["yaw"])
            ex, ey = (c, sn), (-sn, c)
            if ey[0] * err["dx"] + ey[1] * err["dy"] >= 0.0:
                ux, uy = ey
                rx, ry = s * 0.060 * ex[0], s * 0.060 * ex[1]
            else:
                ux, uy = -ey[0], -ey[1]
                rx, ry = -s * 0.060 * ex[0], -s * 0.060 * ex[1]
            _push_line(b["x"], b["y"], b["x"] + rx, b["y"] + ry, ux, uy,
                       min(standoff, 0.115), z_push, z_safe, min_steps_left, max_pushes=5)
        _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)
    return get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)


def align_block_to_goal(dist_tol=0.004, yaw_tol=0.025, max_cycles=8, min_steps_left=12):
    """Closed-loop PushT alignment combining yaw rotation, translation pushes, and fine residual strokes."""
    for _ in range(max_cycles):
        if not _ok(min_steps_left + 6):
            break
        err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
        if err["aligned"]:
            break
        if abs(err["dyaw"]) > 0.20:
            rotate_block_to_goal(yaw_tol=max(yaw_tol, 0.050), max_cycles=2,
                                 min_steps_left=min_steps_left)
        elif err["dist"] > 0.022:
            push_block_toward_goal(dist_tol=min(dist_tol, 0.006),
                                   min_steps_left=min_steps_left)
        else:
            fine_align_block(dist_tol=dist_tol, yaw_tol=yaw_tol,
                             max_strokes=4, min_steps_left=min_steps_left)

    if _ok(min_steps_left + 6):
        err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
        if (not err["aligned"]) and (err["dist"] <= 0.020 or abs(err["dyaw"]) > yaw_tol):
            fine_align_block(dist_tol=dist_tol, yaw_tol=yaw_tol,
                             max_strokes=3, min_steps_left=min_steps_left)
    return get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)

# HYPOTHESIS: Add a tightly gated post-alignment micro-polish for near-goal residual center and small yaw error, leaving the working coarse tolerances and steering unchanged.

import math
import numpy as np

X_MIN, X_MAX = -0.53, 0.23
Y_MIN, Y_MAX = -0.43, 0.43
Z_MIN, Z_MAX = 0.012, 0.32
Z_SAFE = 0.110
Z_PUSH = 0.020


def _clamp(val, lo, hi):
    return max(lo, min(hi, float(val)))


def _clamp_xyz(x, y, z):
    return (
        _clamp(x, X_MIN, X_MAX),
        _clamp(y, Y_MIN, Y_MAX),
        _clamp(z, Z_MIN, Z_MAX),
    )


def _wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _move_clamped(x, y, z, tol=0.005, max_steps=30, speed=1.0):
    left = get_progress()["steps_left"]
    if left <= 0:
        return get_ee_pos()
    cx, cy, cz = _clamp_xyz(x, y, z)
    return move_ee(cx, cy, cz, tol=tol, max_steps=min(max_steps, left), speed=speed)


def _lift_safe(z_safe=0.110, min_steps_left=4):
    if get_progress()["steps_left"] <= min_steps_left:
        return get_ee_pos()
    ex, ey, ez = get_ee_pos()
    if ez < z_safe - 0.015:
        return _move_clamped(ex, ey, z_safe, tol=0.010, max_steps=20, speed=1.0)
    return (ex, ey, ez)


def _drop_clear(bx, by, base_angle, radius=0.145, z_push=0.020, z_safe=0.110, min_steps_left=10):
    for offset in (0.0, 0.35, -0.35, 0.75, -0.75, 1.15, -1.15):
        if get_progress()["steps_left"] <= min_steps_left:
            return False
        ang = base_angle + offset
        tx, ty, _ = _clamp_xyz(bx + radius * math.cos(ang), by + radius * math.sin(ang), z_push)
        if math.hypot(tx - bx, ty - by) < 0.105:
            continue
        _, clear = safe_approach(tx, ty, z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)
        if clear:
            return True
    return False


def get_pose_error(dist_tol=0.006, yaw_tol=0.04):
    """Return block/goal poses, translation and wrapped yaw errors, and alignment flag."""
    block = get_block_pose()
    goal = get_goal_pose()
    dx = goal["x"] - block["x"]
    dy = goal["y"] - block["y"]
    dist = math.hypot(dx, dy)
    dyaw = _wrap_angle(goal["yaw"] - block["yaw"])
    return {
        "block": block,
        "goal": goal,
        "dx": dx,
        "dy": dy,
        "dist": dist,
        "dyaw": dyaw,
        "aligned": dist <= dist_tol and abs(dyaw) <= yaw_tol,
    }


def safe_approach(x, y, z_push=0.020, z_safe=0.110, min_steps_left=8):
    """Lift above table, transit horizontally to (x, y), and descend to z_push.
    Returns (ee_pos, is_clear) where is_clear is True if EE did not land on the block.
    """
    tx, ty, tz = _clamp_xyz(x, y, z_push)
    if get_progress()["steps_left"] <= min_steps_left:
        ee = get_ee_pos()
        return ee, ee[2] < tz + 0.009

    ex, ey, ez = get_ee_pos()
    if math.hypot(tx - ex, ty - ey) > 0.015:
        _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)
        if get_progress()["steps_left"] > min_steps_left:
            _move_clamped(tx, ty, z_safe, tol=0.010, max_steps=35, speed=1.0)

    if get_progress()["steps_left"] > min_steps_left:
        _move_clamped(tx, ty, tz, tol=0.006, max_steps=20, speed=1.0)

    ee = get_ee_pos()
    return ee, ee[2] < tz + 0.009


def _micro_polish(dist_tol=0.0018, yaw_tol=0.012, max_strokes=2, standoff=0.135,
                  z_push=0.020, z_safe=0.110, min_steps_left=8):
    """Apply a small number of bounded corrective touches when already near the goal pose."""
    for _ in range(max_strokes):
        if get_progress()["steps_left"] <= min_steps_left + 12:
            break

        err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
        if err["aligned"]:
            break

        b0 = err["block"]
        dist = err["dist"]
        dyaw = err["dyaw"]
        if dist > 1e-6:
            ux = err["dx"] / dist
            uy = err["dy"] / dist
        else:
            ux, uy = 1.0, 0.0

        trans_mode = dist > dist_tol
        if trans_mode:
            px, py = -uy, ux
            lat = _clamp(-0.16 * dyaw, -0.012, 0.012)
            cx = b0["x"] + lat * px
            cy = b0["y"] + lat * py
        else:
            s = 1.0 if dyaw > 0.0 else -1.0
            ex_v = (math.cos(b0["yaw"]), math.sin(b0["yaw"]))
            ey_v = (-math.sin(b0["yaw"]), math.cos(b0["yaw"]))
            dot_a = ey_v[0] * err["dx"] + ey_v[1] * err["dy"]
            if dot_a >= 0.0:
                ux, uy = ey_v[0], ey_v[1]
                cx = b0["x"] + s * 0.058 * ex_v[0]
                cy = b0["y"] + s * 0.058 * ex_v[1]
            else:
                ux, uy = -ey_v[0], -ey_v[1]
                cx = b0["x"] - s * 0.058 * ex_v[0]
                cy = b0["y"] - s * 0.058 * ex_v[1]

        sx = cx - standoff * ux
        sy = cy - standoff * uy
        _, clear = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe,
                                 min_steps_left=min_steps_left)
        if not clear:
            _drop_clear(b0["x"], b0["y"], math.atan2(-uy, -ux), radius=standoff,
                        z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)

        cur_x, cur_y, _ = get_ee_pos()
        b_start = get_block_pose()
        traveled = 0.0
        contacted = False
        while traveled < 0.115 and get_progress()["steps_left"] > min_steps_left:
            step = 0.016
            cur_x += step * ux
            cur_y += step * uy
            traveled += step
            _move_clamped(cur_x, cur_y, z_push, tol=0.004, max_steps=9, speed=0.80)

            b_now = get_block_pose()
            moved = math.hypot(b_now["x"] - b_start["x"], b_now["y"] - b_start["y"])
            drot = abs(_wrap_angle(b_now["yaw"] - b_start["yaw"]))
            if moved > 0.0009 or drot > 0.006:
                contacted = True
                break

        if contacted:
            base_err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
            quality = base_err["dist"] + 0.035 * abs(base_err["dyaw"])
            init_sign = 1.0 if dyaw >= 0.0 else -1.0
            cur_x, cur_y, _ = get_ee_pos()
            micro_limit = 4 if trans_mode else 3

            for _m in range(micro_limit):
                if get_progress()["steps_left"] <= min_steps_left:
                    break
                cur_err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
                if cur_err["aligned"] or get_ee_pos()[2] > z_push + 0.011:
                    break

                if trans_mode:
                    proj = cur_err["dx"] * ux + cur_err["dy"] * uy
                    if proj <= dist_tol * 0.35:
                        break
                    step = _clamp(proj * 0.55, 0.0008, 0.0030)
                else:
                    if abs(cur_err["dyaw"]) <= yaw_tol:
                        break
                    if cur_err["dyaw"] * init_sign <= yaw_tol * 0.35:
                        break
                    step = 0.0022

                cur_x += step * ux
                cur_y += step * uy
                _move_clamped(cur_x, cur_y, z_push, tol=0.003, max_steps=7, speed=0.40)

                new_err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
                new_quality = new_err["dist"] + 0.035 * abs(new_err["dyaw"])
                if new_quality > quality + 1e-5:
                    break
                quality = new_quality

        if get_progress()["steps_left"] > min_steps_left + 4:
            ex, ey, _ = get_ee_pos()
            _move_clamped(ex - 0.014 * ux, ey - 0.014 * uy, z_push,
                          tol=0.005, max_steps=8, speed=0.55)
        _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)

    return get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)


def rotate_block_to_goal(yaw_tol=0.12, max_cycles=4, lever=0.075, standoff=0.140,
                         z_push=0.020, z_safe=0.110, min_steps_left=15):
    """Rotate the T-block toward goal yaw via closed-loop crossbar lever-arm pushes.
    Chooses the push direction that also translates toward the goal and stops on alignment.
    """
    for _ in range(max_cycles):
        if get_progress()["steps_left"] <= min_steps_left + 15:
            break
        err = get_pose_error(yaw_tol=yaw_tol)
        dyaw = err["dyaw"]
        if abs(dyaw) <= yaw_tol:
            break

        b = err["block"]
        s = 1.0 if dyaw > 0 else -1.0
        ex_v = (math.cos(b["yaw"]), math.sin(b["yaw"]))
        ey_v = (-math.sin(b["yaw"]), math.cos(b["yaw"]))

        opt_a = (ey_v[0], ey_v[1], s * lever * ex_v[0], s * lever * ex_v[1])
        opt_b = (-ey_v[0], -ey_v[1], -s * lever * ex_v[0], -s * lever * ex_v[1])
        dot_a = ey_v[0] * err["dx"] + ey_v[1] * err["dy"]
        candidates = (opt_a, opt_b) if dot_a >= 0.0 else (opt_b, opt_a)

        chosen = candidates[0]
        for cand in candidates:
            ux, uy, rx, ry = cand
            sx, sy, _ = _clamp_xyz(b["x"] + rx - standoff * ux,
                                   b["y"] + ry - standoff * uy, z_push)
            if math.hypot(sx - b["x"], sy - b["y"]) >= 0.105:
                chosen = cand
                break

        ux, uy, rx, ry = chosen
        b0x, b0y = b["x"], b["y"]
        sx = b0x + rx - standoff * ux
        sy = b0y + ry - standoff * uy
        _, clear = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe,
                                 min_steps_left=min_steps_left)
        if not clear:
            _drop_clear(b0x, b0y, math.atan2(-uy, -ux), radius=standoff,
                        z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)

        cur_d = -standoff
        max_d = 0.13 if abs(dyaw) > 0.5 else 0.07
        contacted = False
        b_start = get_block_pose()

        while cur_d < max_d and get_progress()["steps_left"] > min_steps_left:
            cur_err = get_pose_error(yaw_tol=yaw_tol)
            if abs(cur_err["dyaw"]) <= yaw_tol or cur_err["dyaw"] * s < yaw_tol * 0.4:
                break
            if get_ee_pos()[2] > z_push + 0.011:
                break

            if not contacted:
                step = 0.032
                spd = 1.0
            else:
                step = 0.028 if abs(cur_err["dyaw"]) > 0.35 else 0.016
                spd = 0.85 if abs(cur_err["dyaw"]) > 0.35 else 0.60

            cur_d = min(cur_d + step, max_d)
            tx = b0x + rx + cur_d * ux
            ty = b0y + ry + cur_d * uy
            _move_clamped(tx, ty, z_push, tol=0.006, max_steps=12, speed=spd)

            b_now = get_block_pose()
            if not contacted:
                moved = math.hypot(b_now["x"] - b_start["x"], b_now["y"] - b_start["y"])
                drot = abs(_wrap_angle(b_now["yaw"] - b_start["yaw"]))
                if moved > 0.002 or drot > 0.015:
                    contacted = True

        _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)

    return get_pose_error(yaw_tol=yaw_tol)


def push_block_toward_goal(dist_tol=0.010, max_yaw_drift=0.28, k_yaw=0.14, max_lat=0.045,
                           standoff=0.145, z_push=0.020, z_safe=0.110, min_steps_left=15):
    """Push the T-block toward the goal with proportional lateral yaw steering.
    Uses fast free-space approach until contact, then closed-loop stepping with early stop.
    """
    err = get_pose_error(dist_tol=dist_tol)
    if err["dist"] <= dist_tol or get_progress()["steps_left"] <= min_steps_left + 15:
        return err

    b0 = err["block"]
    ux = err["dx"] / err["dist"]
    uy = err["dy"] / err["dist"]
    px, py = -uy, ux

    lat = _clamp(-k_yaw * err["dyaw"], -max_lat, max_lat)
    sx = b0["x"] - standoff * ux + lat * px
    sy = b0["y"] - standoff * uy + lat * py
    _, clear = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe,
                             min_steps_left=min_steps_left)
    if not clear:
        _drop_clear(b0["x"], b0["y"], math.atan2(-uy, -ux), radius=standoff,
                    z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)

    b_start = get_block_pose()
    cur_s = -standoff
    max_s = min(err["dist"] + 0.06, 0.24)
    contacted = False
    stall_count = 0
    prev_proj = err["dist"]

    while cur_s < max_s and get_progress()["steps_left"] > min_steps_left:
        cur_err = get_pose_error(dist_tol=dist_tol)
        proj = cur_err["dx"] * ux + cur_err["dy"] * uy
        if cur_err["dist"] <= dist_tol or proj <= dist_tol * 0.4:
            break
        if contacted and abs(cur_err["dyaw"]) > max_yaw_drift:
            break
        if get_ee_pos()[2] > z_push + 0.011:
            break

        if not contacted:
            step = 0.030
            spd = 1.0
        else:
            lat_target = _clamp(-k_yaw * cur_err["dyaw"], -max_lat, max_lat)
            lat += _clamp(lat_target - lat, -0.008, 0.008)
            step = 0.018 if proj > 0.030 else max(0.007, min(0.012, proj * 0.7))
            spd = 0.85 if proj > 0.030 else 0.60

        cur_s = min(cur_s + step, max_s)
        tx = b0["x"] + cur_s * ux + lat * px
        ty = b0["y"] + cur_s * uy + lat * py
        _move_clamped(tx, ty, z_push, tol=0.005, max_steps=12, speed=spd)

        b_now = get_block_pose()
        new_err = get_pose_error(dist_tol=dist_tol)
        new_proj = new_err["dx"] * ux + new_err["dy"] * uy

        if not contacted:
            moved = math.hypot(b_now["x"] - b_start["x"], b_now["y"] - b_start["y"])
            drot = abs(_wrap_angle(b_now["yaw"] - b_start["yaw"]))
            if moved > 0.002 or drot > 0.015:
                contacted = True
                prev_proj = new_proj
        else:
            if prev_proj - new_proj < 0.001:
                stall_count += 1
                if stall_count >= 3:
                    break
            else:
                stall_count = 0
                prev_proj = new_proj

    _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)
    return get_pose_error(dist_tol=dist_tol)


def fine_align_block(dist_tol=0.005, yaw_tol=0.035, max_strokes=6,
                     z_push=0.020, z_safe=0.110, min_steps_left=12):
    """Perform precision micro-pushes and micro-rotations to converge tightly onto the goal.
    Detects contact before micro-stepping and backs off cleanly before lifting.
    """
    for _ in range(max_strokes):
        err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
        if err["aligned"] or get_progress()["steps_left"] <= min_steps_left + 15:
            break

        b0 = err["block"]
        if err["dist"] > dist_tol:
            mode = "trans"
            ux = err["dx"] / err["dist"]
            uy = err["dy"] / err["dist"]
            px, py = -uy, ux
            lat = _clamp(-0.22 * err["dyaw"], -0.045, 0.045)
            cx = b0["x"] + lat * px
            cy = b0["y"] + lat * py
        else:
            mode = "rot"
            s = 1.0 if err["dyaw"] > 0 else -1.0
            ex_v = (math.cos(b0["yaw"]), math.sin(b0["yaw"]))
            ey_v = (-math.sin(b0["yaw"]), math.cos(b0["yaw"]))
            dot_a = ey_v[0] * err["dx"] + ey_v[1] * err["dy"]
            if dot_a >= 0.0:
                ux, uy = ey_v
                cx = b0["x"] + s * 0.065 * ex_v[0]
                cy = b0["y"] + s * 0.065 * ex_v[1]
            else:
                ux, uy = -ey_v[0], -ey_v[1]
                cx = b0["x"] - s * 0.065 * ex_v[0]
                cy = b0["y"] - s * 0.065 * ex_v[1]

        standoff = 0.135
        sx = cx - standoff * ux
        sy = cy - standoff * uy
        _, clear = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe,
                                 min_steps_left=min_steps_left)
        if not clear:
            _drop_clear(b0["x"], b0["y"], math.atan2(-uy, -ux), radius=standoff,
                        z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)

        cur_x, cur_y, _ = get_ee_pos()
        traveled = 0.0
        contacted = False
        b_start = get_block_pose()
        while traveled < 0.14 and get_progress()["steps_left"] > min_steps_left:
            step = 0.022
            cur_x += step * ux
            cur_y += step * uy
            traveled += step
            _move_clamped(cur_x, cur_y, z_push, tol=0.005, max_steps=10, speed=0.90)
            b_now = get_block_pose()
            moved = math.hypot(b_now["x"] - b_start["x"], b_now["y"] - b_start["y"])
            drot = abs(_wrap_angle(b_now["yaw"] - b_start["yaw"]))
            if moved > 0.0015 or drot > 0.012:
                contacted = True
                break

        init_dyaw = err["dyaw"]
        init_sign = 1.0 if init_dyaw >= 0.0 else -1.0
        cur_x, cur_y, _ = get_ee_pos()
        max_micro = 14 if mode == "trans" else 10

        if contacted:
            for _ in range(max_micro):
                if get_progress()["steps_left"] <= min_steps_left:
                    break
                cur_err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
                if cur_err["aligned"] or get_ee_pos()[2] > z_push + 0.011:
                    break

                if mode == "trans":
                    proj = cur_err["dx"] * ux + cur_err["dy"] * uy
                    if proj <= dist_tol * 0.4:
                        break
                    if abs(cur_err["dyaw"]) > max(0.22, abs(init_dyaw) + 0.08):
                        break
                    step = _clamp(proj * 0.8, 0.003, 0.007)
                else:
                    if abs(cur_err["dyaw"]) <= yaw_tol or cur_err["dyaw"] * init_sign <= yaw_tol * 0.3:
                        break
                    step = 0.006

                cur_x += step * ux
                cur_y += step * uy
                _move_clamped(cur_x, cur_y, z_push, tol=0.003, max_steps=8, speed=0.45)

        if get_progress()["steps_left"] > min_steps_left + 4:
            ex, ey, _ = get_ee_pos()
            _move_clamped(ex - 0.020 * ux, ey - 0.020 * uy, z_push,
                          tol=0.005, max_steps=10, speed=0.65)
        _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)

    return get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)


def align_block_to_goal(dist_tol=0.005, yaw_tol=0.035, max_cycles=10, min_steps_left=12):
    """End-to-end closed-loop PushT alignment combining coarse rotation, translation, and fine alignment.
    Exits cleanly when within tolerances or when the step budget approaches min_steps_left.
    """
    for _ in range(max_cycles):
        err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
        if err["aligned"] or get_progress()["steps_left"] <= min_steps_left + 15:
            break

        if abs(err["dyaw"]) > 0.22:
            rotate_block_to_goal(yaw_tol=0.14, max_cycles=2, min_steps_left=min_steps_left)
        elif err["dist"] > 0.018:
            push_block_toward_goal(dist_tol=0.010, min_steps_left=min_steps_left)
        else:
            fine_align_block(dist_tol=dist_tol, yaw_tol=yaw_tol, max_strokes=4,
                             min_steps_left=min_steps_left)

    final_err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
    if get_progress()["steps_left"] > min_steps_left + 16:
        near_goal = final_err["dist"] <= 0.0065 and abs(final_err["dyaw"]) <= 0.075
        needs_touch = (
            final_err["dist"] > 0.0034
            or (final_err["dist"] > 0.0028 and abs(final_err["dyaw"]) > 0.020)
            or (final_err["dist"] > 0.0025 and abs(final_err["dyaw"]) > 0.030)
        )
        if near_goal and needs_touch:
            _micro_polish(dist_tol=0.0018, yaw_tol=0.012, max_strokes=2,
                          standoff=0.135, z_push=0.020, z_safe=0.110,
                          min_steps_left=min_steps_left)

    return get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)

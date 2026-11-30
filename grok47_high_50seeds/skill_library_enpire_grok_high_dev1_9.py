# HYPOTHESIS: Veto aligned on COM-frame two-box T coverage (bar y=+0.0375, stem y=-0.05) plus the ~4 mm/~0.027 rad near-miss pocket, and creep only those in-tolerance residuals inside fine_align so coverage clears the line without restroking settled poses.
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


def _lift_safe(z_safe=Z_SAFE, min_steps_left=4):
    if get_progress()["steps_left"] <= min_steps_left:
        return get_ee_pos()
    ex, ey, ez = get_ee_pos()
    if ez < z_safe - 0.015:
        return _move_clamped(ex, ey, z_safe, tol=0.010, max_steps=20, speed=1.0)
    return (ex, ey, ez)


def _drop_clear(bx, by, base_angle, radius=0.145, z_push=Z_PUSH, z_safe=Z_SAFE, min_steps_left=10):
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


def _tee_mask(xx, yy, x, y, yaw):
    """COM-frame T: horizontal bar center (0, +0.0375), stem center (0, -0.05) toward -y."""
    yaw = float(yaw)
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xx - float(x)
    dy = yy - float(y)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    in_bar = (np.abs(lx) <= 0.10) & (np.abs(ly - 0.0375) <= 0.025)
    in_stem = (np.abs(lx) <= 0.025) & (np.abs(ly + 0.05) <= 0.075)
    return in_bar | in_stem


def _estimate_iou(block, goal):
    """Phase-averaged raster of intersection / block area for the two-box T silhouette."""
    bx = float(block["x"])
    by = float(block["y"])
    gx = float(goal["x"])
    gy = float(goal["y"])
    dist = math.hypot(gx - bx, gy - by)
    dyaw = _wrap_angle(float(goal["yaw"]) - float(block["yaw"]))
    if dist < 5e-4 and abs(dyaw) < 5e-4:
        return 1.0
    if dist > 0.08 or abs(dyaw) > 0.6:
        return 0.0
    step = 0.002
    reach = 0.16 + 0.5 * dist
    cx = 0.5 * (bx + gx)
    cy = 0.5 * (by + gy)
    base_x = np.arange(-reach, reach, step) + cx
    base_y = np.arange(-reach, reach, step) + cy
    inter_sum = 0
    block_sum = 0
    byaw = block["yaw"]
    gyaw = goal["yaw"]
    for ox, oy in ((0.0, 0.0), (0.001, 0.0), (0.0, 0.001), (0.001, 0.001)):
        xx, yy = np.meshgrid(base_x + ox, base_y + oy)
        mb = _tee_mask(xx, yy, bx, by, byaw)
        mg = _tee_mask(xx, yy, gx, gy, gyaw)
        inter_sum += int(np.count_nonzero(mb & mg))
        block_sum += int(np.count_nonzero(mb))
    if block_sum <= 0:
        return 0.0
    return float(inter_sum) / float(block_sum)


def get_pose_error(dist_tol=0.006, yaw_tol=0.04):
    """Return block/goal poses, translation and wrapped yaw errors, and alignment flag."""
    block = get_block_pose()
    goal = get_goal_pose()
    dx = goal["x"] - block["x"]
    dy = goal["y"] - block["y"]
    dist = math.hypot(dx, dy)
    dyaw = _wrap_angle(goal["yaw"] - block["yaw"])
    pose_ok = dist <= dist_tol and abs(dyaw) <= yaw_tol
    est_iou = 0.0
    aligned = False
    if pose_ok:
        est_iou = _estimate_iou(block, goal)
        # ~4 mm with ~0.027 rad still false-stops just under the coverage line.
        band = dist >= 0.0039 and abs(dyaw) >= 0.025
        aligned = (est_iou >= 0.90) and (not band)
    return {
        "block": block,
        "goal": goal,
        "dx": dx,
        "dy": dy,
        "dist": dist,
        "dyaw": dyaw,
        "est_iou": est_iou,
        "aligned": aligned,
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

        # Two equivalent lever-arm crossbar pushes giving torque of sign s
        opt_a = (ey_v[0], ey_v[1], s * lever * ex_v[0], s * lever * ex_v[1])
        opt_b = (-ey_v[0], -ey_v[1], -s * lever * ex_v[0], -s * lever * ex_v[1])
        dot_a = ey_v[0] * err["dx"] + ey_v[1] * err["dy"]
        candidates = (opt_a, opt_b) if dot_a >= 0.0 else (opt_b, opt_a)

        chosen = candidates[0]
        for cand in candidates:
            ux, uy, rx, ry = cand
            sx, sy, _ = _clamp_xyz(b["x"] + rx - standoff * ux, b["y"] + ry - standoff * uy, z_push)
            if math.hypot(sx - b["x"], sy - b["y"]) >= 0.105:
                chosen = cand
                break

        ux, uy, rx, ry = chosen
        b0x, b0y = b["x"], b["y"]
        sx = b0x + rx - standoff * ux
        sy = b0y + ry - standoff * uy
        _, clear = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)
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

    # Left normal p has p x u = -1 (CW), so lat = -k_yaw * dyaw steers yaw toward goal
    lat = _clamp(-k_yaw * err["dyaw"], -max_lat, max_lat)
    sx = b0["x"] - standoff * ux + lat * px
    sy = b0["y"] - standoff * uy + lat * py
    _, clear = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)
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


def _hyp_iou(block, goal, dx, dy, dyaw):
    hyp = {
        "x": float(block["x"]) + dx,
        "y": float(block["y"]) + dy,
        "yaw": float(block["yaw"]) + dyaw,
    }
    return _estimate_iou(hyp, goal)


def _gentle_push(ux, uy, aim_x, aim_y, step_micro, max_micro, stop_fn,
                 z_push, z_safe, min_steps_left):
    """Slow contact approach, a few micro-steps, then back off before lifting."""
    standoff = 0.135
    sx = aim_x - standoff * ux
    sy = aim_y - standoff * uy
    _, clear = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)
    if not clear:
        _drop_clear(aim_x, aim_y, math.atan2(-uy, -ux), radius=standoff,
                    z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)

    cur_x, cur_y, _ = get_ee_pos()
    traveled = 0.0
    contacted = False
    b_start = get_block_pose()
    while traveled < 0.15 and get_progress()["steps_left"] > min_steps_left:
        b_live = get_block_pose()
        ee_to_b = math.hypot(b_live["x"] - cur_x, b_live["y"] - cur_y)
        if ee_to_b > 0.12:
            step = 0.016
            spd = 0.85
        elif ee_to_b > 0.090:
            step = 0.006
            spd = 0.60
        else:
            step = 0.0025
            spd = 0.40
        cur_x += step * ux
        cur_y += step * uy
        traveled += step
        _move_clamped(cur_x, cur_y, z_push, tol=0.004, max_steps=8, speed=spd)
        if get_ee_pos()[2] > z_push + 0.011:
            break
        b_now = get_block_pose()
        moved = math.hypot(b_now["x"] - b_start["x"], b_now["y"] - b_start["y"])
        drot = abs(_wrap_angle(b_now["yaw"] - b_start["yaw"]))
        if moved > 0.0010 or drot > 0.008:
            contacted = True
            break

    if contacted:
        cur_x, cur_y, _ = get_ee_pos()
        for _ in range(max_micro):
            if get_progress()["steps_left"] <= min_steps_left:
                break
            if get_ee_pos()[2] > z_push + 0.011:
                break
            if stop_fn():
                break
            cur_x += step_micro * ux
            cur_y += step_micro * uy
            _move_clamped(cur_x, cur_y, z_push, tol=0.003, max_steps=6, speed=0.40)

    if get_progress()["steps_left"] > min_steps_left + 4:
        ex, ey, _ = get_ee_pos()
        _move_clamped(ex - 0.016 * ux, ey - 0.016 * uy, z_push, tol=0.005, max_steps=8, speed=0.60)
    _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)
    return contacted


def _creep_near_miss(err, dist_tol=0.005, yaw_tol=0.035, z_push=0.020, z_safe=0.110, min_steps_left=12):
    """One gentle translation or yaw creep for an in-tolerance silhouette near-miss."""
    if get_progress()["steps_left"] <= min_steps_left + 20:
        return False
    if err["est_iou"] < 0.20:
        return False

    block = err["block"]
    goal = err["goal"]
    base = float(err["est_iou"])
    probes = []
    if err["dist"] > 0.0015:
        mag = min(0.0032, max(0.0016, err["dist"] * 0.70))
        ux = err["dx"] / err["dist"]
        uy = err["dy"] / err["dist"]
        probes.append(("trans", _hyp_iou(block, goal, mag * ux, mag * uy, 0.0) - base))
    if abs(err["dyaw"]) > 0.010:
        ys = math.copysign(min(0.016, max(0.008, abs(err["dyaw"]) * 0.55)), err["dyaw"])
        probes.append(("rot", _hyp_iou(block, goal, 0.0, 0.0, ys) - base))
    if not probes:
        return False

    mode, best_gain = max(probes, key=lambda item: item[1])
    if best_gain < -0.008:
        return False
    # If geometry prefers the other residual and it is clearly helpful, take it.
    if mode == "rot" and abs(err["dyaw"]) <= 0.012 and err["dist"] > 0.0025:
        mode = "trans"
    if mode == "trans" and err["dist"] <= 0.0022 and abs(err["dyaw"]) > 0.012:
        mode = "rot"

    b0 = block
    if mode == "trans":
        if err["dist"] <= 1e-4:
            return False
        ux = err["dx"] / err["dist"]
        uy = err["dy"] / err["dist"]
        px, py = -uy, ux
        lat = _clamp(-0.16 * err["dyaw"], -0.025, 0.025)
        aim_x = b0["x"] + lat * px
        aim_y = b0["y"] + lat * py

        def stop_fn():
            e = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
            proj = e["dx"] * ux + e["dy"] * uy
            if e["dist"] <= 0.0022 or proj <= 0.0008:
                return True
            if e["dist"] > err["dist"] + 0.0025:
                return True
            if abs(e["dyaw"]) > abs(err["dyaw"]) + 0.018:
                return True
            if e["est_iou"] < base - 0.012:
                return True
            if e["dist"] <= 0.0034 and abs(e["dyaw"]) <= 0.018 and e["est_iou"] >= 0.90:
                return True
            return False

        contacted = _gentle_push(
            ux, uy, aim_x, aim_y, 0.0020, 3, stop_fn, z_push, z_safe, min_steps_left
        )
    else:
        s = 1.0 if err["dyaw"] > 0.0 else -1.0
        ex_v = (math.cos(b0["yaw"]), math.sin(b0["yaw"]))
        ey_v = (-math.sin(b0["yaw"]), math.cos(b0["yaw"]))
        dot_a = ey_v[0] * err["dx"] + ey_v[1] * err["dy"]
        if dot_a >= 0.0:
            ux, uy = ey_v
            aim_x = b0["x"] + s * 0.065 * ex_v[0]
            aim_y = b0["y"] + s * 0.065 * ex_v[1]
        else:
            ux, uy = -ey_v[0], -ey_v[1]
            aim_x = b0["x"] - s * 0.065 * ex_v[0]
            aim_y = b0["y"] - s * 0.065 * ex_v[1]
        init_sign = s

        def stop_fn():
            e = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
            # Zero-crossing / enough yaw closure, without demanding the loose outer tol.
            if abs(e["dyaw"]) <= 0.012 or e["dyaw"] * init_sign <= 0.0:
                return True
            if e["dist"] > err["dist"] + 0.0045:
                return True
            if abs(e["dyaw"]) > abs(err["dyaw"]) + 0.012:
                return True
            if e["est_iou"] < base - 0.012:
                return True
            if e["dist"] <= 0.0034 and abs(e["dyaw"]) <= 0.018 and e["est_iou"] >= 0.90:
                return True
            return False

        contacted = _gentle_push(
            ux, uy, aim_x, aim_y, 0.0016, 4, stop_fn, z_push, z_safe, min_steps_left
        )

    if not contacted:
        return False
    new = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
    if new["aligned"]:
        return True
    if new["est_iou"] >= base + 0.002:
        return True
    if new["est_iou"] >= base - 0.003 and abs(new["dyaw"]) < abs(err["dyaw"]) - 0.006 and new["dist"] <= err["dist"] + 0.0025:
        return True
    if new["est_iou"] >= base - 0.003 and new["dist"] < err["dist"] - 0.0010 and abs(new["dyaw"]) <= abs(err["dyaw"]) + 0.010:
        return True
    return False


def fine_align_block(dist_tol=0.005, yaw_tol=0.035, max_strokes=6,
                     z_push=0.020, z_safe=0.110, min_steps_left=12):
    """Perform precision micro-pushes and micro-rotations to converge tightly onto the goal.
    Detects contact before micro-stepping and backs off cleanly before lifting.
    """
    for _ in range(max_strokes):
        err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
        if err["aligned"] or get_progress()["steps_left"] <= min_steps_left + 15:
            break

        # In-tolerance but silhouette still short: creep only this residual, then reassess.
        if err["dist"] <= dist_tol and abs(err["dyaw"]) <= yaw_tol:
            if not _creep_near_miss(
                err,
                dist_tol=dist_tol,
                yaw_tol=yaw_tol,
                z_push=z_push,
                z_safe=z_safe,
                min_steps_left=min_steps_left,
            ):
                break
            continue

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
        _, clear = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)
        if not clear:
            _drop_clear(b0["x"], b0["y"], math.atan2(-uy, -ux), radius=standoff,
                        z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)

        # Phase A: fast approach through free space until block contact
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

        # Phase B: slow micro-steps with closed-loop stopping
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

        # Back off slightly before lifting to avoid dragging the block
        if get_progress()["steps_left"] > min_steps_left + 4:
            ex, ey, _ = get_ee_pos()
            _move_clamped(ex - 0.020 * ux, ey - 0.020 * uy, z_push, tol=0.005, max_steps=10, speed=0.65)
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
            fine_align_block(dist_tol=dist_tol, yaw_tol=yaw_tol, max_strokes=4, min_steps_left=min_steps_left)

    return get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)

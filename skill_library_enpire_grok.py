# HYPOTHESIS: unfreeze ~3mm poses whose predicted coverage is only ~0.91 so a short nudge can clear 0.90, and track close-range rotation so ~0.12 rad residuals shrink instead of stalling or timing out
import math
import numpy as np

X_MIN, X_MAX = -0.53, 0.23
Y_MIN, Y_MAX = -0.43, 0.43
Z_MIN, Z_MAX = 0.012, 0.32
Z_SAFE = 0.110
Z_PUSH = 0.020

# T in the pose frame: bar along local x through the origin, stem along +y.
# Centers put the union COM at local y = 0.0375 and keep the crossbar on y = 0.
_TEE_AREA = 0.0175
_BAR_Y = -0.005357
_STEM_Y = 0.094643
_BAR_HX, _BAR_HY = 0.10, 0.025
_STEM_HX, _STEM_HY = 0.025, 0.075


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


def _rect_corners(cx, cy, yaw, hx, hy):
    c = math.cos(yaw)
    s = math.sin(yaw)
    pts = []
    for lx, ly in ((hx, -hy), (hx, hy), (-hx, hy), (-hx, -hy)):
        pts.append((cx + c * lx - s * ly, cy + s * lx + c * ly))
    return pts


def _left_of(p, a, b):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-9


def _seg_hit(p, q, a, b):
    rx = q[0] - p[0]
    ry = q[1] - p[1]
    sx = b[0] - a[0]
    sy = b[1] - a[1]
    den = rx * sy - ry * sx
    if abs(den) < 1e-12:
        return ((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5)
    t = ((a[0] - p[0]) * sy - (a[1] - p[1]) * sx) / den
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return (p[0] + t * rx, p[1] + t * ry)


def _clip_poly(subj, clip):
    out = subj
    n_clip = len(clip)
    for i in range(n_clip):
        if not out:
            return []
        inp = out
        out = []
        a = clip[i]
        b = clip[(i + 1) % n_clip]
        s = inp[-1]
        for e in inp:
            e_in = _left_of(e, a, b)
            s_in = _left_of(s, a, b)
            if e_in:
                if not s_in:
                    out.append(_seg_hit(s, e, a, b))
                out.append(e)
            elif s_in:
                out.append(_seg_hit(s, e, a, b))
            s = e
    return out


def _poly_area(poly):
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _tee_rects(x, y, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)

    def world(lx, ly):
        return (x + c * lx - s * ly, y + s * lx + c * ly)

    bx, by = world(0.0, _BAR_Y)
    sx, sy = world(0.0, _STEM_Y)
    return (
        (bx, by, yaw, _BAR_HX, _BAR_HY),
        (sx, sy, yaw, _STEM_HX, _STEM_HY),
    )


def _tee_iou(block, goal):
    """Pure-geometry intersection of the two T rectangles over their union."""
    br = _tee_rects(block["x"], block["y"], block["yaw"])
    gr = _tee_rects(goal["x"], goal["y"], goal["yaw"])
    inter = 0.0
    for b in br:
        bc = _rect_corners(*b)
        for g in gr:
            inter += _poly_area(_clip_poly(bc, _rect_corners(*g)))
    if inter < 0.0:
        inter = 0.0
    if inter > _TEE_AREA:
        inter = _TEE_AREA
    union = 2.0 * _TEE_AREA - inter
    if union <= 1e-9:
        return 0.0
    return inter / union


def get_pose_error(dist_tol=0.006, yaw_tol=0.04):
    """Return block/goal poses, translation and wrapped yaw errors, and alignment flag."""
    block = get_block_pose()
    goal = get_goal_pose()
    dx = goal["x"] - block["x"]
    dy = goal["y"] - block["y"]
    dist = math.hypot(dx, dy)
    dyaw = _wrap_angle(goal["yaw"] - block["yaw"])
    if dist < 1e-5 and abs(dyaw) < 1e-5:
        est = 1.0
    else:
        est = _tee_iou(block, goal)
    if dist <= 0.0012 and abs(dyaw) <= 0.006 and est < 0.5:
        est = 1.0
    pose_ok = dist <= dist_tol and abs(dyaw) <= yaw_tol
    very_tight = dist <= 0.0018 and abs(dyaw) <= 0.010
    # Pose tolerances alone freeze ~0.89 placements. A ~3.2 mm residual whose
    # predicted coverage is still under 0.914 is the same near-miss (do not freeze).
    # Wider residuals still need high predicted coverage. Sub-3.2 mm poses with
    # coverage >= 0.905 stay frozen so already-good seeds are not nudged again.
    residual_risk = (dist >= 0.0035 and est < 0.955) or (dist >= 0.00315 and est < 0.914)
    aligned = very_tight or (pose_ok and est >= 0.905 and not residual_risk)
    return {
        "block": block,
        "goal": goal,
        "dx": dx,
        "dy": dy,
        "dist": dist,
        "dyaw": dyaw,
        "est_iou": est,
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
                         z_push=0.020, z_safe=0.110, min_steps_left=15, max_push=0.0):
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
        if max_push > 0.0:
            max_d = max_push
        else:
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
                ady = abs(cur_err["dyaw"])
                if ady > 0.35:
                    step = 0.028
                    spd = 0.85
                elif ady > 0.16:
                    step = 0.014
                    spd = 0.70
                else:
                    step = 0.008
                    spd = 0.55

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
        # Passed the pose origin without ever touching: the ray missed (edge clamp / thin stem).
        if (not contacted) and cur_s > 0.045:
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

    if (not contacted) and err["dist"] > 0.025 and get_progress()["steps_left"] > min_steps_left + 20:
        base = math.atan2(uy, ux)
        for offset in (0.70, -0.70, 1.15, -1.15):
            if get_progress()["steps_left"] <= min_steps_left + 12:
                break
            ang = base + offset
            dux = math.cos(ang)
            duy = math.sin(ang)
            if dux * ux + duy * uy < 0.40:
                continue
            b1 = get_block_pose()
            _, clear = safe_approach(
                b1["x"] - 0.150 * dux, b1["y"] - 0.150 * duy,
                z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left,
            )
            if not clear:
                continue
            ex, ey, _ = get_ee_pos()
            b_ref = get_block_pose()
            for _ in range(8):
                if get_progress()["steps_left"] <= min_steps_left:
                    break
                ex += 0.016 * dux
                ey += 0.016 * duy
                _move_clamped(ex, ey, z_push, tol=0.006, max_steps=8, speed=0.90)
                b2 = get_block_pose()
                if math.hypot(b2["x"] - b_ref["x"], b2["y"] - b_ref["y"]) > 0.004 or abs(
                    _wrap_angle(b2["yaw"] - b_ref["yaw"])
                ) > 0.02:
                    contacted = True
                    break
            if contacted:
                break

    _lift_safe(z_safe=z_safe, min_steps_left=min_steps_left)
    return get_pose_error(dist_tol=dist_tol)


def fine_align_block(dist_tol=0.005, yaw_tol=0.035, max_strokes=6,
                     z_push=0.020, z_safe=0.110, min_steps_left=12):
    """Perform precision micro-pushes and micro-rotations to converge tightly onto the goal.
    Detects contact before micro-stepping and backs off cleanly before lifting.
    """
    yaw_flip = False
    force_mode = None
    prev_score = None
    stall_strokes = 0

    for _ in range(max_strokes):
        err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
        if err["aligned"] or get_progress()["steps_left"] <= min_steps_left + 15:
            break

        score = err["est_iou"] - 0.55 * abs(err["dyaw"]) - 1.15 * err["dist"]
        if prev_score is not None and score <= prev_score + 0.004:
            stall_strokes += 1
            yaw_flip = not yaw_flip
            force_mode = "rot" if abs(err["dyaw"]) >= 0.05 else "trans"
            if stall_strokes >= 3 and err["dist"] < 0.030 and abs(err["dyaw"]) < 0.20:
                break
        else:
            stall_strokes = 0
        prev_score = score

        b0 = err["block"]
        yaw_abs = abs(err["dyaw"])
        if force_mode == "rot":
            mode = "rot"
        elif force_mode == "trans":
            mode = "trans"
        elif yaw_abs > 0.055:
            mode = "rot"
        elif err["dist"] > dist_tol or (err["est_iou"] < 0.925 and err["dist"] >= 0.0016):
            mode = "trans"
        else:
            mode = "rot" if yaw_abs > yaw_tol else "trans"
        force_mode = None

        lever = 0.065
        side = 1.0
        if mode == "trans":
            if err["dist"] < 1e-8:
                break
            ux = err["dx"] / err["dist"]
            uy = err["dy"] / err["dist"]
            px, py = -uy, ux
            if err["dist"] < 0.012:
                lat = _clamp(-0.10 * err["dyaw"], -0.016, 0.016)
            else:
                lat = _clamp(-0.22 * err["dyaw"], -0.045, 0.045)
            if yaw_flip:
                lat = -lat
            cx = b0["x"] + lat * px
            cy = b0["y"] + lat * py
        else:
            s = 1.0 if err["dyaw"] > 0 else -1.0
            ex_v = (math.cos(b0["yaw"]), math.sin(b0["yaw"]))
            ey_v = (-math.sin(b0["yaw"]), math.cos(b0["yaw"]))
            lever = 0.090 if yaw_abs > 0.06 else 0.065
            dot_a = ey_v[0] * err["dx"] + ey_v[1] * err["dy"]
            use_pos = dot_a >= 0.0
            if yaw_flip:
                use_pos = not use_pos
            if use_pos:
                side = 1.0
                ux, uy = ey_v
            else:
                side = -1.0
                ux, uy = -ey_v[0], -ey_v[1]
            cx = b0["x"] + s * lever * ex_v[0]
            cy = b0["y"] + s * lever * ex_v[1]

        standoff = 0.125 if err["dist"] < 0.020 else 0.135
        sx = cx - standoff * ux
        sy = cy - standoff * uy
        _, clear = safe_approach(sx, sy, z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)
        if not clear:
            _drop_clear(b0["x"], b0["y"], math.atan2(-uy, -ux), radius=standoff,
                        z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left)

        # Phase A: approach through free space until block contact.
        # Close translations slow down before contact so a few mm are not shoved past the goal.
        close_trans = mode == "trans" and err["dist"] <= 0.012
        cur_x, cur_y, _ = get_ee_pos()
        traveled = 0.0
        contacted = False
        b_start = get_block_pose()
        travel_cap = 0.125 if err["dist"] < 0.03 else 0.145
        while traveled < travel_cap and get_progress()["steps_left"] > min_steps_left:
            if close_trans and traveled >= 0.045:
                step = 0.004
            else:
                step = 0.018
            cur_x += step * ux
            cur_y += step * uy
            traveled += step
            _move_clamped(cur_x, cur_y, z_push, tol=0.005, max_steps=10, speed=0.85)
            b_now = get_block_pose()
            moved = math.hypot(b_now["x"] - b_start["x"], b_now["y"] - b_start["y"])
            drot = abs(_wrap_angle(b_now["yaw"] - b_start["yaw"]))
            if close_trans:
                hit = moved > 0.0008 or drot > 0.008
            else:
                hit = moved > 0.0015 or drot > 0.012
            if hit:
                contacted = True
                break

        if (not contacted) and err["dist"] > 0.030 and get_progress()["steps_left"] > min_steps_left + 8:
            alt = math.atan2(uy, ux) + (0.65 if not yaw_flip else -0.65)
            dux = math.cos(alt)
            duy = math.sin(alt)
            b1 = get_block_pose()
            _, clear = safe_approach(
                b1["x"] - 0.140 * dux, b1["y"] - 0.140 * duy,
                z_push=z_push, z_safe=z_safe, min_steps_left=min_steps_left,
            )
            if clear:
                ex, ey, _ = get_ee_pos()
                b_ref = get_block_pose()
                for _ in range(6):
                    if get_progress()["steps_left"] <= min_steps_left:
                        break
                    ex += 0.016 * dux
                    ey += 0.016 * duy
                    _move_clamped(ex, ey, z_push, tol=0.006, max_steps=8, speed=0.85)
                    b2 = get_block_pose()
                    if math.hypot(b2["x"] - b_ref["x"], b2["y"] - b_ref["y"]) > 0.003:
                        contacted = True
                        ux, uy = dux, duy
                        break

        # Phase B: slow micro-steps with closed-loop stopping
        init_dyaw = err["dyaw"]
        init_sign = 1.0 if init_dyaw >= 0.0 else -1.0
        cur_x, cur_y, _ = get_ee_pos()
        if mode == "rot" and yaw_abs > 0.08:
            max_micro = 16
        elif mode == "trans":
            max_micro = 12
        else:
            max_micro = 10
        prev_metric = None
        start_est = err["est_iou"]
        flat = 0

        if contacted and mode == "rot":
            for _ in range(max_micro):
                if get_progress()["steps_left"] <= min_steps_left:
                    break
                cur_err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
                if cur_err["aligned"] or get_ee_pos()[2] > z_push + 0.011:
                    break
                if abs(cur_err["dyaw"]) <= 0.010 or cur_err["dyaw"] * init_sign <= 0.004:
                    break
                if cur_err["dist"] > err["dist"] + 0.020 and err["dist"] < 0.035:
                    break
                if prev_metric is not None and abs(cur_err["dyaw"]) > prev_metric + 0.008:
                    break
                if prev_metric is not None and abs(cur_err["dyaw"]) > prev_metric - 0.003:
                    flat += 1
                    if flat >= 4:
                        break
                else:
                    flat = 0
                prev_metric = abs(cur_err["dyaw"])
                step = 0.009 if abs(cur_err["dyaw"]) > 0.06 else 0.004
                bc = cur_err["block"]
                ex_v = (math.cos(bc["yaw"]), math.sin(bc["yaw"]))
                ey_v = (-math.sin(bc["yaw"]), math.cos(bc["yaw"]))
                ux_r = side * ey_v[0]
                uy_r = side * ey_v[1]
                cx_r = bc["x"] + init_sign * lever * ex_v[0]
                cy_r = bc["y"] + init_sign * lever * ex_v[1]
                tx = cx_r + 0.010 * ux_r
                ty = cy_r + 0.010 * uy_r
                ex, ey, _ = get_ee_pos()
                vx = tx - ex
                vy = ty - ey
                nrm = math.hypot(vx, vy)
                if nrm < 0.002:
                    vx, vy = ux_r, uy_r
                    nrm = 1.0
                cur_x = ex + step * vx / nrm
                cur_y = ey + step * vy / nrm
                ux, uy = ux_r, uy_r
                _move_clamped(cur_x, cur_y, z_push, tol=0.003, max_steps=8, speed=0.40)
        elif contacted:
            for _ in range(max_micro):
                if get_progress()["steps_left"] <= min_steps_left:
                    break
                cur_err = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
                if cur_err["aligned"] or get_ee_pos()[2] > z_push + 0.011:
                    break
                if cur_err["est_iou"] >= 0.94 and cur_err["dist"] <= 0.006 and abs(cur_err["dyaw"]) <= 0.04:
                    break
                if start_est - cur_err["est_iou"] > 0.025 and cur_err["dist"] < 0.020:
                    break

                if cur_err["dist"] > 1e-6 and err["dist"] <= 0.025:
                    gx = cur_err["dx"] / cur_err["dist"]
                    gy = cur_err["dy"] / cur_err["dist"]
                    ux = 0.80 * ux + 0.20 * gx
                    uy = 0.80 * uy + 0.20 * gy
                    nrm = math.hypot(ux, uy)
                    if nrm > 1e-8:
                        ux, uy = ux / nrm, uy / nrm
                proj = cur_err["dx"] * ux + cur_err["dy"] * uy
                if proj <= 0.0012:
                    break
                if abs(cur_err["dyaw"]) > max(0.12, abs(init_dyaw) + 0.045):
                    break
                if prev_metric is not None and proj > prev_metric + 0.0003:
                    break
                prev_metric = proj
                if proj > 0.012:
                    step = _clamp(proj * 0.70, 0.005, 0.008)
                else:
                    step = _clamp(proj * 0.45, 0.0015, 0.0035)

                cur_x += step * ux
                cur_y += step * uy
                _move_clamped(cur_x, cur_y, z_push, tol=0.003, max_steps=8, speed=0.40)

        # Back off slightly before lifting to avoid dragging the block.
        # Close strokes use a shorter retreat so a 3 mm correction is not pulled back off the goal.
        if get_progress()["steps_left"] > min_steps_left + 4:
            ex, ey, _ = get_ee_pos()
            latest = get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)
            if mode == "rot" and abs(latest["dyaw"]) > 0.08:
                backoff = 0.010
            elif mode == "rot" or latest["dist"] < 0.016:
                backoff = 0.006
            else:
                backoff = 0.020
            _move_clamped(ex - backoff * ux, ey - backoff * uy, z_push, tol=0.005, max_steps=10, speed=0.65)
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

        ady = abs(err["dyaw"])
        if ady > 0.22:
            rotate_block_to_goal(yaw_tol=0.14, max_cycles=2, min_steps_left=min_steps_left)
        elif ady > 0.09 and err["dist"] <= 0.040:
            rotate_block_to_goal(
                yaw_tol=0.065, max_cycles=1, lever=0.085, max_push=0.045,
                min_steps_left=min_steps_left,
            )
        elif err["dist"] > 0.018:
            push_block_toward_goal(dist_tol=0.010, min_steps_left=min_steps_left)
        else:
            fine_align_block(dist_tol=dist_tol, yaw_tol=yaw_tol, max_strokes=4, min_steps_left=min_steps_left)

    return get_pose_error(dist_tol=dist_tol, yaw_tol=yaw_tol)

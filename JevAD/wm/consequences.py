"""
Consequences of a rollout computed only from vehicle states (what a world model predicts) and the map.

A rollout is a list of frames. frames[0] is the state at decision time t; frame k is at time k * frame_dt.
Each frame maps a vehicle id to (x, y, vx, vy, heading) in world coordinates; the ego has id EGO.
Static obstacles come from the map as (x, y, heading, length, width).

The result has the same keys and semantics as JevAD.preview.preview_actions for one action, so it can be
rendered with JevAD.preview.outcome_text and compared with the simulator preview.
"""
import math

import numpy as np

from highway_env import utils

EGO = "ego"
CAR_LENGTH, CAR_WIDTH = 5.0, 2.0      # highway-env Vehicle.LENGTH / WIDTH
DECISION_DT = 0.5                      # one decision step
CHECK_DT = 0.05                        # collision checks at the simulator's preview rate (20 Hz)


def polygon(x, y, heading, length=CAR_LENGTH, width=CAR_WIDTH):
    """Same corners as highway_env RoadObject.polygon()."""
    pts = np.array([[-length / 2, -width / 2], [-length / 2, width / 2],
                    [length / 2, width / 2], [length / 2, -width / 2]]).T
    c, s = math.cos(heading), math.sin(heading)
    pts = (np.array([[c, -s], [s, c]]) @ pts).T + np.array([x, y])
    return np.vstack([pts, pts[0:1]])


def _hermite(p0, v0, p1, v1, T, tau):
    """Cubic Hermite interpolation of position with endpoint velocities, tau in [0, T]."""
    s = tau / T
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1


def _hermite_velocity(p0, v0, p1, v1, T, tau):
    s = tau / T
    d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    return (d00 * p0 + d10 * T * v0 + d01 * p1 + d11 * T * v1) / T


def _interp_state(a, b, T, tau):
    """State (x, y, vx, vy, heading) at tau in [0, T] between frame states a and b."""
    p0, v0, p1, v1 = np.array(a[:2]), np.array(a[2:4]), np.array(b[:2]), np.array(b[2:4])
    pos = _hermite(p0, v0, p1, v1, T, tau)
    vel = _hermite_velocity(p0, v0, p1, v1, T, tau)
    dh = (b[4] - a[4] + math.pi) % (2 * math.pi) - math.pi
    return pos[0], pos[1], vel[0], vel[1], a[4] + dh * tau / T


def _contact(ego, other, length=CAR_LENGTH, width=CAR_WIDTH):
    """
    highway-env's rule (RoadObject.handle_collisions + Vehicle.step): a vehicle is marked crashed when the
    footprints overlap now, or when they would overlap within one step at constant velocity (the impact is then
    applied, and the crash flag set, at the next step). `ego` and `other` are (x, y, vx, vy, heading).
    Returns 0 (crashed now), 1 (crashed at the next step) or None.
    """
    ex, ey, evx, evy, eh = ego
    ox, oy, ovx, ovy, oh = other
    if math.hypot(ox - ex, oy - ey) > 15.0:  # far apart: no contact possible within one step
        return None
    intersecting, will_intersect, _ = utils.are_polygons_intersecting(
        polygon(ex, ey, eh), polygon(ox, oy, oh, length, width),
        np.array([evx, evy]) * CHECK_DT, np.array([ovx, ovy]) * CHECK_DT)
    return 0 if intersecting else 1 if will_intersect else None


def first_collision(frames, frame_dt, obstacles):
    """Time (s) at which the simulator would mark the ego as crashed, or None within the horizon."""
    n_checks = int(round(frame_dt / CHECK_DT))
    horizon = (len(frames) - 1) * frame_dt
    for k in range(1, len(frames)):
        a_frame, b_frame = frames[k - 1], frames[k]
        others = [v for v in b_frame if v != EGO and v in a_frame]
        for j in range(1, n_checks + 1):
            tau = (k - 1) * frame_dt + j * CHECK_DT
            ego = _interp_state(a_frame[EGO], b_frame[EGO], frame_dt, j * CHECK_DT)
            hits = [_contact(ego, _interp_state(a_frame[v], b_frame[v], frame_dt, j * CHECK_DT)) for v in others]
            hits += [_contact(ego, (ox, oy, 0.0, 0.0, oh), length, width) for ox, oy, oh, length, width in obstacles]
            hits = [h for h in hits if h is not None]
            if hits:
                t = tau + min(hits) * CHECK_DT
                return t if t <= horizon + 1e-9 else None
    return None


def _speed(state):
    """Signed speed as in highway-env (velocity = speed * [cos h, sin h]); IDM cars stopped behind an obstacle can
    roll backwards, and the simulator's TTC uses the signed value."""
    return state[2] * math.cos(state[4]) + state[3] * math.sin(state[4])


def gap_and_ttc(network, frame, obstacles):
    """Same rule as JevAD.preview.gap_and_ttc / Road.neighbour_vehicles, from states and the map."""
    ex, ey, _, _, eh = frame[EGO]
    lane_index = network.get_closest_lane_index(np.array([ex, ey]), eh)
    lane = network.get_lane(lane_index)
    s_ego = lane.local_coordinates(np.array([ex, ey]))[0]
    front = rear = None
    candidates = [(v, s[:2], _speed(s), CAR_LENGTH) for v, s in frame.items() if v != EGO]
    candidates += [(f"obstacle{i}", o[:2], 0.0, o[3]) for i, o in enumerate(obstacles)]
    for vid, pos, speed, length in candidates:
        pos = np.array(pos)
        s_v, lat_v = lane.local_coordinates(pos)
        if not lane.on_lane(pos, s_v, lat_v, margin=1):
            continue
        if s_ego <= s_v and (front is None or s_v <= front[0]):
            front = (s_v, speed, length)
        if s_v < s_ego and (rear is None or s_v > rear[0]):
            rear = (s_v, speed, length)
    out, ego_speed = {}, _speed(frame[EGO])
    for key, other in (("front", front), ("rear", rear)):
        if other is None:
            continue
        gap = abs(other[0] - s_ego) - (other[2] + CAR_LENGTH) / 2
        closing = (ego_speed - other[1]) if key == "front" else (other[1] - ego_speed)
        out[key] = (gap, gap / closing if closing > 0.1 else None)
    return out


def consequences(network, frames, frame_dt, obstacles, start_lane, start_on_ramp, traffic_speed, vehicles=None):
    """
    frames[k] for k = 0 .. H * (DECISION_DT / frame_dt); returns the preview outcome dict.
    `vehicles` optionally restricts the collision check and TTC to a subset of ids (the tracked set).
    """
    if vehicles is not None:
        frames = [{v: s for v, s in f.items() if v == EGO or v in vehicles} for f in frames]
    per_step = int(round(DECISION_DT / frame_dt))
    steps = (len(frames) - 1) // per_step
    t_coll = first_collision(frames, frame_dt, obstacles)
    crash_after = None if t_coll is None else math.ceil(t_coll / DECISION_DT - 1e-9) * DECISION_DT
    min_ttc = ttc_side = min_front = min_rear = None
    last = steps
    for k in range(1, steps + 1):
        if crash_after is not None and k * DECISION_DT >= crash_after:
            last = k
            break
        for key, (gap, ttc) in gap_and_ttc(network, frames[k * per_step], obstacles).items():
            if key == "front":
                min_front = gap if min_front is None else min(min_front, gap)
            else:
                min_rear = gap if min_rear is None else min(min_rear, gap)
            if ttc is not None and (min_ttc is None or ttc < min_ttc):
                min_ttc, ttc_side = ttc, key
    end = frames[last * per_step][EGO]
    end_lane = network.get_closest_lane_index(np.array(end[:2]), end[4])
    end_on_ramp = bool(network.get_lane(end_lane).forbidden)
    if end_lane[2] < start_lane[2] or (start_on_ramp and not end_on_ramp):
        lane_rel = "left"
    elif end_lane[2] > start_lane[2]:
        lane_rel = "right"
    else:
        lane_rel = "same"
    start_speed = _speed(frames[0][EGO])
    return {
        "collision": crash_after is not None,
        "collision_after_s": crash_after,
        "min_ttc_s": None if min_ttc is None else round(float(min_ttc), 2),
        "ttc_side": ttc_side,
        "min_front_gap_m": None if min_front is None else round(float(min_front), 1),
        "min_rear_gap_m": None if min_rear is None else round(float(min_rear), 1),
        "end_speed": round(_speed(end), 1),
        "speed_change": round(_speed(end) - start_speed, 1),
        "traffic_speed": round(traffic_speed, 1),
        "end_lane": lane_rel,
        "merged": bool(start_on_ramp and not end_on_ramp and crash_after is None),
        "still_on_ramp": end_on_ramp,
    }

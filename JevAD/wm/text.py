"""
World-model input text and ego-frame transforms, shared by training-sample construction and runtime rollouts.

Ego frame at decision time t: origin at the ego position at t, x forward along the ego heading, y to the left.
(highway-env world frame: x right, y down, heading measured towards +y, so "left" is -y in world coordinates.)
A vehicle state row is (x, y, vx, vy, heading) in the world frame.
"""
import ast
import math

import numpy as np

from JevAD.preview import ACTION_NAMES
from JevAD.scenes import RING_NODES

HIST = 4               # history frames, 0.5 s apart; the last one is time t
TRACK_RADIUS = 100.0   # m
TRACK_MAX = 8          # tracked vehicles besides the ego
SLOTS = TRACK_MAX + 1  # ego + tracked
SCENE_TEXT = {
    "KoMA-merge-generalization": "highway merge, 2 main lanes + on-ramp",
    "KoMA-merge-threelane": "highway merge, 3 main lanes + on-ramp",
    "KoMA-merge-onelane": "highway merge, 1 main lane + on-ramp",
    "KoMA-merge-roundabout": "roundabout, 2 ring lanes; ego enters from the south and takes the east exit",
}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def to_ego(rows, origin, theta):
    """World rows [N, 5] -> ego-frame rows [N, 5]: x fwd, y left, vx fwd, vy left, heading left (rad)."""
    rows = np.asarray(rows, dtype=np.float64)
    c, s = math.cos(theta), math.sin(theta)
    d = rows[:, :2] - np.asarray(origin, dtype=np.float64)
    out = np.empty_like(rows)
    out[:, 0] = d[:, 0] * c + d[:, 1] * s
    out[:, 1] = -(-d[:, 0] * s + d[:, 1] * c)
    out[:, 2] = rows[:, 2] * c + rows[:, 3] * s
    out[:, 3] = -(-rows[:, 2] * s + rows[:, 3] * c)
    out[:, 4] = -np.vectorize(wrap)(rows[:, 4] - theta)
    return out


def from_ego(rows, origin, theta):
    """Inverse of to_ego."""
    rows = np.asarray(rows, dtype=np.float64)
    c, s = math.cos(theta), math.sin(theta)
    xf, yr = rows[:, 0], -rows[:, 1]
    vf, vr = rows[:, 2], -rows[:, 3]
    out = np.empty_like(rows)
    out[:, 0] = origin[0] + xf * c - yr * s
    out[:, 1] = origin[1] + xf * s + yr * c
    out[:, 2] = vf * c - vr * s
    out[:, 3] = vf * s + vr * c
    out[:, 4] = np.vectorize(wrap)(theta - rows[:, 4])
    return out


def lane_label(network, lane_index):
    if isinstance(lane_index, str):
        lane_index = ast.literal_eval(lane_index)
    a, b, i = lane_index
    lanes = network.graph[a][b]
    if lanes[i].forbidden:
        return "ramp"
    if a in RING_NODES and b in RING_NODES:
        return "ring-in" if i == 0 else "ring-out"
    if b in RING_NODES:
        return "entry"
    if a in RING_NODES or a.endswith("xs"):
        return "exit"
    if a.endswith("er") or a.endswith("es"):
        return "approach"
    drivable = [k for k, lane in enumerate(lanes) if not lane.forbidden]
    names = {1: ["main"], 2: ["main-L", "main-R"], 3: ["main-L", "main-C", "main-R"]}.get(len(drivable))
    return names[drivable.index(i)] if names else f"main-{drivable.index(i) + 1}"


def lane_of(network, row):
    return network.get_closest_lane_index(np.array(row[:2], dtype=np.float64), float(row[4]))


def tracked_slots(state_t, ego_index, force=None):
    """Indices (into the vehicle list) of the ego and up to TRACK_MAX nearest vehicles within TRACK_RADIUS at t,
    ordered by distance. `force` (the other autonomous car) is always kept when it is within TRACK_RADIUS."""
    d = np.hypot(state_t[:, 0] - state_t[ego_index, 0], state_t[:, 1] - state_t[ego_index, 1])
    near = [int(k) for k in np.argsort(d, kind="stable") if k != ego_index and d[k] <= TRACK_RADIUS]
    others = near[:TRACK_MAX]
    if force is not None and force in near and force not in others:
        others = sorted(others[:-1] + [force], key=lambda k: d[k])
    return [ego_index] + others


LANE_CODES = {"ramp": "rp", "main": "m", "main-L": "mL", "main-C": "mC", "main-R": "mR", "ring-in": "ri",
              "ring-out": "ro", "entry": "en", "exit": "ex", "approach": "ap"}


def set_lane_code(current_lane, target_lane):
    """Target lane of the ego controller relative to its current lane: K (keep), L1 (one left), R1 (one right)."""
    if isinstance(target_lane, str):
        target_lane = ast.literal_eval(target_lane)
    d = int(current_lane[2]) - int(target_lane[2])
    return "K" if d == 0 else f"L{d}" if d > 0 else f"R{-d}"


def _num(v, digits=1):
    r = round(float(v), digits) + 0.0  # avoid "-0.0"
    return f"{r:.{digits}f}" if digits else f"{int(r)}"


def ego_frame(network, ego_row):
    """Origin at the ego position; x along the direction of the ego's lane at that point (not the car's heading)."""
    pos = np.array(ego_row[:2], dtype=np.float64)
    lane = network.get_lane(lane_of(network, ego_row))
    return pos, float(lane.heading_at(lane.local_coordinates(pos)[0]))


def render(env_type, network, frames, slots, setpoints, actions, obstacles):
    """
    frames    : HIST world-frame state arrays [V, >=5] (oldest first; None = before the episode started)
    slots     : vehicle indices [ego, V1, ..., Vk] defined at t (the last frame)
    setpoints : per frame (target_speed, target_lane_index) of the ego; only the last one (time t) is written
    actions   : HIST-1 ego actions taken between the frames (None where unknown)
    obstacles : static obstacles (x, y, heading, length, width) in the world frame
    Returns the text and (origin, theta) of the ego frame.

    Older frames list x, y, lane; the frame at t lists x, y, vx, vy, heading (deg), lane.
    """
    now = frames[-1]
    origin, theta = ego_frame(network, now[slots[0]])
    head = f"scene: {SCENE_TEXT[env_type]}"
    for ox, oy, _, _, _ in obstacles:
        e = to_ego([[ox, oy, 0, 0, theta]], origin, theta)[0]
        head += f" | ramp end x={_num(e[0])} y={_num(e[1])}"
    lines = [head, "ego frame at t: x forward along the lane, y left (m, m/s, deg); older frames: x y lane; "
                   "frame t: x y vx vy heading lane"]
    for k, frame in enumerate(frames):
        last = k == HIST - 1
        t_label = "t" if last else f"t-{0.5 * (HIST - 1 - k):.1f}"
        if frame is None:
            lines.append(f"{t_label} | no data")
        else:
            rows = to_ego(frame[slots, :5], origin, theta)
            parts = []
            for n, (idx, r) in enumerate(zip(slots, rows)):
                lane = LANE_CODES[lane_label(network, lane_of(network, frame[idx]))]
                tag = "ego" if n == 0 else f"V{n}"
                if last:
                    s = f"{tag} {_num(r[0])} {_num(r[1])} {_num(r[2])} {_num(r[3])} {_num(math.degrees(r[4]), 0)} {lane}"
                    if n == 0 and setpoints[k] is not None:
                        s += f" set {_num(setpoints[k][0], 0)} {set_lane_code(lane_of(network, frame[idx]), setpoints[k][1])}"
                else:
                    s = f"{tag} {_num(r[0])} {_num(r[1])} {lane}"
                parts.append(s)
            lines.append(f"{t_label} | " + " | ".join(parts))
        if not last:
            a = actions[k]
            lines.append(f"act {ACTION_NAMES[a] if a is not None else 'unknown'}")
    return "\n".join(lines), (origin, theta)


def targets(label_frames, slots, state_t, origin, theta):
    """Label frames [10, V, 5] -> [10, SLOTS, 5] ego-frame (dx, dy, vx, vy, dheading) and a slot mask."""
    out = np.zeros((label_frames.shape[0], SLOTS, 5), dtype=np.float32)
    mask = np.zeros(SLOTS, dtype=bool)
    now = to_ego(state_t[slots, :5], origin, theta)
    for f in range(label_frames.shape[0]):
        rows = to_ego(label_frames[f][slots, :5], origin, theta)
        out[f, :len(slots), 0:2] = rows[:, 0:2] - now[:, 0:2]
        out[f, :len(slots), 2:4] = rows[:, 2:4]
        out[f, :len(slots), 4] = np.vectorize(wrap)(rows[:, 4] - now[:, 4])
    mask[:len(slots)] = True
    return out, mask


# ----- language world model: kinematic states, controls and the input text ------------------------------------------

def ego_kinematics(rows, origin, theta):
    """World rows [N, >=6] (x, y, vx, vy, heading, speed, ...) -> ego-frame kinematic state [N, 4]: x, y, heading, speed.
    The ego frame is mirrored (y to the left), so headings change sign (to_ego)."""
    e = to_ego(np.asarray(rows)[:, :5], origin, theta)
    return np.stack([e[:, 0], e[:, 1], e[:, 4], np.asarray(rows, dtype=np.float64)[:, 5]], 1)


def ego_controls(controls):
    """World-frame controls [..., 2] (acceleration, steering) -> ego frame. In the mirrored frame the bicycle model
    keeps its form with the steering angle negated, so JevAD.wm.kinematics.integrate applies unchanged."""
    out = np.array(controls, dtype=np.float32)
    out[..., 1] *= -1.0
    return out


def render_state(env_type, network, frames, other_slot, ego_set, ego_actions, other, obstacles):
    """
    Input text of the chunk world model.

    frames      : HIST arrays aligned to the tracked slots [S, >=7] (world x, y, vx, vy, heading, speed,
                  acceleration, ...; NaN rows = vehicle not present), oldest first; None = before the episode started
    other_slot  : slot index of the other autonomous (controlled) car, or None
    ego_set     : (target_speed, target_lane_index) of the ego controller at t
    ego_actions : HIST-1 ego actions between the frames (None where unknown)
    other       : None or {"set": (target_speed, target_lane_index) at t, "actions": HIST-1 past actions}
                  of the other autonomous car (shared); its action at t is not known
    obstacles   : static obstacles (x, y, heading, length, width), world frame
    Returns the text and (origin, theta) of the ego frame.
    """
    now = frames[-1]
    origin, theta = ego_frame(network, now[0])
    head = f"scene: {SCENE_TEXT[env_type]}"
    for ox, oy, _, _, _ in obstacles:
        e = to_ego([[ox, oy, 0, 0, theta]], origin, theta)[0]
        head += f" | ramp end x={_num(e[0])} y={_num(e[1])}"
    # the world model of the paper was trained on exactly this text: changing it changes the model's input
    lines = [head, "ego frame at t: x forward along the lane, y left (m, m/s, deg, m/s2); older frames: x y lane; "
                   "frame t: x y vx vy heading acc lane; C: the other automated car"]
    tags, n = [], 0
    for s in range(now.shape[0]):
        if s == 0:
            tags.append("ego")
        elif s == other_slot:
            tags.append("C")
        else:
            n += 1
            tags.append(f"V{n}")
    for k, frame in enumerate(frames):
        last = k == HIST - 1
        t_label = "t" if last else f"t-{0.5 * (HIST - 1 - k):.1f}"
        if frame is None:
            lines.append(f"{t_label} | no data")
        else:
            parts = []
            for s, tag in enumerate(tags):
                row = frame[s]
                if np.isnan(row[0]):
                    parts.append(f"{tag} -")
                    continue
                r = to_ego(row[None, :5], origin, theta)[0]
                lane_index = lane_of(network, row)
                lane = LANE_CODES[lane_label(network, lane_index)]
                if last:
                    p = (f"{tag} {_num(r[0])} {_num(r[1])} {_num(r[2])} {_num(r[3])} {_num(math.degrees(r[4]), 0)} "
                         f"{_num(row[6])} {lane}")
                    sp = ego_set if s == 0 else other["set"] if s == other_slot else None
                    if sp is not None:
                        p += f" set {_num(sp[0], 0)} {set_lane_code(lane_index, sp[1])}"
                else:
                    p = f"{tag} {_num(r[0])} {_num(r[1])} {lane}"
                parts.append(p)
            lines.append(f"{t_label} | " + " | ".join(parts))
        if not last:
            a = ego_actions[k]
            act = f"act ego {ACTION_NAMES[a] if a is not None else 'unknown'}"
            if other_slot is not None:
                b = other["actions"][k]
                act += f", C {ACTION_NAMES[b] if b is not None else 'unknown'}"
            lines.append(act)
    return "\n".join(lines), (origin, theta)

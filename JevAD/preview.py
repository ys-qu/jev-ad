"""
Consequence previews (the "foresight" of the paper): roll each candidate meta-action forward on a copy of the
environment and summarise what happens to the ego vehicle.

Predictors for the surrounding traffic:
  idm - other vehicles keep their IDM/MOBIL behaviour (the simulator's own traffic model; the paper's oracle)
  cv  - other vehicles keep constant speed and heading (the paper's constant-velocity baseline)
Other Jev-controlled vehicles apply the action given in `planned` for this step (none under simultaneous decisions:
they are then assumed to keep IDLE).
The world model's foresight is in JevAD/wm/rollout.py and returns the same outcome dict.
"""
import copy
from typing import Dict, List, Optional

import numpy as np

from JevAD.scenes import on_ramp, traffic_speed

ACTION_NAMES = {0: "Turn-left", 1: "IDLE", 2: "Turn-right", 3: "Acceleration", 4: "Deceleration"}
ACTION_MEANINGS = {
    0: "change lane to the left of the current lane",
    1: "remain in the current lane with current speed",
    2: "change lane to the right of the current lane",
    3: "accelerate the vehicle and increase the speed by 5m/s",
    4: "decelerate the vehicle and reduce the speed by 5m/s",
}
NAME_TO_ACTION = {v: k for k, v in ACTION_NAMES.items()}


def _hold(action=None):
    return None


def _constant_velocity(sim) -> None:
    controlled = {id(v) for v in sim.controlled_vehicles}
    for v in sim.road.vehicles:
        if id(v) not in controlled:
            v.act = _hold
            v.action = {"steering": 0.0, "acceleration": 0.0}


def gap_and_ttc(road, ego):
    """Bumper gap and time-to-collision to the leader and follower in the ego's lane."""
    lane = road.network.get_lane(ego.lane_index)
    s_ego = lane.local_coordinates(ego.position)[0]
    front, rear = road.neighbour_vehicles(ego, ego.lane_index)
    out = {}
    for key, other in (("front", front), ("rear", rear)):
        if other is None:
            continue
        s = lane.local_coordinates(other.position)[0]
        gap = abs(s - s_ego) - (getattr(other, "LENGTH", 5.0) + ego.LENGTH) / 2
        closing = (ego.speed - other.speed) if key == "front" else (other.speed - ego.speed)
        out[key] = (gap, gap / closing if closing > 0.1 else None)
    return out


def vehicle_rows(vehicles) -> np.ndarray:
    """x, y, vx, vy, heading, speed, acceleration, steering (controls applied in the last integration step), crashed."""
    return np.array([[v.position[0], v.position[1], v.velocity[0], v.velocity[1], v.heading, v.speed,
                      v.action["acceleration"], v.action["steering"], float(v.crashed)] for v in vehicles],
                    dtype=np.float32)


def preview_actions(env, ego_idx: int, actions: List[int], planned: Dict[int, int],
                    horizon_steps: int = 3, sim_hz: int = 20, predictor: str = "idm",
                    record: Optional[dict] = None) -> Dict[int, dict]:
    """`record` (optional dict) receives, per action, every substep's vehicle_rows of all vehicles
    ({"traj": float32 [substeps, V, 9], "crash_step": first substep with the ego crashed or -1})."""
    n = len(env.controlled_vehicles)
    dt = 1 / env.config["policy_frequency"]
    start = env.controlled_vehicles[ego_idx]
    start_lane, start_speed, start_on_ramp = start.lane_index, start.speed, on_ramp(env, start)
    flow = traffic_speed(env, start)
    outcomes = {}
    for a in actions:
        sim = copy.deepcopy(env)
        sim.config["simulation_frequency"] = sim_hz  # coarser preview; collision checks are swept
        if predictor == "cv":
            _constant_velocity(sim)
        ego = sim.controlled_vehicles[ego_idx]
        if record is not None:
            rows, crashed = [], []
            road_step = sim.road.step

            def step_and_record(dt_sub, road_step=road_step, rows=rows, crashed=crashed, sim=sim, ego=ego):
                road_step(dt_sub)
                rows.append(vehicle_rows(sim.road.vehicles))
                crashed.append(bool(ego.crashed))

            sim.road.step = step_and_record
        crash_after, min_ttc, ttc_side, min_front, min_rear = None, None, None, None, None
        for k in range(horizon_steps):
            joint = tuple(
                (a if k == 0 else 1) if j == ego_idx else (planned.get(j, 1) if k == 0 else 1)
                for j in range(n)
            )
            sim._simulate(joint)
            if ego.crashed:
                crash_after = (k + 1) * dt
                break
            for key, (gap, ttc) in gap_and_ttc(sim.road, ego).items():
                if key == "front":
                    min_front = gap if min_front is None else min(min_front, gap)
                else:
                    min_rear = gap if min_rear is None else min(min_rear, gap)
                if ttc is not None and (min_ttc is None or ttc < min_ttc):
                    min_ttc, ttc_side = ttc, key
        end_lane = ego.lane_index
        if end_lane[2] < start_lane[2] or (start_on_ramp and not on_ramp(sim, ego)):
            lane_rel = "left"
        elif end_lane[2] > start_lane[2]:
            lane_rel = "right"
        else:
            lane_rel = "same"
        outcomes[a] = {
            "collision": crash_after is not None,
            "collision_after_s": crash_after,
            "min_ttc_s": None if min_ttc is None else round(float(min_ttc), 2),
            "ttc_side": ttc_side,
            "min_front_gap_m": None if min_front is None else round(float(min_front), 1),
            "min_rear_gap_m": None if min_rear is None else round(float(min_rear), 1),
            "end_speed": round(float(ego.speed), 1),
            "speed_change": round(float(ego.speed - start_speed), 1),
            "traffic_speed": round(flow, 1),
            "end_lane": lane_rel,
            "merged": bool(start_on_ramp and not on_ramp(sim, ego) and crash_after is None),
            "still_on_ramp": bool(on_ramp(sim, ego)),
        }
        if record is not None:
            record[a] = {"traj": np.stack(rows), "crash_step": crashed.index(True) if True in crashed else -1,
                         "set_after": (float(ego.target_speed), str(ego.target_lane_index))}
    return outcomes


DANGER_TTC_S = 1.5


def is_danger(o: dict) -> bool:
    return o["collision"] or (o["min_ttc_s"] is not None and o["min_ttc_s"] < DANGER_TTC_S)


def ttc_words(ttc, side) -> str:
    other = "the vehicle ahead" if side == "front" else "the vehicle behind"
    if ttc is None:
        return "no vehicle closing in on you"
    if ttc < DANGER_TTC_S:
        return f"DANGER: only {ttc:.1f} s to a collision with {other}"
    if ttc < 3:
        return f"tight: {ttc:.1f} s to a collision with {other}"
    if ttc < 6:
        return f"moderate spacing ({ttc:.1f} s to {other})"
    return "comfortable spacing"


def outcome_text(o: dict, horizon_s: float = 1.5) -> str:
    if o["collision"]:
        return f"COLLISION within {o['collision_after_s']:.1f} s"
    parts = [f"no collision in the next {horizon_s:.1f} s", ttc_words(o["min_ttc_s"], o["ttc_side"])]
    if o["merged"]:
        parts.append("you merge onto the main road")
    elif o["end_lane"] != "same":
        parts.append(f"you end up one lane to the {o['end_lane']}")
    elif o["still_on_ramp"]:
        parts.append("you are still on the ramp")
    dv = o["speed_change"]
    trend = "faster than now" if dv > 1 else "slower than now" if dv < -1 else "about the same as now"
    rel = o["end_speed"] - o["traffic_speed"]
    flow = ("well below" if rel < -6 else "a little below" if rel < -2 else "about the same as" if rel <= 2
            else "a little above" if rel <= 6 else "well above")
    parts.append(f"speed after {horizon_s:.1f} s: {o['end_speed']:.0f} m/s ({trend}; {flow} the traffic speed)")
    return "; ".join(parts)

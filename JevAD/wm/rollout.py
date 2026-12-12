"""
Consequence previews (foresight) from the language world model instead of the simulator.

For controlled car i at decision time t, the input text (JevAD.wm.text.render_state) is built from the observed
history. One request returns, for every candidate action a of car i and every available action c of the other
autonomous car C, keyframe controls of the 9 tracked slots over the 2 s preview, and the distribution of C's action.
The controls are interpolated to 20 Hz and integrated with the kinematic bicycle model from the observed state at t
(JevAD.wm.kinematics); the 41 frames go through JevAD.wm.consequences, which returns the same outcome dict as the
simulator preview. Every C action with probability >= INTENT_P is previewed and the most severe outcome is kept.
Only the map and the observed vehicle states are used; no simulator.

Backends
  HttpWM    the trained model served by JevAD/wm/server.py
  OracleWM  the simulator's own 20 Hz controls for the same request, with C assumed IDLE as in the simulator preview;
            it must reproduce preview_actions(env, i, actions, {}) and tests this module end to end
"""
import json
import time
import urllib.error
import urllib.request

import numpy as np

from highway_env.vehicle.objects import Obstacle
from JevAD.preview import is_danger, preview_actions, vehicle_rows
from JevAD.scenes import on_ramp, traffic_speed
from JevAD.wm.consequences import EGO, consequences
from JevAD.wm.kinematics import hat_basis, integrate
from JevAD.wm.text import HIST, ego_controls, ego_kinematics, from_ego, render_state, tracked_slots

IDLE = 1
NO_ACTION = 5          # C action id when no other autonomous car is tracked
RECORDER = None        # list set by run_eval --record-realized: every world-model query with its inputs and answer
INTENT_P = 0.2         # C actions at least this likely are previewed
STEPS = 40             # 2 s at 20 Hz


class EpisodeHistory:
    """Observed vehicle states (by vehicle identity), set points and executed actions of the controlled cars."""

    def __init__(self):
        self.steps = []

    def observe(self, u):
        """Call once per decision step, before the decisions."""
        self.steps.append({"ids": [id(v) for v in u.road.vehicles], "rows": vehicle_rows(u.road.vehicles),
                           "set": {i: (float(v.target_speed), str(v.target_lane_index))
                                   for i, v in enumerate(u.controlled_vehicles) if not v.crashed},
                           "actions": {}})

    def act(self, actions):
        """Call once per decision step, after the decisions: {car index: action}."""
        self.steps[-1]["actions"] = dict(actions)

    def _aligned(self, k, ids):
        pos = {v: n for n, v in enumerate(self.steps[k]["ids"])}
        rows = self.steps[k]["rows"]
        out = np.full((len(ids), rows.shape[1]), np.nan, dtype=np.float32)
        for n, v in enumerate(ids):
            if v in pos:
                out[n] = rows[pos[v]]
        return out

    def _past_actions(self, car):
        t = len(self.steps) - 1
        return [self.steps[k]["actions"].get(car) if k >= 0 and car in self.steps[k]["set"] else None
                for k in range(t - HIST + 1, t)]

    def inputs(self, u, ego_idx):
        """Inputs of render_state for controlled car ego_idx at the last observed step (as JevAD.wm.build_samples)."""
        st, t = self.steps[-1], len(self.steps) - 1
        vehicles = list(u.road.vehicles)
        ego_index = vehicles.index(u.controlled_vehicles[ego_idx])
        others = [j for j in st["set"] if j != ego_idx]
        j = others[0] if others else None
        c_index = vehicles.index(u.controlled_vehicles[j]) if j is not None else None
        slots = tracked_slots(st["rows"], ego_index, force=c_index)
        ids = [st["ids"][k] for k in slots]
        frames = [self._aligned(k, ids) if k >= 0 else None for k in range(t - HIST + 1, t + 1)]
        c_slot = other = None
        if c_index is not None and c_index in slots:
            c_slot = slots.index(c_index)
            other = {"set": st["set"][j], "actions": self._past_actions(j)}
        return {"frames": frames, "slots": slots, "c_slot": c_slot, "c_car": j if c_slot is not None else None,
                "ego_set": st["set"][ego_idx], "ego_actions": self._past_actions(ego_idx), "other": other,
                "rows_t": st["rows"]}


class HttpWM:
    def __init__(self, url="http://127.0.0.1:8765/predict", timeout=60):
        self.url, self.timeout = url, timeout
        self.last_ms = None

    def predict(self, request, handle=None):
        """request: {text, actions, c_actions, c_avail} -> {K, intent (5 probs or None), controls {(a, c): [K, 9, 2]}}.
        The server handles one request at a time; under load, connections time out or are refused, so retry."""
        body = json.dumps(request).encode()
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    res = json.loads(r.read())
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                if attempt == 7:
                    raise
                time.sleep(min(30, 2 + 4 * attempt))
        self.last_ms = res["ms"]
        return {"K": res["K"], "intent": res["intent"],
                "controls": {(c["a"], c["c"]): np.asarray(c["knots"], dtype=np.float64) for c in res["controls"]}}


class OracleWM:
    """The simulator's controls for the same request (20 Hz, i.e. K = 40); C's action is known to be IDLE."""
    needs_sim = True

    def predict(self, request, handle):
        env, i, slots, j = handle["env"], handle["ego_idx"], handle["slots"], handle["c_car"]
        controls = {}
        for c in request["c_actions"]:
            rec = {}
            preview_actions(env, i, request["actions"], {} if c == NO_ACTION else {j: c}, 4, record=rec)
            for a in request["actions"]:
                cc = np.zeros((STEPS, 9, 2))
                traj = ego_controls(rec[a]["traj"][:, slots, 6:8])
                if traj.shape[0] < STEPS:
                    traj = np.concatenate([traj, np.repeat(traj[-1:], STEPS - traj.shape[0], 0)])
                cc[:, :len(slots)] = traj
                controls[(a, c)] = cc
        intent = None
        if request["c_avail"]:
            intent = [float(k == IDLE) for k in range(5)]
        return {"K": STEPS, "intent": intent, "controls": controls}


def severity(o):
    """Larger is worse: collision (earlier is worse), then DANGER, then a shorter time to collision."""
    return (o["collision"], -(o["collision_after_s"] or 99.0), is_danger(o),
            -(o["min_ttc_s"] if o["min_ttc_s"] is not None else 99.0))


def get_outcomes(env, env_type, ego_idx, actions, planned, horizon_steps, predictor, history=None, backend=None,
                 intent="worst"):
    """Consequence previews from the chosen predictor: idm / cv (simulator copies) or wm / wm_oracle (world model).
    intent (world model only): how C's unknown action is handled - "worst" (every action with p >= INTENT_P, most
    severe outcome; default), "top1" (most likely action only) or "idle" (assume C keeps IDLE, as the simulator
    preview does; ablation)."""
    if predictor in ("wm", "wm_oracle"):
        return wm_preview(env, env_type, ego_idx, actions, history, backend, horizon_steps, intent=intent)
    return preview_actions(env, ego_idx, actions, planned, horizon_steps, predictor=predictor)


def wm_preview(env, env_type, ego_idx, actions, history, backend, horizon=4, return_info=False, intent="worst"):
    """Same output as JevAD.preview.preview_actions(env, ego_idx, actions, {}, horizon), from the world model."""
    assert horizon == 4, "the world model predicts a 2 s preview"
    net = env.road.network
    x = history.inputs(env, ego_idx)
    obstacles = [(float(o.position[0]), float(o.position[1]), float(o.heading), float(o.LENGTH), float(o.WIDTH))
                 for o in env.road.objects if isinstance(o, Obstacle)]
    text, (origin, theta) = render_state(env_type, net, x["frames"], x["c_slot"], x["ego_set"], x["ego_actions"],
                                         x["other"], obstacles)
    slots = x["slots"]
    n = len(slots)
    init = ego_kinematics(x["rows_t"][slots], origin, theta)
    c_avail = [] if x["c_car"] is None else sorted(set(a[x["c_car"]] for a in env.get_available_actions()))
    request = {"text": text, "actions": [int(a) for a in actions], "c_actions": c_avail or [NO_ACTION],
               "c_avail": c_avail}
    handle = {"env": env, "ego_idx": ego_idx, "slots": slots, "c_car": x["c_car"]} \
        if getattr(backend, "needs_sim", False) else None
    res = backend.predict(request, handle)
    if RECORDER is not None:
        st = history.steps[-1]
        RECORDER.append({"t": len(history.steps) - 1, "car": ego_idx, "text": text, "vids": [st["ids"][k] for k in slots],
                         "origin": [float(origin[0]), float(origin[1])], "theta": float(theta), "init": init,
                         "c_slot": -1 if x["c_slot"] is None else x["c_slot"], "c_car": x["c_car"], "c_avail": c_avail,
                         "actions": [int(a) for a in actions], "K": res["K"], "intent": res["intent"],
                         "controls": {f"{a},{c}": v for (a, c), v in res["controls"].items()}})
    if not c_avail:
        hyps = [NO_ACTION]
    elif intent == "idle":
        hyps = [IDLE]
    else:
        probs = np.asarray(res["intent"], dtype=np.float64)
        top = max(c_avail, key=lambda c: probs[c])
        hyps = [top] if intent == "top1" else [c for c in c_avail if probs[c] >= INTENT_P] or [top]
    B = hat_basis(STEPS, res["K"])
    ego = env.controlled_vehicles[ego_idx]
    start_lane, start_on_ramp, flow = ego.lane_index, on_ramp(env, ego), traffic_speed(env, ego)
    ids = [EGO] + [f"v{k}" for k in range(1, n)]
    first = {ids[k]: tuple(float(v) for v in x["rows_t"][s, :5]) for k, s in enumerate(slots)}
    out = {}
    for a in actions:
        cands = []
        for c in hyps:
            ctrl = np.einsum("tk,ksc->tsc", B, res["controls"][(int(a), int(c))])[:, :n]
            traj = integrate(init[:, 0], init[:, 1], init[:, 2], init[:, 3], ctrl)          # ego frame [40, n, 6]
            frames = [first]
            for f in range(STEPS):
                w = from_ego(traj[f, :, :5], origin, theta)
                frames.append({ids[k]: tuple(w[k]) for k in range(n)})
            cands.append(consequences(net, frames, 0.05, obstacles, start_lane, start_on_ramp, flow))
        out[a] = max(cands, key=severity)
    if return_info:
        return out, {"text": text, "intent": res["intent"], "hyps": hyps}
    return out

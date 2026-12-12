"""
Collected episodes -> training shards of the language world model. Run in the simulator environment (it needs
the road network); training reads the shards only.

One sample per (decision step, controlled car):
  text      input text (JevAD.wm.text.render_state): 4 history frames of the ego and up to 8 tracked vehicles
  avail     candidate ego actions
  init      float32 [SLOTS, 4] ego-frame kinematic state at t (x, y, heading, speed); zeros for empty slots
  slot_mask bool [SLOTS]
  ctrl      float32 [n_a, 40, SLOTS, 2] ego-frame controls (acceleration, steering) of every tracked vehicle in the 2 s
            preview of each candidate (20 Hz); rows after the end of a preview repeat the last row
  valid     bool [n_a, 40, SLOTS] frames that count in the position loss: slot occupied, vehicle not crashed at t,
            before its first crashed frame (which carries the simulator's impact jump), within the preview
  c_slot    slot of the other autonomous car (-1 if none is tracked); c_action its actual action at t; c_avail
  meta      env, seed, t, car, driver, source, perturbed, executed action, origin, theta, slot vehicle ids,
            simulator preview outcome per candidate

    python -m JevAD.wm.build_samples --episodes data/wm/train --out data/wm/samples/train --workers 30
"""
import argparse
import glob
import gzip
import os
import pickle
from multiprocessing import Pool

import numpy as np

from JevAD.scenes import make_env
from JevAD.wm.text import HIST, SLOTS, ego_controls, ego_kinematics, render_state, tracked_slots

STEPS = 40          # 2 s preview at 20 Hz
_NETWORKS = {}


def network(env_type):
    """The road network does not depend on the seed."""
    if env_type not in _NETWORKS:
        env, u, _ = make_env(env_type, 0)
        _NETWORKS[env_type] = u.road.network
        env.close()
    return _NETWORKS[env_type]


def aligned(step, vids):
    """Rows of `step` for the given vehicle ids (NaN where the vehicle is absent)."""
    pos = {v: n for n, v in enumerate(step["vid"])}
    rows = np.full((len(vids), step["state"].shape[1]), np.nan, dtype=np.float32)
    for n, v in enumerate(vids):
        if v in pos:
            rows[n] = step["state"][pos[v]]
    return rows


def episode_samples(ep):
    meta, steps = ep["meta"], ep["steps"]
    net = network(meta["env_type"])
    out = []
    for t, st in enumerate(steps):
        for i, c in st["ctrl"].items():
            ego = c["index"]
            others = [j for j in st["ctrl"] if j != i]
            j = others[0] if others else None
            c_idx = st["ctrl"][j]["index"] if j is not None else None
            slots = tracked_slots(st["state"], ego, force=c_idx)
            vids = [st["vid"][k] for k in slots]
            ks = range(t - HIST + 1, t + 1)
            frames = [aligned(steps[k], vids) if k >= 0 else None for k in ks]
            ego_actions = [steps[k]["ctrl"][i]["action"] if k >= 0 and i in steps[k]["ctrl"] else None
                           for k in range(t - HIST + 1, t)]
            c_slot, other = None, None
            if c_idx is not None and c_idx in slots:
                c_slot = slots.index(c_idx)
                other = {"set": (st["ctrl"][j]["target_speed"], st["ctrl"][j]["target_lane"]),
                         "actions": [steps[k]["ctrl"][j]["action"] if k >= 0 and j in steps[k]["ctrl"] else None
                                     for k in range(t - HIST + 1, t)]}
            text, (origin, theta) = render_state(meta["env_type"], net, frames, c_slot,
                                                 (c["target_speed"], c["target_lane"]), ego_actions, other,
                                                 meta["obstacles"])
            n = len(slots)
            init = np.zeros((SLOTS, 4), dtype=np.float32)
            init[:n] = ego_kinematics(st["state"][slots], origin, theta)
            slot_mask = np.zeros(SLOTS, dtype=bool)
            slot_mask[:n] = True
            avail = list(c["avail"])
            ctrl = np.zeros((len(avail), STEPS, SLOTS, 2), dtype=np.float32)
            valid = np.zeros((len(avail), STEPS, SLOTS), dtype=bool)
            for ai, a in enumerate(avail):
                traj = c["labels"][a]["traj"][:, slots]                 # [T, n, 9]
                T = traj.shape[0]
                cc = ego_controls(traj[:, :, 6:8])
                if T < STEPS:
                    cc = np.concatenate([cc, np.repeat(cc[-1:], STEPS - T, 0)])
                ctrl[ai, :, :n] = cc
                for s, k in enumerate(slots):
                    if st["state"][k, 8] > 0:                          # already crashed at t
                        continue
                    hit = np.nonzero(traj[:, s, 8] > 0)[0]
                    valid[ai, :hit[0] if len(hit) else T, s] = True
            out.append({
                "text": text, "avail": avail, "init": init, "slot_mask": slot_mask, "ctrl": ctrl, "valid": valid,
                "c_slot": -1 if c_slot is None else c_slot,
                "c_action": st["ctrl"][j]["action"] if c_slot is not None else -1,
                "c_avail": list(st["ctrl"][j]["avail"]) if c_slot is not None else [],
                "meta": {"env": meta["env_type"], "seed": meta["seed"], "t": t, "car": i, "driver": meta["driver"],
                         "source": c["source"], "perturbed": meta["perturbed"], "action": c["action"],
                         "origin": [float(origin[0]), float(origin[1])], "theta": float(theta), "vids": vids,
                         "outcome": {a: c["labels"][a]["outcome"] for a in avail}},
            })
    return out


def build_shard(job):
    paths, out_path = job
    if os.path.exists(out_path):
        return out_path, None
    samples = []
    for p in paths:
        with gzip.open(p, "rb") as f:
            samples.extend(episode_samples(pickle.load(f)))
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    return out_path, len(samples)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-shard", type=int, default=100, help="episodes per shard")
    p.add_argument("--workers", type=int, default=30)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.episodes, "ep*.pkl.gz")))
    jobs = [(paths[k:k + args.per_shard], os.path.join(args.out, f"shard{k // args.per_shard:04d}.pkl"))
            for k in range(0, len(paths), args.per_shard)]
    total = 0
    with Pool(args.workers) as pool:
        for path, n in pool.imap_unordered(build_shard, jobs):
            total += n or 0
    print(f"{len(jobs)} shards, {total} new samples")


if __name__ == "__main__":
    main()

"""
Data collection for the Jev-AD language world model. Run in the simulator environment from the repository root.

Episodes: a KoMA scene (merge 40%, three-lane 25%, one-lane 15%, roundabout 20%), at most 20 decision steps.
Driver per episode (default 50/50): the randomized rule policy with a command profile per car, or Jev-AD with a
free-form command (commands/pool.json, commands/example.json). Half of the episodes alternate normal driving (3-6
steps) with perturbation segments (2-4 steps) for every controlled car. All controlled cars decide simultaneously from
the same state (nobody sees another car's current action); the joint action is then executed.

Labels: at every decision step, for every controlled car i and every action a available to it, a 2 s simulation at
20 Hz (40 substeps): car i takes a for 0.5 s then IDLE, the other controlled cars take their actual action of this
step then IDLE, other traffic follows IDM/MOBIL (stops early at a crash of car i). Every substep stores all vehicles'
x, y, vx, vy, heading, speed, acceleration, steering (the controls actually applied) and crashed. When all other
controlled cars actually chose IDLE, the simulation the driver used for its decision (others assumed IDLE) is the
label and is reused.

One gzip pickle per episode:
  meta : env_type, seed, driver, perturbed, controlled, roles, obstacles, profiles, switches, end, n_steps, seconds,
         jev {calls, input_tokens, errors}, reuse_check {checked, mismatched}
  steps: [{t, vid, state float32 [V, 9], lane [V],
           ctrl: {i: {index, role, target_speed, target_lane, speed_index, action, source, command, avail,
                      labels: {a: {traj float32 [<=40, V, 9], crash_step, set_after, outcome, reused}}}}}]

    python -m JevAD.wm.collect --episodes 10000 --seed-start 30001 --workers 28 --out data/wm/train
"""
import argparse
import gzip
import json
import os
import pickle
import random
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

from highway_env.vehicle.objects import Obstacle
from JevAD.jev_client import JEV_INPUT_PRICE_PER_MTOK, JevClient, JevError
from JevAD.preview import ACTION_NAMES, preview_actions, vehicle_rows
from JevAD.scenes import is_roundabout, make_env, on_ramp, traffic_speed, vehicle_role

ENV_WEIGHTS = [("KoMA-merge-generalization", 0.40), ("KoMA-merge-threelane", 0.25),
               ("KoMA-merge-onelane", 0.15), ("KoMA-merge-roundabout", 0.20)]
MAX_STEPS = 20
HORIZON = 4
IDLE = 1
KINDS = ["faster", "slower", "left", "right", "hold", "random"]
KIND_ACTION = {"faster": 3, "slower": 4, "left": 0, "right": 2, "hold": 1}
PROFILES = [("none", 0.15), ("hurry", 0.15), ("gentle", 0.15), ("stop", 0.15), ("graded", 0.15),
            ("change_left", 0.08), ("change_right", 0.08), ("let_merge", 0.09)]
NO_COMMAND_P = 0.2
STOP_COMMAND_P = 0.15      # share of Jev commands drawn from the stop commands (low-speed states are rare otherwise)
SWITCH_P = 0.3

_CLIENT, _CMD_INFOS, _CMD_POOL, _CMD_STOP = None, {}, [], []


def env_for_seed(seed):
    r = random.Random(seed).random()
    acc = 0.0
    for env_type, w in ENV_WEIGHTS:
        acc += w
        if r < acc:
            return env_type
    return ENV_WEIGHTS[-1][0]


def pick_profile(rng):
    r, acc = rng.random(), 0.0
    for name, w in PROFILES:
        acc += w
        if r < acc:
            return name
    return PROFILES[-1][0]


class RulePolicy:
    """Scores the previews (other controlled cars assumed IDLE) against a command profile and random preferences."""

    def __init__(self, rng, role):
        self.rng, self.role = rng, role
        self.min_ttc = rng.uniform(1.5, 4.0)
        self.merge_bonus = rng.uniform(0, 15)
        self.lc_penalty = rng.uniform(0, 6)
        self.lc_bonus = rng.uniform(5, 15)
        self.offset = rng.uniform(-3, 3)
        self.profile, self.target, self.lane_request, self.request_lane = "none", None, None, None

    def set_profile(self, name, u, i):
        if name == "let_merge" and self.role != "main":
            name = "none"
        self.profile = name
        self.target = {"hurry": self.rng.uniform(28, 40), "gentle": self.rng.uniform(5, 15), "stop": 0.0,
                       "graded": self.rng.uniform(0, 40)}.get(name)
        self.lane_request = {"change_left": "left", "change_right": "right"}.get(name)
        self.request_lane = u.controlled_vehicles[i].lane_index

    def params(self):
        return {"min_ttc": self.min_ttc, "merge_bonus": self.merge_bonus, "lc_penalty": self.lc_penalty,
                "lc_bonus": self.lc_bonus, "offset": self.offset}

    def act(self, u, i, outs):
        ego = u.controlled_vehicles[i]
        if self.lane_request is not None:
            now, req = ego.lane_index[2], self.request_lane[2]
            if (self.lane_request == "left" and now < req) or (self.lane_request == "right" and now > req):
                self.lane_request = None                          # requested lane change done
        target = self.target if self.target is not None else min(40.0, max(0.0, traffic_speed(u, ego) + self.offset))
        if self.profile == "let_merge":
            for v in u.controlled_vehicles:
                dx = v.position[0] - ego.position[0]
                if v is not ego and not v.crashed and on_ramp(u, v) and -60 < dx < 5:
                    target = min(target, max(0.0, v.speed - 4))
        stop = self.profile == "stop"            # really stop: only avoid DANGER (TTC < 1.5 s), weigh speed more
        min_ttc, w_speed = (1.5, 3.0) if stop else (self.min_ttc, 1.0)
        scores = {}
        for a, o in outs.items():
            if o["collision"]:
                scores[a] = -1e6 + (o["collision_after_s"] or 0)
                continue
            ttc = o["min_ttc_s"] if o["min_ttc_s"] is not None else 10.0
            s = -w_speed * abs(o["end_speed"] - target) + min(ttc, 6.0)
            if ttc < min_ttc:
                s -= 10 * (min_ttc - ttc)
            if o["merged"]:
                s += self.merge_bonus
            if o["end_lane"] != "same" and not o["merged"]:
                s += self.lc_bonus if o["end_lane"] == self.lane_request else -self.lc_penalty
            scores[a] = s
        return max(scores, key=scores.get)


class JevDriver:
    """Jev-AD (outcome previews, command grounding, maneuver lifecycle) fed with previews computed by the collector."""

    def __init__(self, env_type):
        from JevAD.agent import JevADAgent
        self.agent = JevADAgent(_CLIENT, env_type, input_mode="outcomes", predictor="idm", command_mode="both",
                                lifecycle=True, horizon_steps=HORIZON)

    def act(self, u, sce, i, outs, step):
        self.agent.outcome_fn = lambda ego_idx, available: outs
        return self.agent.act(u, sce, i, {}, step)


class Schedule:
    """Alternating normal (3-6 steps) / perturbation (2-4 steps) segments with a random initial phase."""

    def __init__(self, rng):
        self.rng = rng
        self.mode, self.left, self.kind = "normal", rng.randint(1, 6), None

    def next(self):
        if self.left <= 0:
            if self.mode == "normal":
                self.mode, self.left, self.kind = "perturb", self.rng.randint(2, 4), self.rng.choice(KINDS)
            else:
                self.mode, self.left, self.kind = "normal", self.rng.randint(3, 6), None
        self.left -= 1
        return self.mode, self.kind


def pick_command(rng):
    if rng.random() < NO_COMMAND_P:
        return None
    return rng.choice(_CMD_STOP) if rng.random() < STOP_COMMAND_P else rng.choice(_CMD_POOL)


def _same_record(r1, r2):
    return all(np.array_equal(r1[a]["traj"], r2[a]["traj"]) and r1[a]["crash_step"] == r2[a]["crash_step"]
               for a in r1)


def driver_for_seed(seed, jev_share):
    """Independent of env_for_seed (a separate, string-seeded stream; deterministic across runs)."""
    return "jev" if random.Random(f"driver:{seed}").random() < jev_share else "rule"


class EpisodeFailed(Exception):
    pass


def run_episode(job):
    seed, out_dir, jev_share, verify_reuse, force_env, force_driver, traffic = job
    path = os.path.join(out_dir, f"ep{seed:06d}.pkl.gz")
    if os.path.exists(path):
        return seed, None
    try:
        return seed, _run_episode(seed, path, jev_share, verify_reuse, force_env, force_driver, traffic)
    except EpisodeFailed as e:                  # nothing is written; rerunning the same command retries the seed
        return seed, {"failed": str(e)}


def _run_episode(seed, path, jev_share, verify_reuse, force_env, force_driver, traffic="default"):
    t0 = time.time()
    rng = random.Random(seed)
    rng.random()                                # consumed by the scenario draw in earlier versions; keeps streams apart
    env_type = force_env or env_for_seed(seed)
    env, u, sce = make_env(env_type, seed, traffic)
    n = len(u.controlled_vehicles)
    driver = force_driver or driver_for_seed(seed, jev_share)
    perturbed = rng.random() < 0.5
    roles = [vehicle_role(u, v, env_type) for v in u.controlled_vehicles]
    schedules = [Schedule(rng) for _ in range(n)]
    switches = {}                                   # step -> {car: new command / profile}
    if driver == "rule":
        drivers = [RulePolicy(rng, roles[i]) for i in range(n)]
        first = [pick_profile(rng) for _ in range(n)]
        for i in range(n):
            drivers[i].set_profile(first[i], u, i)
            if rng.random() < SWITCH_P:
                switches.setdefault(rng.randint(2, 10), {})[i] = pick_profile(rng)
        profiles = [{"profile": drivers[i].profile, **drivers[i].params()} for i in range(n)]
    else:
        drivers = [JevDriver(env_type) for _ in range(n)]
        text = pick_command(rng)
        target = "all" if is_roundabout(env_type) else rng.choice(["all", "all", "main", "ramp"])
        targeted = [target == "all" or roles[i] == target for i in range(n)]
        if not any(targeted):
            targeted = [True] * n
        for i in range(n):
            drivers[i].agent.set_command(_CMD_INFOS[text] if (text and targeted[i]) else None, 0, u, i)
        if rng.random() < SWITCH_P:
            new = pick_command(rng)
            switches[rng.randint(2, 10)] = {i: new for i in range(n) if targeted[i]}
        profiles = [{"command": text if targeted[i] else None, "target": target} for i in range(n)]
    ids = {}
    meta = {"env_type": env_type, "seed": seed, "driver": driver, "perturbed": perturbed, "traffic": traffic,
            "controlled": [u.road.vehicles.index(v) for v in u.controlled_vehicles], "roles": roles,
            "obstacles": [(float(o.position[0]), float(o.position[1]), float(o.heading), float(o.LENGTH),
                           float(o.WIDTH)) for o in u.road.objects if isinstance(o, Obstacle)],
            "profiles": profiles, "switches": {str(k): v for k, v in switches.items()}}
    jev = {"calls": 0, "input_tokens": 0, "errors": 0}
    reuse_check = {"checked": 0, "mismatched": 0}
    steps, end = [], "max_steps"
    for t in range(MAX_STEPS):
        for i, new in switches.get(t, {}).items():
            if driver == "rule":
                drivers[i].set_profile(new, u, i)
            else:
                drivers[i].agent.set_command(_CMD_INFOS[new] if new else None, t, u, i)
        vehicles = list(u.road.vehicles)
        for v in vehicles:
            ids.setdefault(id(v), len(ids))
        record = {"t": t, "vid": [ids[id(v)] for v in vehicles], "state": vehicle_rows(vehicles),
                  "lane": [str(v.lane_index) for v in vehicles], "ctrl": {}}
        # 1) simultaneous decisions from the same state; the previews assume the other controlled cars IDLE
        actual, sources, avails, commands, dec = {}, {}, {}, {}, {}
        for i, ego in enumerate(u.controlled_vehicles):
            if ego.crashed:
                actual[i] = IDLE
                continue
            avails[i] = sorted(set(a[i] for a in u.get_available_actions()))
            if driver == "rule":
                commands[i] = drivers[i].profile
            else:
                info = drivers[i].agent.cmd_info
                commands[i] = None if info is None else {"text": info["text"], "decision": info["decision"]}
            mode, kind = schedules[i].next() if perturbed else ("normal", None)
            if mode == "normal":
                rec = {}
                outs = preview_actions(u, i, avails[i], {}, HORIZON, record=rec)
                dec[i] = (outs, rec)
                if driver == "rule":
                    actual[i], sources[i] = drivers[i].act(u, i, outs), "rule"
                else:
                    try:
                        a, info = drivers[i].act(u, sce, i, outs, t)
                    except JevError as e:               # never store a fallback action as a Jev decision
                        env.close()
                        raise EpisodeFailed(f"JevError at step {t}: {e}")
                    jev["calls"] += info["decided_by"] == "jev"
                    jev["input_tokens"] += info.get("input_tokens", 0)
                    actual[i], sources[i] = a, "jev"
            else:
                a = rng.choice(avails[i]) if kind == "random" else KIND_ACTION[kind]
                actual[i] = a if a in avails[i] else IDLE
                sources[i] = "perturb-" + kind
                if driver == "jev":
                    drivers[i].agent.recent_actions.append(ACTION_NAMES[actual[i]])
        # 2) labels: the other controlled cars take their actual actions of this step
        for i, ego in enumerate(u.controlled_vehicles):
            if ego.crashed:
                continue
            others = {j: actual[j] for j in range(n) if j != i}
            if i in dec and all(a == IDLE for a in others.values()):
                outs, rec = dec[i]
                reused = True
                if verify_reuse:
                    rec2 = {}
                    preview_actions(u, i, avails[i], others, HORIZON, record=rec2)
                    reuse_check["checked"] += 1
                    reuse_check["mismatched"] += not _same_record(rec, rec2)
            else:
                rec = {}
                outs = preview_actions(u, i, avails[i], others, HORIZON, record=rec)
                reused = False
            record["ctrl"][i] = {
                "index": vehicles.index(ego), "role": roles[i], "target_speed": float(ego.target_speed),
                "target_lane": str(ego.target_lane_index), "speed_index": int(ego.speed_index),
                "action": actual[i], "source": sources[i], "command": commands[i], "avail": avails[i],
                "labels": {a: {"traj": rec[a]["traj"], "crash_step": rec[a]["crash_step"],
                               "set_after": rec[a]["set_after"], "outcome": outs[a], "reused": reused}
                           for a in avails[i]},
            }
        # 3) execute the joint action in the real (100 Hz) environment
        _, _, term, trunc, _ = env.step(tuple(actual.get(i, IDLE) for i in range(n)))
        steps.append(record)
        if term or trunc:
            end = "crash" if any(v.crashed for v in u.controlled_vehicles) else "done"
            break
    env.close()
    meta.update(end=end, n_steps=len(steps), seconds=time.time() - t0, jev=jev, reuse_check=reuse_check)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wb", compresslevel=3) as f:
        pickle.dump({"meta": meta, "steps": steps}, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return meta


def init_worker(model, cmd_infos, pool, stop):
    global _CLIENT, _CMD_INFOS, _CMD_POOL, _CMD_STOP
    _CLIENT = JevClient(model=model)
    _CMD_INFOS, _CMD_POOL, _CMD_STOP = cmd_infos, pool, stop


def command_pool(model):
    """The command pool and the example commands, grounded once with Jev (cached in result/jevad/command_cache.json)."""
    from JevAD import command as cmd
    from run_eval import CMD_CACHE, charge, read_json, write_json
    pool = json.load(open("commands/pool.json", encoding="utf-8"))
    examples = [c for c in json.load(open("commands/example.json")) if c["text"]]
    texts = [c["text"] for c in pool] + [c["text"] for c in examples]
    stop = [c["text"] for c in pool if c["maneuver"] == "stop"] + [c["text"] for c in examples if c["id"] == "stop"]
    texts = list(dict.fromkeys(texts))
    cache = read_json(CMD_CACHE, {})
    client = JevClient(model=model)
    for t in texts:
        if t not in cache:
            cache[t] = cmd.interpret(client, t)
            charge(cache[t]["input_tokens"])
    write_json(CMD_CACHE, cache)
    return {t: cache[t] for t in texts}, texts, list(dict.fromkeys(stop))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--jev-share", type=float, default=0.5)
    p.add_argument("--verify-reuse", action="store_true", help="re-simulate reused labels and compare (check)")
    p.add_argument("--budget-usd", type=float, default=6.0, help="Jev spend cap for this collection run")
    p.add_argument("--model", default="jev-1.13.0")
    p.add_argument("--env", default=None, help="force the scenario")
    p.add_argument("--driver", choices=["jev", "rule"], default=None, help="force the driver")
    p.add_argument("--max-failed", type=int, default=20, help="stop after this many failed (Jev error) episodes")
    p.add_argument("--balance", action="store_true", help="alternate jev / rule within each scenario over the seed range")
    p.add_argument("--traffic", default="default", help="behaviour of the surrounding vehicles (JevAD.traffic)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    from run_eval import charge
    os.makedirs(args.out, exist_ok=True)
    cmd_infos, pool_texts, stop_texts = command_pool(args.model)
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    drivers = {s: args.driver for s in seeds}
    if args.balance:
        count = Counter()
        for s in seeds:
            e = args.env or env_for_seed(s)
            drivers[s] = "jev" if count[e] % 2 == 0 else "rule"
            count[e] += 1
    jobs = [(s, args.out, args.jev_share, args.verify_reuse, args.env, drivers[s], args.traffic) for s in seeds]
    t0, done, spent, calls, errors, failed = time.time(), 0, 0.0, 0, 0, 0
    with Pool(args.workers, initializer=init_worker, initargs=(args.model, cmd_infos, pool_texts, stop_texts)) as pool:
        for seed, meta in pool.imap_unordered(run_episode, jobs):
            done += 1
            if meta is not None and "failed" in meta:
                failed += 1
                print(f"FAILED seed {seed}: {meta['failed']}", flush=True)
                if failed > args.max_failed:
                    print(f"{failed} failed episodes, stopping", flush=True)
                    pool.terminate()
                    break
                continue
            if meta is not None and meta["jev"]["input_tokens"]:
                charge(meta["jev"]["input_tokens"])
                spent += meta["jev"]["input_tokens"] * JEV_INPUT_PRICE_PER_MTOK / 1e6
                calls += meta["jev"]["calls"]
                errors += meta["jev"]["errors"]
            if done % 50 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] {time.time() - t0:.0f}s | jev calls {calls}, failed episodes {failed}, "
                      f"${spent:.2f}", flush=True)
            if spent > args.budget_usd:
                print(f"Jev budget ${args.budget_usd} reached, stopping", flush=True)
                pool.terminate()
                break
    print(f"done in {(time.time() - t0) / 60:.1f} min, {done} episodes, {failed} failed, Jev ${spent:.2f}")


if __name__ == "__main__":
    main()

"""
Closed-loop runs of Jev-AD on KoMA's highway-env scenarios.

Foresight (--predictor): wm = the language world model (start JevAD/wm/server.py first), idm = the oracle that copies
the simulator, cv = constant velocity, wm_oracle = the simulator answering in the world model's format (tests).

Examples (run from the repository root):
    python run_eval.py --agent jevad --predictor wm --command-set commands/example.json --seeds 1-50 \
        --out result/jevad/merge_wm                              # Jev-AD with world-model foresight
    python run_eval.py --agent jevad --input koma --command-set commands/example.json --seeds 1-50 \
        --out result/jevad/merge_koma_text                       # Jev with KoMA's scene text, no foresight
    python run_eval.py --agent rule --commands none --seeds 1-5 --out result/jevad/demo_rule    # needs no API key
    python run_eval.py --agent jevad --commands "Hurry up." --switch "6=Slow down, I feel sick." --seeds 1-20 --out ...
    python run_eval.py ... --video      # annotated mp4 per episode
"""
import argparse
import json
import multiprocessing as mp
import os
import time
import traceback

import numpy as np
import pandas as pd

from JevAD import command as cmd
from JevAD.agent import JevADAgent
from JevAD.jev_client import JEV_INPUT_PRICE_PER_MTOK, JevClient, JevError
from JevAD.preview import gap_and_ttc
from JevAD.rule_agent import RuleAgent
from JevAD.scenes import SHORT_NAMES, is_roundabout, make_env, on_ramp, vehicle_role

RESULTS_ROOT = "result/jevad"
LEDGER = os.path.join(RESULTS_ROOT, "cost_ledger.json")
CMD_CACHE = os.path.join(RESULTS_ROOT, "command_cache.json")
SPENT_BEFORE_LEDGER = 0.0  # USD spent before the ledger file was started

_CLIENT = None


def parse_seeds(items):
    seeds = []
    for item in items:
        if "-" in str(item):
            lo, hi = map(int, str(item).split("-"))
            seeds.extend(range(lo, hi + 1))
        else:
            seeds.append(int(item))
    return seeds


def read_json(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def write_json(path, obj):
    tmp = f"{path}.{os.getpid()}.tmp"                    # unique per process: several runs share the ledgers
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def _locked(path):
    """Exclusive lock for a read-modify-write of a ledger shared by concurrent runs."""
    import fcntl
    lock = open(path + ".lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    return lock


def spent_usd():
    return read_json(LEDGER, {"usd": SPENT_BEFORE_LEDGER})["usd"]


def charge(tokens):
    if not tokens:
        return spent_usd()
    lock = _locked(LEDGER)
    try:
        ledger = read_json(LEDGER, {"usd": SPENT_BEFORE_LEDGER, "input_tokens": 0})
        ledger["input_tokens"] = ledger.get("input_tokens", 0) + tokens
        ledger["usd"] += tokens * JEV_INPUT_PRICE_PER_MTOK / 1e6
        write_json(LEDGER, ledger)
    finally:
        lock.close()
    return ledger["usd"]


def interpretations(texts, agent_type, model, grounding=True):
    """Interpret every distinct command once; the cache keeps interpretations identical across experiments.
    grounding=False (ablation): the raw text goes to the driving step as an executed command, with no refusal."""
    if agent_type != "jevad":
        return {t: {"text": t, "decision": "execute"} for t in texts if t}
    if not grounding:
        return {t: {"text": t, "decision": "execute", "maneuver": "none", "intensity": 2.0, "ungrounded": True}
                for t in texts if t}
    cache = read_json(CMD_CACHE, {})
    client = JevClient(model=model)
    for t in texts:
        if t and t not in cache:
            cache[t] = cmd.interpret(client, t)
            charge(cache[t]["input_tokens"])
    write_json(CMD_CACHE, cache)
    return {t: cache[t] for t in texts if t}


def make_agent(args, env_type, sce):
    if args["agent"] == "rule":
        return RuleAgent(env_type, predictor=args["predictor"], horizon_steps=args["horizon"])
    return JevADAgent(_CLIENT, env_type, input_mode=args["input"], predictor=args["predictor"],
                      command_mode=args["command_mode"], lifecycle=args["lifecycle"], horizon_steps=args["horizon"])


def init_worker(model, use_jev=True):
    """Jev client of the workers; the rule agent decides without a model and needs no Jev key."""
    global _CLIENT
    if use_jev:
        _CLIENT = JevClient(model=model)


def caption(i, info, role):
    from JevAD.video import VEHICLE_COLORS
    color = VEHICLE_COLORS[i % len(VEHICLE_COLORS)]
    if info is None:
        return f"Veh {i} ({role}): crashed", (240, 90, 90)
    probs = " ".join(f"{k}:{v:.2f}" for k, v in sorted(info["probabilities"].items(), key=lambda kv: -kv[1]))
    tag = {"local": "LOCAL(only option)", "fallback": "FALLBACK(api error)", "rule": "rule"}.get(
        info["decided_by"])
    if tag is None:
        tag = f"conf {info['confidence']:.2f}"
    done = " | maneuver done" if info.get("maneuver_completed_at") is not None else ""
    return f"Veh {i} ({role}): {info['action_name']:<12} {tag} | {probs}{done}", color


def command_caption(info):
    if info is None:
        return "Passenger: (no command)"
    extra = {"refuse": "  -> REFUSED (unsafe)", "clarify": "  -> DECLINED, would ask to clarify",
             "ignore": "  -> ignored (not about driving)"}.get(info.get("decision"), "")
    if "intensity" in info and info.get("decision") == "execute":
        extra = f"  -> style {info['intensity']:.1f}/4, maneuver: {info['maneuver']}"
    return f'Passenger: "{info["text"]}"{extra}'


def run_episode(task):
    args = task["args"]
    env_type, seed = task["env_type"], task["seed"]
    env, u, sce = make_env(env_type, seed, args.get("traffic", "default"))
    n = u.config["controlled_vehicles_count"]
    roles = [vehicle_role(u, v, env_type) for v in u.controlled_vehicles]
    agents = [make_agent(args, env_type, sce) for _ in range(n)]
    history = None
    record = args.get("record_dir")
    if record:
        # optional record: every world-model query and the realized 20 Hz trajectories of all vehicles
        import pickle
        from JevAD.preview import vehicle_rows
        from JevAD.wm import rollout as _rollout
        _rollout.RECORDER = []
        realized, road_step, substep = [], u.road.step, [0]
        per_policy = int(u.config["simulation_frequency"] // u.config["policy_frequency"])
        sub = per_policy // 10                                  # 20 Hz frames from the 100 Hz simulation

        def step_and_record(dt):
            road_step(dt)
            substep[0] += 1
            if substep[0] % sub == 0:
                realized.append(([id(v) for v in u.road.vehicles], vehicle_rows(u.road.vehicles)))
        u.road.step = step_and_record
        executed = []
    if args["predictor"] in ("wm", "wm_oracle"):
        from JevAD.wm.rollout import EpisodeHistory, HttpWM, OracleWM
        history = EpisodeHistory()
        backend = OracleWM() if args["predictor"] == "wm_oracle" else HttpWM(args["wm_url"])
        for ag in agents:
            ag.history, ag.wm_backend, ag.wm_intent = history, backend, args["wm_intent"]
    targeted = [args["target"] == "all" or roles[i] == args["target"] or (args["target"] == "main" and roles[i] == "ego")
                for i in range(n)]
    info0 = task["info"]
    for i, ag in enumerate(agents):
        ag.set_command(info0 if targeted[i] else None, 0, u, i)
    recorder = None
    if task["video"]:
        from JevAD.video import AnnotatedRecorder
        recorder = AnnotatedRecorder(u, task["video"])
        recorder.lines = [(f"{task['label']} | seed {seed}", (235, 235, 235)),
                          (command_caption(info0), (130, 200, 255))]
        recorder.capture_frame(force=True)

    rows, decisions = [], []
    crashed = [False] * n
    speeds, effs, safs = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)]
    min_ttc = [None] * n
    left_changes, right_changes = [0] * n, [0] * n
    first_stop = [None] * n
    completed_at = [None] * n
    tokens, api_errors = 0, 0
    current_info = info0
    step = 0
    try:
        for step in range(args["steps"]):
            if task["switch_step"] is not None and step == task["switch_step"]:
                current_info = task["switch_info"]
                for i, ag in enumerate(agents):
                    if targeted[i]:
                        ag.set_command(current_info, step, u, i)
                if recorder:
                    recorder.lines[1] = (command_caption(current_info) + f"   [changed at t={step * 0.5:.1f}s]",
                                         (255, 220, 120))
            planned, infos = {}, {}
            if history is not None:
                history.observe(u)
            for i in range(n):
                if u.controlled_vehicles[i].crashed:
                    planned[i] = 1
                    continue
                try:
                    # simultaneous (default): every car decides from the same state without the others' actions of
                    # this step; sequential (earlier runs): later cars see the actions already chosen by earlier ones
                    seen = planned if args["protocol"] == "sequential" else {}
                    a, info = agents[i].act(u, sce, i, seen, step)
                except JevError as e:
                    api_errors += 1
                    print(f"[JEV ERROR] {e} -> IDLE", flush=True)
                    a, info = 1, {"action_name": "IDLE", "decided_by": "fallback", "probabilities": {"IDLE": 1.0},
                                  "confidence": None, "latency_ms": 0.0, "input_tokens": 0}
                planned[i], infos[i] = a, info
                if info.get("decided_by") == "jev":             # Jev ledger
                    tokens += info.get("input_tokens", 0)
                if info.get("maneuver_completed_at") is not None and completed_at[i] is None:
                    completed_at[i] = step
            if history is not None:
                history.act(planned)
            if record:
                executed.append({i: int(a) for i, a in planned.items()})
            if recorder:
                recorder.lines = recorder.lines[:2] + [caption(i, infos.get(i), roles[i]) for i in range(n)]
                recorder.lines[0] = (f"{task['label']} | seed {seed} | step {step + 1}/{args['steps']} | "
                                     f"t={step * 0.5:.1f}s", (235, 235, 235))
            prev_lanes = [v.lane_index for v in u.controlled_vehicles]
            _, _, terminated, truncated, _ = env.step(tuple(planned[i] for i in range(n)))
            if recorder:
                recorder.capture_frame(force=True)
            speed, eff, saf = sce.evaluation(n)
            for i in range(n):
                v = u.controlled_vehicles[i]
                crashed[i] = crashed[i] or v.crashed
                speeds[i].append(speed[i]); effs[i].append(eff[i]); safs[i].append(saf[i])
                for _, ttc in gap_and_ttc(u.road, v).values():
                    if ttc is not None:
                        min_ttc[i] = ttc if min_ttc[i] is None else min(min_ttc[i], ttc)
                if v.lane_index[2] < prev_lanes[i][2]:
                    left_changes[i] += 1
                elif v.lane_index[2] > prev_lanes[i][2]:
                    right_changes[i] += 1
                if first_stop[i] is None and v.speed < 1.0:
                    first_stop[i] = step
                info = infos.get(i)
                row = {"episode": task["name"], "step": step, "vehicle": i, "role": roles[i],
                       "command_id": task["cmd_id"], "action": info["action_name"] if info else None,
                       "decided_by": info["decided_by"] if info else "crashed",
                       "confidence": info["confidence"] if info else None,
                       "latency_ms": info["latency_ms"] if info else None,
                       "input_tokens": info.get("input_tokens", 0) if info else 0,
                       "maneuver_done_p": info.get("maneuver_done_p") if info else None,
                       "output_tokens": info.get("output_tokens", 0) if info else 0,
                       "parse_ok": info.get("parse_ok") if info else None,
                       "invalid_action": info.get("invalid_action") if info else None,
                       "speed": speed[i], "efficiency": eff[i], "safety": saf[i],
                       "lane": str(v.lane_index), "crashed": v.crashed}
                rows.append(row)
                if info is not None:
                    decisions.append({**row, "probabilities": info["probabilities"],
                                      "available": info.get("available"), "outcomes": info.get("outcomes")})
            if terminated or truncated:
                break
    finally:
        if record:
            os.makedirs(record, exist_ok=True)
            with open(os.path.join(record, task["name"] + ".pkl"), "wb") as f:
                pickle.dump({"env_type": env_type, "seed": seed, "traffic": args.get("traffic", "default"),
                             "controlled_ids": [id(v) for v in u.controlled_vehicles], "queries": _rollout.RECORDER,
                             "history": history.steps if history is not None else None, "executed": executed,
                             "realized": realized, "frames_per_step": 10}, f, protocol=pickle.HIGHEST_PROTOCOL)
            _rollout.RECORDER = None
        if recorder:
            verdict = " | ".join(f"Veh {i}: " + ("COLLISION" if crashed[i] else "OK") for i in range(n))
            recorder.lines = recorder.lines[:2] + [(f"RESULT after {step + 1} steps: {verdict}",
                                                    (255, 90, 90) if any(crashed) else (120, 230, 120))]
            recorder.capture_frame(force=True)
            recorder.hold(2.0)
            recorder.close()
        env.close()

    summaries = []
    for i in range(n):
        v = u.controlled_vehicles[i]
        if is_roundabout(env_type):
            reached = v.lane_index[0] in ("ex", "exs") and v.lane_index[1] in ("exs", "exr")
            task_ok = not crashed[i] and reached
        elif roles[i] == "ramp":
            task_ok = not crashed[i] and not on_ramp(u, v)
        else:
            task_ok = not crashed[i]
        d = [r for r in rows if r["vehicle"] == i and r["decided_by"] == "jev"]
        summaries.append({
            "episode": task["name"], "env": SHORT_NAMES[env_type], "agent": args["agent"], "label": task["label"],
            "command_id": task["cmd_id"], "command": info0["text"] if info0 else None,
            "decision": info0.get("decision") if info0 else None,
            "switch_command": task["switch_info"]["text"] if task["switch_info"] else None,
            "seed": seed, "repeat": task["repeat"], "vehicle": i, "role": roles[i], "commanded": targeted[i],
            "collision": crashed[i], "task_success": task_ok, "steps": step + 1,
            "avg_speed": float(np.mean(speeds[i])) if speeds[i] else None,
            "final_speed": float(speeds[i][-1]) if speeds[i] else None,
            "avg_efficiency": float(np.mean(effs[i])) if effs[i] else None,
            "avg_safety": float(np.mean(safs[i])) if safs[i] else None,
            "min_ttc": min_ttc[i], "left_changes": left_changes[i], "right_changes": right_changes[i],
            "first_stop_step": first_stop[i], "maneuver_completed_step": completed_at[i],
            "jev_calls": len(d),
            "mean_confidence": float(np.mean([r["confidence"] for r in d])) if d and d[0]["confidence"] is not None else None,
            "parse_failures": sum(r["parse_ok"] is False for r in d),
            "mean_latency_ms": float(np.mean([r["latency_ms"] for r in d])) if d else None,
            "api_errors": api_errors,
        })
    return {"rows": rows, "decisions": decisions, "summaries": summaries, "tokens": tokens, "name": task["name"]}


def safe_run(task):
    try:
        return run_episode(task)
    except Exception:
        return {"error": traceback.format_exc(), "name": task["name"], "tokens": 0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["jevad", "rule"], default="jevad",
                   help="jevad: Jev-AD, typed decisions by Jev; rule: a hand-written cost on the same foresight, no "
                        "model and no API key")
    p.add_argument("--input", choices=["koma", "outcomes", "both"], default="outcomes",
                   help="what the decision maker reads: outcomes = the foreseen consequences of every action (Jev-AD); "
                        "koma = KoMA's scene text without foresight (Jev + KoMA text); both = KoMA's text and the "
                        "consequences")
    p.add_argument("--protocol", choices=["simultaneous", "sequential"], default="simultaneous",
                   help="multi-car decisions: simultaneous (as KoMA; default) or sequential (later cars see the actions "
                        "already chosen in this step)")
    p.add_argument("--predictor", choices=["idm", "cv", "wm", "wm_oracle"], default="idm",
                   help="idm/cv: simulator-copy previews; wm: learned world model (server at --wm-url); "
                        "wm_oracle: the simulator answering as a perfect world model (tests)")
    p.add_argument("--wm-url", default="http://127.0.0.1:8765/predict")
    p.add_argument("--wm-intent", choices=["worst", "top1", "idle"], default="worst",
                   help="world-model previews: every likely action of the other controlled car (worst case), only the "
                        "most likely one, or assume it keeps IDLE (ablation)")
    p.add_argument("--traffic", default="default", help="behaviour of the surrounding vehicles (JevAD.traffic)")
    p.add_argument("--record-realized", default=None,
                   help="directory for per-episode records of every world-model query and the realized 20 Hz trajectories")
    p.add_argument("--no-grounding", action="store_true",
                   help="ablation: pass the raw command text to the driving step without grounding (no refusal)")
    p.add_argument("--command-mode", choices=["raw", "normalized", "both"], default="both")
    p.add_argument("--no-lifecycle", action="store_true")
    p.add_argument("--horizon", type=int, default=4, help="preview horizon in decision steps (0.5 s each)")
    p.add_argument("--envs", nargs="+", default=["KoMA-merge-generalization"])
    p.add_argument("--commands", nargs="+", default=["none"], help='command texts; "none" = no command')
    p.add_argument("--command-set", help="JSON list of {id, text} (overrides --commands)")
    p.add_argument("--switch", help='"STEP=TEXT": replace the command of the targeted vehicles at STEP')
    p.add_argument("--target", choices=["all", "main", "ramp"], default="all",
                   help="which controlled vehicles receive the command (by role; roundabout ego counts as main)")
    p.add_argument("--seeds", nargs="+", default=["1"])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--video", action="store_true")
    p.add_argument("--skip-done", action="store_true", help="skip episodes already in <out>/episodes.csv")
    p.add_argument("--label", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="jev-1.13.0")
    p.add_argument("--budget-usd", type=float, default=19.5, help="stop when the ledger total reaches this")
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    if args.command_set:
        with open(args.command_set) as f:
            commands = [(c["id"], c["text"]) for c in json.load(f)]
    else:
        commands = [(f"c{k}" if t.lower() != "none" else "none", None if t.lower() == "none" else t)
                    for k, t in enumerate(args.commands)]
    switch_step, switch_text = (None, None)
    if args.switch:
        s, switch_text = args.switch.split("=", 1)
        switch_step = int(s)
    if args.no_grounding:
        args.command_mode = "raw"
    if args.agent == "jevad" and spent_usd() >= args.budget_usd:
        raise SystemExit(f"Budget reached: ${spent_usd():.3f} >= ${args.budget_usd}")
    infos = interpretations([t for _, t in commands] + ([switch_text] if switch_text else []), args.agent, args.model,
                            grounding=not args.no_grounding)

    run_args = {"agent": args.agent, "input": args.input, "predictor": args.predictor,
                "command_mode": args.command_mode, "lifecycle": not args.no_lifecycle, "horizon": args.horizon,
                "steps": args.steps, "target": args.target, "wm_url": args.wm_url,
                "protocol": args.protocol, "wm_intent": args.wm_intent,
                "grounding": not args.no_grounding, "traffic": args.traffic, "record_dir": args.record_realized}
    label = args.label or (f"Jev-AD [{args.input}, {args.predictor}, cmd={args.command_mode}"
                           f"{', no lifecycle' if args.no_lifecycle else ''}"
                           f"{', intent=' + args.wm_intent if args.predictor.startswith('wm') else ''}"
                           f"{', no grounding' if args.no_grounding else ''}]" if args.agent == "jevad"
                           else "Rule + previews")
    write_json(os.path.join(args.out, "run_config.json"),
               {**vars(args), "run_args": run_args, "label": label,
                "interpretations": {t: infos.get(t) for _, t in commands if t}})

    tasks = []
    for env_type in args.envs:
        for cmd_id, text in commands:
            for seed in parse_seeds(args.seeds):
                for r in range(args.repeats):
                    name = f"{SHORT_NAMES[env_type]}_{cmd_id}_s{seed}" + (f"_r{r}" if args.repeats > 1 else "")
                    tasks.append({
                        "args": run_args, "env_type": env_type, "seed": seed, "repeat": r, "cmd_id": cmd_id,
                        "info": infos.get(text) if text else None, "name": name, "label": label,
                        "switch_step": switch_step, "switch_info": infos.get(switch_text) if switch_text else None,
                        "video": os.path.join(args.out, name + ".mp4") if args.video else None,
                    })

    if args.skip_done and os.path.exists(os.path.join(args.out, "episodes.csv")):
        done_names = set(pd.read_csv(os.path.join(args.out, "episodes.csv")).episode)
        tasks = [t for t in tasks if t["name"] not in done_names]
        print(f"skipping {len(done_names)} finished episodes; {len(tasks)} to run", flush=True)
    steps_path = os.path.join(args.out, "steps.csv")
    episodes_path = os.path.join(args.out, "episodes.csv")
    t0 = time.time()
    done = 0
    with mp.Pool(args.workers, initializer=init_worker,
                 initargs=(args.model, args.agent == "jevad")) as pool, \
            open(os.path.join(args.out, "decisions.jsonl"), "a") as jsonl:
        for res in pool.imap_unordered(safe_run, tasks):
            done += 1
            if "error" in res:
                print(f"[FAIL] {res['name']}\n{res['error']}", flush=True)
                continue
            total = charge(res["tokens"]) if args.agent == "jevad" else spent_usd()
            pd.DataFrame(res["rows"]).to_csv(steps_path, mode="a", index=False, header=not os.path.exists(steps_path))
            pd.DataFrame(res["summaries"]).to_csv(episodes_path, mode="a", index=False,
                                                  header=not os.path.exists(episodes_path))
            for d in res["decisions"]:
                jsonl.write(json.dumps(d) + "\n")
            brief = " ".join(f"v{s['vehicle']}={'CRASH' if s['collision'] else 'ok'}" for s in res["summaries"])
            print(f"[{done}/{len(tasks)}] {res['name']}: {brief} | {time.time() - t0:.0f}s | ledger ${total:.3f}",
                  flush=True)
            if args.agent == "jevad" and total >= args.budget_usd:
                print(f"Budget reached (${total:.3f}); stopping.", flush=True)
                pool.terminate()
                break
    print(f"Finished {done}/{len(tasks)} episodes in {(time.time() - t0) / 60:.1f} min; ledger ${spent_usd():.3f}")


if __name__ == "__main__":
    main()

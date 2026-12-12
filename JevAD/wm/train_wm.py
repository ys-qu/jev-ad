"""
Train the language world model of Jev-AD. Runs in the world-model environment (torch, transformers, peft);
no highway-env imports. Single GPU: python JevAD/wm/train_wm.py ...; two GPUs: torchrun --nproc_per_node 2 ...

Input : the history text (JevAD.wm.text.render_state) + the ego's candidate action + the action of the other
        autonomous car C (teacher-forced with its actual action; "none" when C is not tracked)
Output: controls (acceleration, steering) of the 9 tracked slots at K keyframes over the 2 s preview (K*9*2 numbers),
        and the distribution of C's action at t (intention head)
Trajectories: keyframes -> linear interpolation to 20 Hz -> the simulator's kinematic bicycle model, integrated from
        the observed state at t (differentiable). Position targets come from integrating the recorded controls, which
        reproduces the simulator to 1e-4 m.
Loss  : smooth L1 on normalized keyframe controls + smooth L1 on positions (m) + cross-entropy on C's action.

    torchrun --nproc_per_node 2 JevAD/wm/train_wm.py --train data/wm/samples/train --val data/wm/samples/val \
        --out checkpoints/wm_chunk_v1
"""
import argparse
import glob
import json
import math
import os
import pickle
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoTokenizer

SLOTS, STEPS, DT = 9, 40, 0.05
LENGTH, MAX_SPEED, MIN_SPEED = 5.0, 40.0, -40.0
MAX_STEER = math.pi / 3                    # highway-env ControlledVehicle.MAX_STEERING_ANGLE
NO_ACTION = 5                              # C action id when C is not tracked
SUFFIX = "\npredict the next 2 s"
EGO_WEIGHT = 2.0
EVAL_FRAMES = {"0.5s": 9, "1s": 19, "2s": 39}


# ----- kinematics -----------------------------------------------------------------------------------------------------

def hat_basis(T, K):
    """[T, K] linear-interpolation weights of K uniformly spaced knots over substeps 0..T-1 (JevAD.wm.kinematics)."""
    knots = np.linspace(0, T - 1, K)
    B = np.zeros((T, K), dtype=np.float32)
    for t in range(T):
        j = min(np.searchsorted(knots, t, side="right") - 1, K - 2)
        w = (t - knots[j]) / (knots[j + 1] - knots[j])
        B[t, j], B[t, j + 1] = 1 - w, w
    return B, np.rint(knots).astype(int)


def integrate(init, ctrl):
    """init [N, S, 4] (x, y, heading, speed); ctrl [N, T, S, 2] -> positions [N, T, S, 2] (float32, differentiable)."""
    x, y, h, v = init.unbind(-1)
    out = []
    for k in range(ctrl.shape[1]):
        a, d = ctrl[:, k, :, 0], ctrl[:, k, :, 1]
        a = torch.where(v > MAX_SPEED, torch.minimum(a, MAX_SPEED - v), a)
        a = torch.where(v < MIN_SPEED, torch.maximum(a, MIN_SPEED - v), a)
        beta = torch.atan(0.5 * torch.tan(d))
        x = x + v * torch.cos(h + beta) * DT
        y = y + v * torch.sin(h + beta) * DT
        h = h + v * torch.sin(beta) / (LENGTH / 2) * DT
        v = v + a * DT
        out.append(torch.stack([x, y], -1))
    return torch.stack(out, 1)


# ----- data -----------------------------------------------------------------------------------------------------------

def load_shards(paths, limit=None):
    samples = []
    for f in paths:
        with open(f, "rb") as fh:
            samples.extend(pickle.load(fh))
        if limit and len(samples) >= limit:
            break
    return samples[:limit] if limit else samples


def norm_stats(samples, n=20000, seed=0):
    """Mean and std of (acceleration, steering) over valid (frame, slot) entries."""
    pick = random.Random(seed).sample(samples, min(n, len(samples)))
    vals = np.concatenate([s["ctrl"][s["valid"]] for s in pick])
    return vals.mean(0).astype(np.float32), (vals.std(0) + 1e-4).astype(np.float32)


def collate(batch, tok, device, max_len):
    enc = tok([s["text"] + SUFFIX for s in batch], return_tensors="pt", padding=True, truncation=True,
              max_length=max_len)
    si, a_ego, a_c, ctrl, valid, init, slot = [], [], [], [], [], [], []
    for b, s in enumerate(batch):
        for k, a in enumerate(s["avail"]):
            si.append(b)
            a_ego.append(a)
            a_c.append(s["c_action"] if s["c_slot"] >= 0 else NO_ACTION)
            ctrl.append(s["ctrl"][k])
            valid.append(s["valid"][k])
            init.append(s["init"])
            slot.append(s["slot_mask"])
    c_mask = np.zeros((len(batch), 5), dtype=bool)
    c_label = np.full(len(batch), -100, dtype=np.int64)
    for b, s in enumerate(batch):
        if s["c_slot"] >= 0:
            c_mask[b, s["c_avail"]] = True
            c_label[b] = s["c_action"]
    t = lambda x, dt=None: torch.as_tensor(np.stack(x) if isinstance(x, list) else x, dtype=dt).to(device)
    return {"ids": enc["input_ids"].to(device), "am": enc["attention_mask"].to(device),
            "si": torch.tensor(si, device=device), "a_ego": torch.tensor(a_ego, device=device),
            "a_c": torch.tensor(a_c, device=device), "ctrl": t(ctrl, torch.float32), "valid": t(valid, torch.bool),
            "init": t(init, torch.float32), "slot": t(slot, torch.bool), "c_mask": t(c_mask, torch.bool),
            "c_label": t(c_label, torch.long)}


def batches(samples, batch_states, shuffle, seed=0):
    idx = list(range(len(samples)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for k in range(0, len(idx) - batch_states + 1 if shuffle else len(idx), batch_states):
        yield [samples[i] for i in idx[k:k + batch_states]]


# ----- model ----------------------------------------------------------------------------------------------------------

class WorldModel(nn.Module):
    def __init__(self, base, keyframes, lora_r=16, action_dim=64, gradient_checkpointing=True):
        super().__init__()
        lm = AutoModel.from_pretrained(base, torch_dtype=torch.float32)
        lm.config.use_cache = False
        if gradient_checkpointing:
            lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            lm.enable_input_require_grads()
        self.lm = get_peft_model(lm, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05,
                                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                "gate_proj", "up_proj", "down_proj"]))
        hidden = lm.config.hidden_size
        self.K = keyframes
        self.act_ego = nn.Embedding(5, action_dim)
        self.act_c = nn.Embedding(6, action_dim)
        self.head = nn.Sequential(nn.Linear(hidden + 2 * action_dim, 1024), nn.GELU(), nn.Linear(1024, 1024),
                                  nn.GELU(), nn.Linear(1024, keyframes * SLOTS * 2))
        self.intent = nn.Sequential(nn.Linear(hidden, 512), nn.GELU(), nn.Linear(512, 5))

    def encode(self, ids, am):
        h = self.lm(input_ids=ids, attention_mask=am).last_hidden_state
        last = am.sum(1) - 1                                       # right padding
        return h[torch.arange(h.size(0), device=h.device), last].float()

    def heads(self, h, si, a_ego, a_c):
        """h [B, hidden]; si/a_ego/a_c [N] -> normalized keyframe controls [N, K, SLOTS, 2], intention logits [B, 5]."""
        x = torch.cat([h[si], self.act_ego(a_ego), self.act_c(a_c)], -1)
        return self.head(x).view(-1, self.K, SLOTS, 2), self.intent(h)

    def forward(self, ids, am, si, a_ego, a_c):
        with torch.autocast("cuda", dtype=torch.float16):
            h = self.encode(ids, am)
        return self.heads(h, si, a_ego, a_c)


class Kinematics:
    """Keyframe fit of the targets, keyframe -> 20 Hz interpolation and integration, on one device."""

    def __init__(self, K, mean, std, device):
        B, knot_idx = hat_basis(STEPS, K)
        self.B = torch.tensor(B, device=device)                              # [T, K]
        self.pinv = torch.linalg.pinv(self.B)                                # [K, T]
        self.knot_idx = torch.tensor(knot_idx, device=device)
        self.mean = torch.tensor(mean, device=device)
        self.std = torch.tensor(std, device=device)

    def fit(self, ctrl):
        """[N, T, S, 2] -> least-squares keyframes [N, K, S, 2]."""
        return torch.einsum("kt,ntsc->nksc", self.pinv, ctrl)

    def expand(self, knots):
        return torch.einsum("tk,nksc->ntsc", self.B, knots)

    def controls(self, pred_norm):
        """Normalized keyframes -> physical controls (steering clamped to the simulator's range)."""
        knots = pred_norm * self.std + self.mean
        return torch.stack([knots[..., 0], knots[..., 1].clamp(-MAX_STEER, MAX_STEER)], -1)


def losses(pred_norm, logits, batch, kin):
    """Returns total, parts, and (pred_pos, true_pos) for metrics."""
    valid = batch["valid"] & batch["slot"][:, None, :]                          # [N, T, S]
    w_slot = torch.ones(SLOTS, device=valid.device)
    w_slot[0] = EGO_WEIGHT
    true_knots = kin.fit(batch["ctrl"])
    kv = valid[:, kin.knot_idx, :]                                              # [N, K, S]
    l_ctrl = F.smooth_l1_loss(pred_norm, (true_knots - kin.mean) / kin.std, reduction="none", beta=1.0).mean(-1)
    wk = kv.float() * w_slot
    l_ctrl = (l_ctrl * wk).sum() / wk.sum().clamp(min=1)
    pred_pos = integrate(batch["init"], kin.expand(kin.controls(pred_norm.float())))
    with torch.no_grad():
        true_pos = integrate(batch["init"], batch["ctrl"])
    l_pos = F.smooth_l1_loss(pred_pos, true_pos, reduction="none", beta=1.0).sum(-1)
    wp = valid.float() * w_slot
    l_pos = (l_pos * wp).sum() / wp.sum().clamp(min=1)
    masked = logits.float().masked_fill(~batch["c_mask"], -1e4)
    l_int = F.cross_entropy(masked, batch["c_label"], ignore_index=-100, reduction="sum") / \
        (batch["c_label"] >= 0).sum().clamp(min=1)
    return l_ctrl + l_pos + 0.5 * l_int, {"ctrl": l_ctrl.item(), "pos": l_pos.item(), "int": l_int.item()}, \
        (pred_pos.detach(), true_pos, valid)


@torch.no_grad()
def evaluate(model, samples, tok, kin, device, args):
    net = model.module if hasattr(model, "module") else model
    net.eval()
    parts, errs, hit, hit2, n_int = [], {}, 0, 0, 0
    for batch in batches(samples, args.batch_states, shuffle=False):
        b = collate(batch, tok, device, args.max_len)
        pred, logits = net(b["ids"], b["am"], b["si"], b["a_ego"], b["a_c"])
        _, part, (pp, tp, valid) = losses(pred, logits, b, kin)
        parts.append(part)
        d = torch.linalg.norm(pp - tp, dim=-1)                                  # [N, T, S]
        c_slot = torch.tensor([s["c_slot"] for s in batch], device=device)[b["si"]]
        for name, f in EVAL_FRAMES.items():
            v = valid[:, f]
            groups = {"ego": v[:, 0], "C": v & (torch.arange(SLOTS, device=device)[None] == c_slot[:, None]),
                      "others": v & (torch.arange(SLOTS, device=device)[None] != c_slot[:, None])}
            groups["others"][:, 0] = False
            for g, m in groups.items():
                vals = d[:, f][m] if g != "ego" else d[:, f, 0][m]
                errs.setdefault(f"{g}_{name}", []).extend(vals.tolist())
        lab = b["c_label"]
        ok = lab >= 0
        top = logits.float().masked_fill(~b["c_mask"], -1e4).topk(2, -1).indices
        hit += (top[:, 0] == lab)[ok].sum().item()
        hit2 += ((top == lab[:, None]).any(-1))[ok].sum().item()
        n_int += ok.sum().item()
    net.train()
    out = {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}
    for k, v in errs.items():
        if v:
            out[f"err_{k}_med"] = float(np.median(v))
            out[f"err_{k}_p95"] = float(np.percentile(v, 95))
    out["intent_acc"] = hit / max(n_int, 1)
    out["intent_top2"] = hit2 / max(n_int, 1)
    return out


def save(model, opt, sched, scaler, step, epoch, path, extra):
    net = model.module if hasattr(model, "module") else model
    os.makedirs(path, exist_ok=True)
    net.lm.save_pretrained(os.path.join(path, "lora"))
    torch.save({"act_ego": net.act_ego.state_dict(), "act_c": net.act_c.state_dict(), "head": net.head.state_dict(),
                "intent": net.intent.state_dict()}, os.path.join(path, "heads.pt"))
    if opt is not None:
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "epoch": epoch}, os.path.join(path, "train_state.pt"))
    with open(os.path.join(path, "info.json"), "w") as f:
        json.dump({"step": step, "epoch": epoch, **extra}, f, indent=1)


def load_world_model(ckpt, base="Qwen/Qwen2.5-0.5B", device="cuda:0"):
    """Model (eval mode), tokenizer, Kinematics and config from a checkpoint directory written by main()."""
    from peft import load_peft_weights, set_peft_model_state_dict
    cfg = json.load(open(os.path.join(os.path.dirname(ckpt.rstrip("/")), "config.json")))
    model = WorldModel(base, cfg["keyframes"], gradient_checkpointing=False)
    set_peft_model_state_dict(model.lm, load_peft_weights(os.path.join(ckpt, "lora"), device="cpu"))
    heads = torch.load(os.path.join(ckpt, "heads.pt"), map_location="cpu")
    for name in ("act_ego", "act_c", "head", "intent"):
        getattr(model, name).load_state_dict(heads[name])
    model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(base)
    tok.padding_side = "right"
    kin = Kinematics(cfg["keyframes"], np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32), device)
    return model, tok, kin, cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--keyframes", type=int, default=10)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-states", type=int, default=8, help="states per GPU per step")
    p.add_argument("--lr-lora", type=float, default=2e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--max-len", type=int, default=896)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--val-states", type=int, default=1000)
    p.add_argument("--train-shards", type=int, default=None, help="use only the first N shards (tests)")
    p.add_argument("--max-steps", type=int, default=None, help="stop after N steps (tests)")
    p.add_argument("--resume", action="store_true", help="continue from <out>/latest")
    p.add_argument("--init-from", default=None,
                   help="continual learning: start from this checkpoint (its LoRA, heads, normalization and K)")
    p.add_argument("--replay", default=None, help="continual learning: shards of the original training data")
    p.add_argument("--replay-ratio", type=float, default=1.0, help="replayed samples per memory sample")
    args = p.parse_args()

    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ["LOCAL_RANK"])
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    device = f"cuda:{local}"
    torch.manual_seed(0)
    main_proc = rank == 0

    shards = sorted(glob.glob(os.path.join(args.train, "shard*.pkl")))[:args.train_shards]
    train = load_shards(shards[rank::world])
    if args.replay:
        # replay a random subset of the original data (fixed seed), split over ranks like the memory
        rshards = sorted(glob.glob(os.path.join(args.replay, "shard*.pkl")))
        random.Random(1).shuffle(rshards)
        need = int(len(train) * args.replay_ratio)
        pool = load_shards(rshards[rank::world][:max(1, need // 2000 + 2)])
        train = train + random.Random(2 + rank).sample(pool, min(need, len(pool)))
        random.Random(3 + rank).shuffle(train)
    if main_proc:
        os.makedirs(args.out, exist_ok=True)
        val = load_shards(sorted(glob.glob(os.path.join(args.val, "shard*.pkl"))))
        val = random.Random(0).sample(val, min(args.val_states, len(val)))
        if args.init_from:
            cfg = json.load(open(os.path.join(os.path.dirname(args.init_from.rstrip("/")), "config.json")))
            mean, std = np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32)
            args.keyframes = cfg["keyframes"]
            json.dump({**cfg, "init_from": args.init_from, "args": vars(args)},
                      open(os.path.join(args.out, "config.json"), "w"), indent=1)
        elif args.resume:
            cfg = json.load(open(os.path.join(args.out, "config.json")))
            mean, std = np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32)
        else:
            mean, std = norm_stats(train)
            json.dump({"keyframes": args.keyframes, "mean": mean.tolist(), "std": std.tolist(), "slots": SLOTS,
                       "steps": STEPS, "suffix": SUFFIX, "base": args.base, "args": vars(args)},
                      open(os.path.join(args.out, "config.json"), "w"), indent=1)
    stats = [None]
    if main_proc:
        stats = [(mean, std, args.keyframes)]
    if ddp:
        dist.broadcast_object_list(stats, src=0)
    mean, std, args.keyframes = stats[0]
    kin = Kinematics(args.keyframes, mean, std, device)

    tok = AutoTokenizer.from_pretrained(args.base)
    tok.padding_side = "right"
    model = WorldModel(args.base, args.keyframes).to(device)
    lora_params = [q for q in model.lm.parameters() if q.requires_grad]
    head_params = [q for m in (model.act_ego, model.act_c, model.head, model.intent) for q in m.parameters()]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr_lora}, {"params": head_params, "lr": args.lr_head}],
                            weight_decay=0.01)
    per_rank = torch.tensor(len(train) // args.batch_states, device=device)
    if ddp:
        dist.all_reduce(per_rank, op=dist.ReduceOp.MIN)                 # equal steps on every rank
    steps_per_epoch = int(per_rank.item())
    total = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(total, 1)))))
    scaler = torch.cuda.amp.GradScaler()
    step, epoch, best = 0, 0, float("inf")
    if args.init_from:
        from peft import load_peft_weights, set_peft_model_state_dict
        set_peft_model_state_dict(model.lm, load_peft_weights(os.path.join(args.init_from, "lora"), device="cpu"))
        heads = torch.load(os.path.join(args.init_from, "heads.pt"), map_location="cpu")
        for name in ("act_ego", "act_c", "head", "intent"):
            getattr(model, name).load_state_dict(heads[name])
    if args.resume:
        from peft import load_peft_weights, set_peft_model_state_dict
        latest = os.path.join(args.out, "latest")
        set_peft_model_state_dict(model.lm, load_peft_weights(os.path.join(latest, "lora"), device="cpu"))
        heads = torch.load(os.path.join(latest, "heads.pt"), map_location="cpu")
        for name in ("act_ego", "act_c", "head", "intent"):
            getattr(model, name).load_state_dict(heads[name])
        st = torch.load(os.path.join(latest, "train_state.pt"), map_location="cpu")
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        step, epoch = st["step"], st["epoch"]
        best = json.load(open(os.path.join(args.out, "best", "info.json")))["val"]["pos"] \
            if os.path.exists(os.path.join(args.out, "best", "info.json")) else float("inf")
    if ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local])
    log = open(os.path.join(args.out, "log.jsonl"), "a") if main_proc else None
    if main_proc:
        print(f"world {world} | train states/rank {len(train)} | val {len(val)} | steps/epoch {steps_per_epoch} | "
              f"total {total} | start step {step}", flush=True)
    t0, tokens, done = time.time(), 0, step
    while step < total:
        skip = step - epoch * steps_per_epoch                           # batches already done in this epoch (resume)
        for k, batch in enumerate(batches(train, args.batch_states, shuffle=True, seed=1000 * epoch + rank)):
            if k >= steps_per_epoch:
                break
            if k < skip:
                continue
            b = collate(batch, tok, device, args.max_len)
            pred, logits = model(b["ids"], b["am"], b["si"], b["a_ego"], b["a_c"])
            loss, part, _ = losses(pred, logits, b, kin)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            tokens += int(b["am"].sum()) * world
            if main_proc and step % 50 == 0:
                rate = tokens / (time.time() - t0)
                eta = (total - step) / max(step - done, 1) * (time.time() - t0) / 3600
                print(f"step {step}/{total} loss {loss.item():.4f} (ctrl {part['ctrl']:.3f} pos {part['pos']:.3f} "
                      f"int {part['int']:.3f}) {rate:.0f} tok/s eta {eta:.1f} h", flush=True)
            if step % args.eval_every == 0 or step == total:
                if main_proc:
                    ev = evaluate(model, val, tok, kin, device, args)
                    info = {"val": ev, "train_loss": loss.item(), "tok_per_s": tokens / (time.time() - t0),
                            "hours": (time.time() - t0) / 3600}
                    log.write(json.dumps({"step": step, **info}) + "\n")
                    log.flush()
                    print("EVAL", step, json.dumps(ev), flush=True)
                    save(model, opt, sched, scaler, step, epoch, os.path.join(args.out, "latest"), info)
                    if ev["pos"] < best:
                        best = ev["pos"]
                        save(model, None, None, None, step, epoch, os.path.join(args.out, "best"), info)
                if ddp:
                    dist.barrier()
            if step >= total:
                break
        epoch += 1
    if main_proc:
        print("done", flush=True)
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

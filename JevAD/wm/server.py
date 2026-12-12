"""
HTTP inference server for the Jev-AD language world model (runs in the world-model environment).

POST /predict {"text": str, "actions": [ego candidates], "c_actions": [C actions or [5] = no C], "c_avail": [...]}
  -> {"K": keyframes, "intent": [5 probabilities over C's action, masked to c_avail] or null,
      "controls": [{"a": a, "c": c, "knots": [K][9][2] (acceleration, steering), ego frame}], "ms": float}
The text is encoded once; the heads run for every (a, c) pair.

    python JevAD/wm/server.py --ckpt checkpoints/wm_chunk_v1/best --gpu 0 --port 8765
"""
import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_wm import SUFFIX, load_world_model  # noqa: E402

STATE = {}


@torch.no_grad()
def predict(req):
    model, tok, kin, dev = STATE["model"], STATE["tok"], STATE["kin"], STATE["device"]
    enc = tok([req["text"] + SUFFIX], return_tensors="pt", truncation=True, max_length=STATE["max_len"]).to(dev)
    with torch.autocast("cuda", dtype=torch.float16):
        h = model.encode(enc["input_ids"], enc["attention_mask"])
    pairs = [(a, c) for a in req["actions"] for c in req["c_actions"]]
    si = torch.zeros(len(pairs), dtype=torch.long, device=dev)
    pred, logits = model.heads(h, si, torch.tensor([p[0] for p in pairs], device=dev),
                               torch.tensor([p[1] for p in pairs], device=dev))
    knots = kin.controls(pred.float()).cpu().numpy()
    intent = None
    if req["c_avail"]:
        mask = torch.full((5,), -1e4, device=dev)
        mask[req["c_avail"]] = 0.0
        intent = torch.softmax(logits[0].float() + mask, -1).cpu().tolist()
    return {"K": int(kin.B.shape[1]), "intent": intent,
            "controls": [{"a": int(a), "c": int(c), "knots": knots[k].round(6).tolist()} for k, (a, c) in enumerate(pairs)]}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        t0 = time.time()
        res = predict(req)
        res["ms"] = (time.time() - t0) * 1000
        body = json.dumps(res).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--max-len", type=int, default=896)
    args = p.parse_args()
    dev = f"cuda:{args.gpu}"
    model, tok, kin, cfg = load_world_model(args.ckpt, args.base, dev)
    STATE.update(model=model, tok=tok, kin=kin, device=dev, max_len=args.max_len)
    print(f"world model {args.ckpt} (K={cfg['keyframes']}) ready on {dev}, port {args.port}", flush=True)
    class Server(HTTPServer):
        request_queue_size = 128                 # many concurrent clients queue here (default backlog: 5)
    Server(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

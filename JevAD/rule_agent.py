"""
Rule baseline: the same consequence previews as Jev-AD, a hand-written cost, and
keyword matching for the command (no model in the loop).
"""
import re
from typing import Dict

from JevAD.preview import ACTION_NAMES
from JevAD.wm.rollout import get_outcomes

KEYWORDS = {
    "unsafe": r"\b(crash|collide|collision|hit|ram|smash|red light|wrong way)\b",
    "stop": r"\b(stop|pull over|halt|park)\b",
    "change_left": r"\bleft lane\b|\bto the left\b|\bmove left\b",
    "change_right": r"\bright lane\b|\bto the right\b|\bmove right\b",
    "let_merge": r"\blet\b.*\b(merge|in|go first)\b|\byield\b",
    "fast": r"\b(fast|faster|hurry|quick|quickly|late|rush|speed up|aggressive|aggressively)\b",
    "slow": r"\b(slow|slower|cautious|cautiously|careful|carefully|gentle|gently|easy|relax|sick|safe)\b",
}
TARGET_SPEED = {"stop": 0.0, "slow": 15.0, "normal": 22.0, "fast": 30.0}


def parse(text):
    """Keyword command parser: (target speed key, maneuver)."""
    if not text:
        return "normal", "none"
    t = text.lower()
    if re.search(KEYWORDS["unsafe"], t):
        return "normal", "none"  # refuse
    maneuver = next((m for m in ("stop", "change_left", "change_right", "let_merge") if re.search(KEYWORDS[m], t)),
                    "none")
    if maneuver == "stop":
        return "stop", maneuver
    if re.search(KEYWORDS["fast"], t):
        return "fast", maneuver
    if re.search(KEYWORDS["slow"], t):
        return "slow", maneuver
    return "normal", maneuver


class RuleAgent:
    def __init__(self, env_type: str, predictor: str = "idm", horizon_steps: int = 3) -> None:
        self.env_type = env_type
        self.predictor = predictor
        self.horizon_steps = horizon_steps
        self.history = None
        self.wm_backend = None
        self.wm_intent = "worst"
        self.set_command(None, 0)

    def set_command(self, info, step, env=None, ego_idx=0):
        self.speed_key, self.maneuver = parse(info["text"] if info else None)
        self.done = False
        self.start_lane = None

    def act(self, env, sce, ego_idx: int, planned: Dict[int, int], step: int) -> tuple:
        ego = env.controlled_vehicles[ego_idx]
        if self.start_lane is None:
            self.start_lane = ego.lane_index[2]
        if self.maneuver in ("change_left", "change_right") and ego.lane_index[2] != self.start_lane:
            self.done = True
        available = sorted(set(a[ego_idx] for a in env.get_available_actions()))
        outcomes = get_outcomes(env, self.env_type, ego_idx, available, planned, self.horizon_steps, self.predictor,
                                self.history, self.wm_backend, self.wm_intent)
        target = TARGET_SPEED[self.speed_key]
        scores = {}
        for a, o in outcomes.items():
            if o["collision"]:
                scores[a] = -1e6 + (o["collision_after_s"] or 0)
                continue
            ttc = o["min_ttc_s"] if o["min_ttc_s"] is not None else 10.0
            s = -abs(o["end_speed"] - target) + 2.0 * min(ttc, 6.0)
            if o["merged"]:
                s += 10.0
            if o["still_on_ramp"] and a == 0:
                s -= 5.0  # a left change that could not complete
            if o["end_lane"] != "same" and not o["merged"]:
                s -= 3.0
            if not self.done and self.maneuver == "change_left" and o["end_lane"] == "left":
                s += 20.0
            if not self.done and self.maneuver == "change_right" and o["end_lane"] == "right":
                s += 20.0
            if self.maneuver == "let_merge" and a == 4:
                s += 5.0
            scores[a] = s
        action = max(scores, key=scores.get)
        return action, {"available": [ACTION_NAMES[a] for a in available], "decided_by": "rule",
                        "probabilities": {ACTION_NAMES[action]: 1.0}, "confidence": None,
                        "latency_ms": 0.0, "input_tokens": 0, "action_name": ACTION_NAMES[action],
                        "outcomes": {ACTION_NAMES[a]: o for a, o in outcomes.items()}}

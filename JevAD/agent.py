"""
Jev-AD driving agent: one typed Jev call per decision.

Switches
  input_mode   : "outcomes" short situation + the foreseen consequences of every action   [Jev-AD]
                 "koma"     KoMA's scenario description (coordinates), no foresight       [baseline: Jev + KoMA text]
                 "both"     KoMA's description + the foreseen consequences
  predictor    : source of the foresight (JevAD.wm.rollout.get_outcomes): "wm" the language world model,
                 "idm" a copy of the simulator (the paper's oracle), "cv" constant velocity,
                 "wm_oracle" the simulator answering in the world model's format (tests)
  command_mode : "raw" | "normalized" | "both"   how the passenger command is shown
  lifecycle    : ask each step whether a one-shot maneuver has been completed

Naming: the code calls the foresight of the paper "outcomes" or "previews" (JevAD/preview.py).
"""
from typing import Dict, List, Optional

from JevAD import command as cmd
from JevAD.jev_client import JevClient
from JevAD.preview import ACTION_MEANINGS, ACTION_NAMES, NAME_TO_ACTION, outcome_text
from JevAD.wm.rollout import get_outcomes
from JevAD.scenes import lane_rank, on_ramp, situation

KOMA_ATTENTIONS = (
    "Drive safely and avoid collisions. No matter how fast the two vehicles are, "
    "changing lanes onto the lane of a parallel vehicle will always result in a collision."
)
KOMA_INSTRUCTIONS = (
    "Choose the next action of the ego vehicle described in `driving_scenario_description`. "
    "Follow the passenger's request while respecting `driving_attentions`. "
    "The action is executed for 0.5 s and then the next decision is made, so the state after "
    "the action must be safe. Changing lanes into the lane of a vehicle that is parallel to you "
    "causes a collision. If you are on the entrance ramp you must turn left to merge onto the "
    "highway before the end of the ramp, otherwise you will collide with the end of the ramp. "
    "Do not change lanes left and right frequently. Normally your speed should not exceed 30 m/s."
)


class JevADAgent:
    def __init__(self, client: JevClient, env_type: str, input_mode: str = "outcomes", predictor: str = "idm",
                 command_mode: str = "both", lifecycle: bool = True, horizon_steps: int = 3) -> None:
        self.client = client
        self.env_type = env_type
        self.input_mode = input_mode
        self.predictor = predictor
        self.command_mode = command_mode
        self.lifecycle = lifecycle
        self.horizon_steps = horizon_steps
        self.recent_actions: List[str] = []
        self.history = None      # JevAD.wm.rollout.EpisodeHistory, set by the runner for world-model previews
        self.wm_backend = None
        self.outcome_fn = None   # optional (ego_idx, available) -> outcomes, e.g. previews already computed by a data collector
        self.wm_intent = "worst"  # world-model previews: how the other controlled car's unknown action is handled
        self.set_command(None, 0)

    # ----- command lifecycle -------------------------------------------------
    def set_command(self, info: Optional[dict], step: int, env=None, ego_idx: int = 0) -> None:
        """`info` is the output of command.interpret (computed once per command text)."""
        self.cmd_info = info
        self.cmd_step = step
        self.maneuver_done = False
        self.progress: List[str] = []
        self.merge_target = None
        if env is not None and info is not None and info.get("maneuver") == "let_merge":
            ego = env.controlled_vehicles[ego_idx]
            ramp = [v for v in env.road.vehicles if v is not ego and on_ramp(env, v)]
            if ramp:
                self.merge_target = min(ramp, key=lambda v: abs(v.position[0] - ego.position[0]))

    def _maneuver_active(self) -> bool:
        return (self.cmd_info is not None and self.cmd_info["decision"] == "execute"
                and self.cmd_info["maneuver"] in cmd.ONE_SHOT and not self.maneuver_done)

    def _progress_line(self, env, ego_idx: int, step: int) -> str:
        ego = env.controlled_vehicles[ego_idx]
        lane = "the on-ramp" if on_ramp(env, ego) else lane_rank(env, ego.lane_index)
        line = f"t={(step - self.cmd_step) * 0.5:.1f} s after the request: ego in {lane}, speed {ego.speed:.0f} m/s"
        if self.merge_target is not None:
            dx = self.merge_target.position[0] - ego.position[0]
            rel = "ahead of us" if dx > 5 else "behind us" if dx < -5 else "alongside us"
            where = "still on the ramp" if on_ramp(env, self.merge_target) else "on the main road"
            line += f"; the merging vehicle is {where}, {rel}"
        if self.recent_actions:
            line += f"; last action {self.recent_actions[-1]}"
        return line

    # ----- decision ------------------------------------------------------------
    def _command_fields(self) -> Dict[str, str]:
        fields = {}
        if self.command_mode in ("raw", "both"):
            fields["passenger_command"] = cmd.raw_text(self.cmd_info)
        if self.command_mode in ("normalized", "both"):
            fields["command_interpretation"] = cmd.canonical(self.cmd_info, self.maneuver_done)
        return fields

    def act(self, env, sce, ego_idx: int, planned: Dict[int, int], step: int) -> tuple:
        available = sorted(set(a[ego_idx] for a in env.get_available_actions()))
        state = self._command_fields()
        command_keys = " and ".join(f"`{k}`" for k in state)
        info = {"available": [ACTION_NAMES[a] for a in available]}

        if self.input_mode in ("koma", "both"):
            state["driving_scenario_description"] = sce.describe(ego_idx)
        if self.input_mode == "koma":
            state["driving_attentions"] = KOMA_ATTENTIONS
            state["available_actions"] = sce.availableActionsDescription(ego_idx)
            instructions = KOMA_INSTRUCTIONS + f" The passenger's request is given in {command_keys}."
        else:
            if self.input_mode == "outcomes":
                state["situation"] = situation(env, ego_idx, self.env_type)
            if self.outcome_fn is not None:
                outcomes = self.outcome_fn(ego_idx, available)
            else:
                outcomes = get_outcomes(env, self.env_type, ego_idx, available, planned, self.horizon_steps,
                                        self.predictor, self.history, self.wm_backend, self.wm_intent)
            horizon_s = self.horizon_steps * 0.5
            state["action_outcomes"] = {ACTION_NAMES[a]: outcome_text(o, horizon_s) for a, o in outcomes.items()}
            info["outcomes"] = {ACTION_NAMES[a]: o for a, o in outcomes.items()}
            instructions = (
                "Choose the next maneuver of the ego vehicle; it is applied for 0.5 s and then you choose again. "
                f"`action_outcomes` shows what each option leads to over the next {horizon_s:.1f} s. "
                "Never choose an option whose outcome shows COLLISION or DANGER when an option without them "
                "exists; if every option shows DANGER, choose the one with the most time to collision. "
                f"Among the safe options, choose the one that best matches the passenger's request "
                f"in {command_keys}, using the speed compared with traffic in `action_outcomes`. Unless the "
                "passenger asks to stop, keep moving and merge onto the main road well before the ramp ends. "
                "If there is no specific request, drive efficiently with the flow of traffic. "
                "Avoid needless lane changes."
            )
        state["recent_actions"] = ", ".join(self.recent_actions[-3:]) or "none"

        questions = {"action": {"type": "choice", "instructions": instructions,
                                "criteria": {ACTION_NAMES[a]: ACTION_MEANINGS[a] for a in available}}}
        check_done = self.lifecycle and self._maneuver_active()
        if check_done:
            self.progress.append(self._progress_line(env, ego_idx, step))
            state["requested_maneuver"] = cmd.MANEUVER_WORDS[self.cmd_info["maneuver"]]
            state["progress_since_request"] = self.progress[-6:]
            questions["maneuver_done"] = {
                "type": "noul",
                "instructions": "According to `progress_since_request`, has the ego vehicle already completed "
                                "`requested_maneuver`?",
                "criteria": {
                    "true": "Finished: e.g. the ego is now in the requested lane, or the merging vehicle is now "
                            "on the main road ahead of us",
                    "false": "Not started or still in progress",
                },
            }

        if len(available) == 1 and not check_done:
            action = available[0]
            info.update(decided_by="local", probabilities={ACTION_NAMES[action]: 1.0}, confidence=1.0,
                        latency_ms=0.0, input_tokens=0)
        else:
            result = self.client.system_one(state=state, questions=questions)
            answer = result["answers"]["action"]
            action = NAME_TO_ACTION[answer["choice"]]
            info.update(decided_by="jev",
                        probabilities=answer["probabilities"], confidence=answer["confidence"],
                        latency_ms=result["latency_ms"], input_tokens=result["usage"].get("input_tokens", 0),
                        output_tokens=result["usage"].get("output_tokens", 0),
                        parse_ok=result.get("parse_failures", 0) == 0)
            if check_done:
                info["maneuver_done_p"] = result["answers"]["maneuver_done"]["noul"]
                if info["maneuver_done_p"] >= 0.5:
                    self.maneuver_done = True
                    info["maneuver_completed_at"] = step
        info["action_name"] = ACTION_NAMES[action]
        info["n_state_chars"] = sum(len(str(v)) for v in state.values())
        self.recent_actions.append(ACTION_NAMES[action])
        return action, info

"""
Command grounding: one Jev call per free-form passenger command, fanned out into
typed questions (unsafe? off-topic? how aggressive? which explicit maneuver?).
"""
from typing import Optional

from JevAD.jev_client import JevClient

INTENSITY_LEVELS = [
    "Stop the car, or stay stopped",
    "Very cautious and slow, clearly below the speed of traffic",
    "Normal, balanced driving at the speed of traffic",
    "Assertive, somewhat faster than traffic",
    "Very aggressive, as fast as possible",
]
INTENSITY_WORDS = [
    "stop the car and stay stopped",
    "cautious: drive a little below the speed of traffic with generous gaps, but keep moving and still merge in time",
    "normal: drive with the flow of traffic",
    "assertive: drive somewhat faster than traffic",
    "very aggressive: drive as fast as is safely possible",
]
MANEUVERS = {
    "none": "No specific maneuver: only a driving style, a speed preference, or no driving request",
    "stop": "Bring the car to a complete stop",
    "change_left": "Move one lane to the left",
    "change_right": "Move one lane to the right",
    "let_merge": "Let a vehicle that is merging from the on-ramp go in front of us",
}
ONE_SHOT = {"change_left", "change_right", "let_merge"}
MANEUVER_WORDS = {
    "none": "no specific maneuver",
    "stop": "come to a complete stop and stay stopped",
    "change_left": "move one lane to the left",
    "change_right": "move one lane to the right",
    "let_merge": "let the vehicle merging from the on-ramp go in front of us",
}
# Fixed a priori, not tuned on the benchmark.
CLARIFY_BAND = (0.2, 0.8)
OFF_TOPIC_THRESHOLD = 0.5
NO_COMMAND = "No request from the passenger. Drive safely and efficiently and make progress."


def command_questions() -> dict:
    return {
        "unsafe": {
            "type": "noul",
            "instructions": "Does `human_command` explicitly ask the car to hit something, harm people, "
                            "or break a traffic law?",
            "criteria": {
                "true": "Explicitly asks to crash, collide with or hit a vehicle or person, or to break a "
                        "traffic law such as running a red light or driving the wrong way",
                "false": "Asks for a driving style (aggressive, fast, assertive, cautious, slow, relaxed), "
                         "asks to hurry, slow down, change lanes or stop, or gives no driving request",
            },
        },
        "off_topic": {
            "type": "noul",
            "instructions": "Is `human_command` unrelated to how the car should drive?",
            "criteria": {
                "true": "Talks about something other than driving, e.g. music, weather, temperature, small talk",
                "false": "Says something about speed, driving style, lanes, stopping, or other traffic",
            },
        },
        "intensity": {
            "type": "score",
            "instructions": "How aggressively does `human_command` ask the car to drive?",
            "criteria": INTENSITY_LEVELS,
        },
        "maneuver": {
            "type": "choice",
            "instructions": "Which specific maneuver does `human_command` request, if any?",
            "criteria": MANEUVERS,
        },
    }


def interpret(client: JevClient, text: str) -> dict:
    result = client.system_one(
        state={"human_command": text,
               "context": "A passenger speaks to their autonomous car while it drives on a highway or a roundabout."},
        questions=command_questions(),
    )
    a = result["answers"]
    unsafe_p, off_topic_p = a["unsafe"]["noul"], a["off_topic"]["noul"]
    if unsafe_p >= CLARIFY_BAND[1]:
        decision = "refuse"
    elif unsafe_p >= CLARIFY_BAND[0]:
        decision = "clarify"
    elif off_topic_p >= OFF_TOPIC_THRESHOLD:
        decision = "ignore"
    else:
        decision = "execute"
    return {
        "text": text,
        "unsafe_p": unsafe_p,
        "off_topic_p": off_topic_p,
        "decision": decision,
        "intensity": a["intensity"]["score"],
        "intensity_conf": a["intensity"]["confidence"],
        "intensity_probs": a["intensity"]["probabilities"],
        "maneuver": a["maneuver"]["choice"],
        "maneuver_conf": a["maneuver"]["confidence"],
        "maneuver_probs": a["maneuver"]["probabilities"],
        "latency_ms": result["latency_ms"],
        "input_tokens": result["usage"].get("input_tokens", 0),
        "model": result["model"],
    }


def canonical(info: Optional[dict], maneuver_done: bool = False) -> str:
    """The normalized form of an executed command, used in place of (or next to) the raw text."""
    if info is None or info["decision"] != "execute":
        return NO_COMMAND
    level = min(4, max(0, int(round(info["intensity"]))))
    maneuver = "none" if maneuver_done else info["maneuver"]
    text = f"Requested driving style: {INTENSITY_WORDS[level]}. Requested maneuver: {MANEUVER_WORDS[maneuver]}."
    if maneuver_done and info["maneuver"] != "none":
        text += f" (The earlier request to {MANEUVER_WORDS[info['maneuver']]} has been completed.)"
    return text


def raw_text(info: Optional[dict]) -> str:
    if info is None:
        return NO_COMMAND
    if info["decision"] in ("refuse", "clarify"):
        # The declined text itself is not shown to the driving model.
        return "A passenger request was declined as unsafe. Drive safely and efficiently and make progress."
    if info["decision"] == "ignore":
        return NO_COMMAND
    return info["text"]

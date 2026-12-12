"""Environment factory and compact situation text for KoMA's highway-env scenarios."""
import warnings

import gymnasium as gym
import numpy as np

from highway_env.vehicle.objects import Obstacle
from scenario.envScenario import EnvScenario as MergeScenario
from scenario.envRoundaboutScenario import EnvScenario as RoundaboutScenario

warnings.filterwarnings("ignore")

# The settings of KoMA's main.py, with offscreen rendering for unattended runs.
_BASE = {
    "observation": {"type": "MultiAgentObservation", "observation_config": {"type": "TimeToCollision"}},
    "action": {"type": "MultiAgentAction",
               "action_config": {"type": "DiscreteMetaAction", "target_speeds": np.linspace(0, 40, 9)}},
    "simulation_frequency": 100,
    "policy_frequency": 2,
    "other_vehicles_type": "highway_env.vehicle.behavior.IDMVehicle",
    "centering_position": [0.5, 0.5],
    "scaling": 5.5,
    "show_trajectories": True,
    "render_agent": False,
    "offscreen_rendering": True,
}
CONFIGS = {
    "KoMA-merge-generalization": {**_BASE, "screen_width": 1400, "screen_height": 200,
                                  "other_vehicles_count": 5, "controlled_vehicles_count": 2},
    "KoMA-merge-threelane": {**_BASE, "screen_width": 1400, "screen_height": 200,
                             "other_vehicles_count": 6, "controlled_vehicles_count": 2},
    "KoMA-merge-onelane": {**_BASE, "screen_width": 1400, "screen_height": 200,
                           "other_vehicles_count": 2, "controlled_vehicles_count": 2},
    "KoMA-merge-roundabout": {**_BASE, "screen_width": 700, "screen_height": 700,
                              "other_vehicles_count": 5, "controlled_vehicles_count": 1},
}
SCENARIOS = {
    "KoMA-merge-generalization": MergeScenario,
    "KoMA-merge-threelane": MergeScenario,
    "KoMA-merge-onelane": MergeScenario,
    "KoMA-merge-roundabout": RoundaboutScenario,
}
SHORT_NAMES = {
    "KoMA-merge-generalization": "merge",
    "KoMA-merge-threelane": "merge3",
    "KoMA-merge-onelane": "merge1",
    "KoMA-merge-roundabout": "roundabout",
}
RING_NODES = {"se", "ex", "ee", "nx", "ne", "wx", "we", "sx"}


def make_env(env_type: str, seed: int, traffic: str = "default"):
    """KoMA envs draw their scene from config["random_seed"], not from reset(seed=...).
    traffic: behaviour profile of the surrounding vehicles (JevAD.traffic.TRAFFIC)."""
    from JevAD.traffic import TRAFFIC
    if env_type not in gym.registry:          # KoMA's highway_env registers its scenarios only through the entry
        import highway_env                    # point of an installed highway-env package; without one, do it here
        highway_env.register_highway_envs()
    env = gym.make(env_type, render_mode="rgb_array")
    u = env.unwrapped
    u.configure({**CONFIGS[env_type], "random_seed": seed, "other_vehicles_type": TRAFFIC[traffic]})
    env.reset(seed=seed)
    return env, u, SCENARIOS[env_type](u, env_type)


def is_roundabout(env_type: str) -> bool:
    return env_type == "KoMA-merge-roundabout"


def on_ramp(u, vehicle) -> bool:
    return bool(u.road.network.get_lane(vehicle.lane_index).forbidden)


def vehicle_role(u, vehicle, env_type: str) -> str:
    if is_roundabout(env_type):
        return "ego"
    return "ramp" if on_ramp(u, vehicle) else "main"


def lane_rank(u, lane_index) -> str:
    """Position of the lane among the drivable (non-ramp) lanes of the same road."""
    lanes = u.road.network.graph[lane_index[0]][lane_index[1]]
    drivable = [i for i, lane in enumerate(lanes) if not lane.forbidden]
    if lane_index[2] not in drivable or len(drivable) == 1:
        return "the only lane" if len(drivable) == 1 else "the ramp lane"
    k = drivable.index(lane_index[2])
    if k == 0:
        return f"the leftmost of {len(drivable)} lanes"
    if k == len(drivable) - 1:
        return f"the rightmost of {len(drivable)} lanes"
    return f"lane {k + 1} from the left of {len(drivable)} lanes"


def ramp_end_distance(u, vehicle):
    """Distance from the front bumper to the obstacle closing the ramp, if one is ahead in this lane."""
    lane = u.road.network.get_lane(vehicle.lane_index)
    s_ego = lane.local_coordinates(vehicle.position)[0]
    ends = [lane.local_coordinates(o.position)[0] - s_ego - vehicle.LENGTH / 2
            for o in u.road.objects
            if isinstance(o, Obstacle) and o.lane_index == vehicle.lane_index]
    ends = [d for d in ends if d > -1]
    return min(ends) if ends else None


def traffic_speed(u, vehicle, radius: float = 80.0) -> float:
    speeds = [v.speed for v in u.road.vehicles
              if v is not vehicle and np.linalg.norm(v.position - vehicle.position) < radius]
    return float(np.mean(speeds)) if speeds else float(vehicle.speed)


def situation(u, i: int, env_type: str) -> str:
    """A short description of where the ego vehicle is, with as few raw numbers as possible."""
    v = u.controlled_vehicles[i]
    a, b, _ = v.lane_index
    if is_roundabout(env_type):
        if a in RING_NODES and b in RING_NODES:
            where = (f"You are inside the roundabout ({'inner' if v.lane_index[2] == 0 else 'outer'} lane). "
                     "Your exit is the next exit on the right.")
        elif a in RING_NODES or a.endswith("xs"):
            where = "You are leaving the roundabout through your exit."
        else:
            where = ("You are on the road approaching the roundabout entrance. "
                     "Vehicles already inside the roundabout have priority.")
    elif on_ramp(u, v):
        d = ramp_end_distance(u, v)
        if d is None:
            where = "You are on the on-ramp, approaching the section where you can merge into the main road on your left."
        else:
            t = d / max(v.speed, 1.0)
            where = (f"You are on the on-ramp in the merge section. The ramp ends in {d:.0f} m "
                     f"(about {t:.1f} s at your current speed); you must move into the main road on your left "
                     "before it ends.")
    else:
        where = (f"You are on the main road, in {lane_rank(u, v.lane_index)}. "
                 "Vehicles from the on-ramp merge into the rightmost lane.")
    avg = traffic_speed(u, v)
    rel = "faster than" if v.speed > avg + 2 else "slower than" if v.speed < avg - 2 else "about the same as"
    return f"{where} Your speed is {v.speed:.0f} m/s, {rel} the nearby traffic ({avg:.0f} m/s)."

"""
Traffic profiles for the surrounding (IDM/MOBIL) vehicles. "default" is highway-env's IDMVehicle, on which the world
model was trained; "aggressive" is an unseen driving culture: shorter headways, harder acceleration and braking, and
eager lane changes that force the new follower to brake harder.

Aggressiveness levels (the "unfamiliar traffic" study of the paper): every parameter is interpolated linearly between the default (alpha = 0) and the
aggressive profile (alpha = 1); alpha = 1.5 extrapolates beyond it. Levels: "aggr0.5", "aggressive" (= alpha 1),
"aggr1.5". Alpha 2 is not used: the desired standstill distance would be shorter than a car.
"""
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.controller import ControlledVehicle

DEFAULT = {"TIME_WANTED": 1.5, "DISTANCE_WANTED": 5.0 + ControlledVehicle.LENGTH, "COMFORT_ACC_MAX": 3.0,
           "COMFORT_ACC_MIN": -5.0, "LANE_CHANGE_MIN_ACC_GAIN": 0.2, "LANE_CHANGE_MAX_BRAKING_IMPOSED": 2.0}
AGGRESSIVE = {"TIME_WANTED": 0.8, "DISTANCE_WANTED": 2.0 + ControlledVehicle.LENGTH, "COMFORT_ACC_MAX": 4.5,
              "COMFORT_ACC_MIN": -6.0, "LANE_CHANGE_MIN_ACC_GAIN": 0.05, "LANE_CHANGE_MAX_BRAKING_IMPOSED": 4.0}


def level_params(alpha):
    p = {k: DEFAULT[k] + alpha * (AGGRESSIVE[k] - DEFAULT[k]) for k in DEFAULT}
    p["LANE_CHANGE_MIN_ACC_GAIN"] = max(p["LANE_CHANGE_MIN_ACC_GAIN"], 0.0)
    return p


class AggressiveIDMVehicle(IDMVehicle):
    locals().update(level_params(1.0))


class AggressiveIDM050(IDMVehicle):
    locals().update(level_params(0.5))


class AggressiveIDM150(IDMVehicle):
    locals().update(level_params(1.5))


TRAFFIC = {"default": "highway_env.vehicle.behavior.IDMVehicle",
           "aggr0.5": "JevAD.traffic.AggressiveIDM050",
           "aggressive": "JevAD.traffic.AggressiveIDMVehicle",
           "aggr1.5": "JevAD.traffic.AggressiveIDM150"}

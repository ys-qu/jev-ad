<div align="center">

# Jev with Foresight

### Safe Language-Guided Autonomous Driving via a Language World Model

Yansong Qu, Jiancong Chen, Samuel Labi<br>
Lyles School of Civil and Construction Engineering, Purdue University

[![arXiv](https://img.shields.io/badge/arXiv-2611.05448-b31b1b.svg)](https://arxiv.org/abs/2611.05448)
[![Project page](https://img.shields.io/badge/Project-page-1f6fd1.svg)](https://ys-qu.github.io/jev-ad-website/)
[![Video](https://img.shields.io/badge/Video-1_min_33_s-2da44e.svg)](https://ys-qu.github.io/jev-ad-website/#video)

</div>

> [!NOTE]
> The code will be released in this repository.

<p align="center"><a href="https://ys-qu.github.io/jev-ad-website/#video"><img src="assets/video.png" width="800" alt="Video frame: the world model's foresight for each candidate action and Jev's decision under a hurry command. Click to watch the video on the project page."></a></p>

<p align="center"><em>Closed-loop episodes from the experiments, in simulated highway merging and in replayed NGSIM traffic (1 min 33 s). Click the image to watch the video on the project page.</em></p>

<table>
  <tr>
    <td align="center" valign="top" width="25%"><b>26.0% → 2.4%</b><br><sub>Collision rate in simulated highway merging: the same decision model without and with foresight (500 car-episodes)</sub></td>
    <td align="center" valign="top" width="25%"><b>48.2% → 2.8%</b><br><sub>Collision rate in replayed real-world NGSIM traffic (500 episodes)</sub></td>
    <td align="center" valign="top" width="25%"><b>93%</b><br><sub>of free-form command trials achieve the passenger's intent, including negated requests and requests in Chinese</sub></td>
    <td align="center" valign="top" width="25%"><b>0.25 s</b><br><sub>per decision including foresight, well within the 0.5 s decision period</sub></td>
  </tr>
</table>

## Abstract

Large language models understand passengers' driving commands, but as driving agents they reason in generated text
for seconds and must infer the consequences of each action implicitly from the scene. We present Jev-AD, which pairs
Jev, a typed decision model that answers predefined questions with probabilities instead of generating text, with a
language world model that predicts for every candidate action how nearby vehicles move over the next two seconds. Code
turns these predictions into foreseen consequences, which Jev compares instead of inferring them from coordinates. In
simulated highway merging (500 car-episodes), this foresight lowers the same decision model's collision rate from
26.0% to 2.4% at 0.25 seconds per decision, and Jev-AD achieves the passenger's intent in 93% of free-form command
trials. In 500 replayed real-world NGSIM episodes, foresight lowers the collision rate from 48.2% to 2.8%, and the
world model, learned from this traffic, foresees 93% of dangerous actions.

## Why foresight?

An LLM driving agent reads the scene as positions and speeds, and has to work out for itself what each action will
lead to. In dense traffic this can fail.

<p align="center"><img src="assets/paradigm.png" width="100%" alt="Three panels of the same NGSIM case on I-80: an LLM-based agent turns left and collides, a world-model-based agent stays in its lane, and Jev-AD waits 1.5 s and then moves left safely."></p>

*A real NGSIM case on I-80: the passenger asks to move to the left lane while a car approaches in that lane at
18 m/s. (a) An LLM-based agent, here Jev with KoMA's scene text, turns left at once and collides 0.95 s later. (b) A
world-model-based agent stays safe but cannot take the request. (c) Jev-AD's world model answers "COLLISION within
1.5 s" for turning left, so Jev-AD waits 1.5 s and then moves left.*

## How Jev-AD works

[Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) is a typed decision model: each question fixes
the type of its answer (a choice among named options, a score on a scale, or yes/no), and the model returns a
probability for every possible answer instead of generating text, in about 0.13 s per call.

1. **Command grounding, once per command.** Jev answers four typed questions about the passenger's words: is the
   request unsafe, is it off-topic, how aggressive is it, and which maneuver does it ask for. Unsafe requests are
   refused.
2. **Foresight, every 0.5 s.** A small language world model reads the last 2 s as text and predicts, for each
   candidate action, how up to nine nearby vehicles move over the next 2 s, including how they react to the AV. Code
   turns the trajectories into consequences stated in words: whether and when the AV would collide, the minimum time
   to collision, and its final lane and speed.
3. **Decision, every 0.5 s.** One Jev call reads the command and the foreseen consequences and chooses the safe
   action that best matches the passenger's request.

<p align="center"><img src="assets/framework.png" width="100%" alt="Framework diagram: (a) command grounding with four typed questions, (b) the language world model predicting each candidate action's outcome, (c) one Jev call choosing the action."></p>

*Jev-AD on an example scene (inputs and outputs abbreviated). (a) Jev grounds the command once with four typed
questions. (b) The language world model predicts, for each candidate action, the controls of up to nine vehicles over
2 s; a bicycle model integrates them into trajectories, and code turns these into consequences. (c) One Jev call
chooses Idle under a hurry command, because turning left is foreseen to collide and accelerating to leave 0.8 s to
the ramp end.*

## Results

Foresight is what removes most collisions. With the same decision model and the same command grounding, KoMA's scene
text leads to collisions in 26.0% of the car-episodes and foresight from the language world model to 2.4%. Even
foresight from constant-velocity prediction lowers the rate to 2.8%, so the gain comes from the foresight itself. The
world model makes the foresight more accurate: it raises fewer false alarms, and because it foresees that the car
behind brakes, the car stops promptly when the passenger asks.

| What the decision model (Jev) reads | Simulated highway merging | Replayed NGSIM traffic |
|:--|:--:|:--:|
| KoMA's scene text, no foresight | 26.0% | 48.2% |
| Foresight from constant-velocity prediction | 2.8% | 1.8% |
| Foresight from the language world model (Jev-AD) | 2.4% | 2.8% |
| Foresight from an oracle that copies the simulator | 2.0% | 0.0% |

*Collision rates in 500 car-episodes per setting. The oracle knows how the other drivers react, which a real vehicle
cannot; it serves as a reference.*

<p align="center"><img src="assets/speed_safety.png" width="640" alt="Scatter plot of time per decision against collision rate on the merge scenario; Jev-AD has few collisions at about 0.25 s per decision."></p>

*Speed and collisions. Time per decision and collision rate on the merge scenario. Only Jev-AD both collides rarely
and decides well within the 0.5 s decision period.*

<p align="center"><img src="assets/commands.png" width="640" alt="Line chart of mean speed under seven graded commands, rising from stop to drive as fast as you possibly can."></p>

*Graded commands. Mean speed under seven commands, from "Stop the car" to "Drive as fast as you possibly can" (merge,
30 car-episodes each; bars: 95% bootstrap confidence intervals).*

## Replayed real-world traffic (NGSIM)

We replay recorded freeway traffic from NGSIM (US-101 and I-80). One recorded vehicle becomes the AV; every other
vehicle follows its recording until the AV, or a vehicle that already reacts, is directly ahead of it and too close,
and from then on IDM drives it. On average, 97% of the vehicles around the AV follow their recordings at a decision.
The world model is trained on this traffic and foresees 93% of the dangerous actions, with false alarms for 10% of the
safe ones.

<p align="center"><img src="assets/replayed_traffic.png" width="640" alt="Top: Jev-AD's path and the recorded driver's path drawn on an aerial photo of I-80. Bottom: time-space diagram of recorded trajectories coloured by speed, showing stop-and-go waves."></p>

*One test on I-80 in stop-and-go traffic. (a) Jev-AD's path (blue) and the path of the driver recorded in the AV's
place (dashed), drawn on an aerial photo of the site; the photo comes from a separate survey, so its cars are not part
of the test. (b) Recorded trajectories in the AV's starting lane, colored by speed; the box marks the part shown in
(a).*

<p align="center"><img src="assets/wm_ngsim.png" width="520" alt="Three NGSIM test states in which the world model's predicted trajectories (dashed) closely follow the replayed trajectories (solid) over 2 s."></p>

*What the world model foresees. Predictions for every tracked vehicle in three typical NGSIM test states: replay
(solid) and prediction (dashed) over 2 s, with positions after 1 s (dots) and 2 s (boxes).*

All results come from simulation and from replayed recorded traffic; no test was run on a vehicle. The paper lists
the limitations.

## Citation

```bibtex
@article{qu2026jevforesight,
  title   = {Jev with Foresight: Safe Language-Guided Autonomous
             Driving via a Language World Model},
  author  = {Qu, Yansong and Chen, Jiancong and Labi, Samuel},
  journal = {arXiv preprint arXiv:2611.05448},
  year    = {2026}
}
```

## Acknowledgments

The simulated experiments use the driving scenarios of [KoMA](https://github.com/jkmhhh/KoMA_Code) in
[highway-env](https://github.com/Farama-Foundation/HighwayEnv). The replayed traffic comes from the
[NGSIM](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj)
trajectories of the U.S. Department of Transportation, and the replay follows
[Driving-IRL-NGSIM](https://github.com/MCZhi/Driving-IRL-NGSIM). The world model starts from
[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).

The figures use icons from [Flaticon](https://www.flaticon.com) by Prosymbols Premium, Freepik, Good Ware,
sonnycandra and MetamorphLab, and the Qwen logo from [LobeHub Icons](https://github.com/lobehub/lobe-icons).

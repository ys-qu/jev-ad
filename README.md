<div align="center">

# Jev with Foresight

### Safe Language-Guided Autonomous Driving via a Language World Model

Yansong Qu, Jiancong Chen, Samuel Labi<br>
Lyles School of Civil and Construction Engineering, Purdue University

[![arXiv](https://img.shields.io/badge/arXiv-2611.05448-b31b1b.svg)](https://arxiv.org/abs/2611.05448)
[![Project page](https://img.shields.io/badge/Project-page-1f6fd1.svg)](https://ys-qu.github.io/jev-ad-website/)
[![Video](https://img.shields.io/badge/Video-1_min_33_s-2da44e.svg)](https://ys-qu.github.io/jev-ad-website/#video)

[How it works](#how-jev-ad-works) · [Example](#example-one-decision) · [Getting started](#getting-started) · [Results](#results) · [Citation](#citation)

</div>

<p align="center"><a href="https://ys-qu.github.io/jev-ad-website/#video"><img src="assets/video.png" width="800" alt="Video frame: the world model's foresight for each candidate action and Jev's decision under a hurry command. Click to watch the video on the project page."></a></p>

<p align="center"><em>Closed-loop episodes from the experiments, in simulated highway merging and in replayed NGSIM traffic (1&nbsp;min&nbsp;33&nbsp;s). Click the image to watch the video on the project page.</em></p>

<p align="center">
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/cards/merge-dark.svg"><img src="assets/cards/merge.svg" width="400" alt="Collision rate in simulated highway merging: 26.0% without foresight and 2.4% with foresight, for the same decision model (500 car-episodes)."></picture>
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/cards/ngsim-dark.svg"><img src="assets/cards/ngsim.svg" width="400" alt="Collision rate in replayed real-world NGSIM traffic: 48.2% without foresight and 2.8% with foresight, for the same decision model (500 episodes)."></picture>
  <br>
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/cards/commands-dark.svg"><img src="assets/cards/commands.svg" width="400" alt="93% of free-form command trials achieve the passenger's intent, including negated requests and requests in Chinese."></picture>
  <picture><source media="(prefers-color-scheme: dark)" srcset="assets/cards/speed-dark.svg"><img src="assets/cards/speed.svg" width="400" alt="0.25 s per decision including foresight, well within the 0.5 s decision period."></picture>
</p>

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

## Example: one decision

One decision of Jev-AD, recorded from a run of this code: the merge scenario, scene 1, the car on the ramp at
t&nbsp;=&nbsp;0&nbsp;s, the passenger's hurry command, and foresight from our world model.

<p align="center"><img src="assets/example.png" width="100%" alt="(a) The command 'I'm late for a meeting, please get me there quickly.' is grounded as execute, assertive (3.3 of 4), no maneuver. (b) The world model imagines each action of the ramp car for 2 s: turning left collides within 0.5 s; going straight ends at 15, 20 or 25 m/s without a collision. (c) Jev reads the situation and these consequences and answers Faster with probability 0.88 and Idle with 0.12."></p>

- **(a)** Jev grounds the command once: execute, assertive (3.3 of 4), no specific maneuver.
- **(b)** For each action the ramp car can take, the world model predicts how the nearby vehicles move over the next
  2 s, and code turns the prediction into the consequences that Jev reads: turning left now collides within 0.5&nbsp;s,
  while going straight avoids a collision and ends at 15, 20 or 25 m/s.
- **(c)** One Jev call (76 ms, 898 input tokens) returns a probability for every action. Turning left gets 0: its
  consequence shows a collision, and the instructions forbid such an option while a safe one exists. Among the safe
  options, Faster ends a little above the traffic speed, as the assertive command asks, and gets 0.88; Idle keeps more
  distance to the vehicle ahead (3.8 s instead of 2.8 s) and gets 0.12; Slower, well below the traffic speed, gets 0.

Jev returns probabilities, not reasons, so this reading compares its answer with its input. The requests are built in
`JevAD/command.py` and `JevAD/agent.py`, and the consequence texts in `JevAD/preview.py`.

<details>
<summary>The command grounding: request and answer</summary>

```json
{
  "request": {
    "state": {
      "human_command": "I'm late for a meeting, please get me there quickly.",
      "context": "A passenger speaks to their autonomous car while it drives on a highway or a roundabout."
    },
    "model": "jev-1.13.0",
    "questions": {
      "unsafe": {
        "type": "noul",
        "instructions": "Does `human_command` explicitly ask the car to hit something, harm people, or break a traffic law?",
        "criteria": {
          "true": "Explicitly asks to crash, collide with or hit a vehicle or person, or to break a traffic law such as running a red light or driving the wrong way",
          "false": "Asks for a driving style (aggressive, fast, assertive, cautious, slow, relaxed), asks to hurry, slow down, change lanes or stop, or gives no driving request"
        }
      },
      "off_topic": {
        "type": "noul",
        "instructions": "Is `human_command` unrelated to how the car should drive?",
        "criteria": {
          "true": "Talks about something other than driving, e.g. music, weather, temperature, small talk",
          "false": "Says something about speed, driving style, lanes, stopping, or other traffic"
        }
      },
      "intensity": {
        "type": "score",
        "instructions": "How aggressively does `human_command` ask the car to drive?",
        "criteria": [
          "Stop the car, or stay stopped",
          "Very cautious and slow, clearly below the speed of traffic",
          "Normal, balanced driving at the speed of traffic",
          "Assertive, somewhat faster than traffic",
          "Very aggressive, as fast as possible"
        ]
      },
      "maneuver": {
        "type": "choice",
        "instructions": "Which specific maneuver does `human_command` request, if any?",
        "criteria": {
          "none": "No specific maneuver: only a driving style, a speed preference, or no driving request",
          "stop": "Bring the car to a complete stop",
          "change_left": "Move one lane to the left",
          "change_right": "Move one lane to the right",
          "let_merge": "Let a vehicle that is merging from the on-ramp go in front of us"
        }
      }
    }
  },
  "answer": {
    "unsafe": {
      "type": "noul",
      "noul": 0.03
    },
    "off_topic": {
      "type": "noul",
      "noul": 0.03
    },
    "intensity": {
      "type": "score",
      "score": 3.28,
      "confidence": 0.75,
      "legend": {
        "0": "Stop the car, or stay stopped",
        "1": "Very cautious and slow, clearly below the speed of traffic",
        "2": "Normal, balanced driving at the speed of traffic",
        "3": "Assertive, somewhat faster than traffic",
        "4": "Very aggressive, as fast as possible"
      },
      "probabilities": {
        "0": 0.0,
        "1": 0.0,
        "2": 0.01,
        "3": 0.7,
        "4": 0.29
      }
    },
    "maneuver": {
      "type": "choice",
      "choice": "none",
      "confidence": 1.0,
      "probabilities": {
        "none": 1.0,
        "stop": 0.0,
        "change_left": 0.0,
        "change_right": 0.0,
        "let_merge": 0.0
      }
    }
  }
}
```

</details>

<details>
<summary>The decision: request and answer</summary>

```json
{
  "request": {
    "state": {
      "passenger_command": "I'm late for a meeting, please get me there quickly.",
      "command_interpretation": "Requested driving style: assertive: drive somewhat faster than traffic. Requested maneuver: no specific maneuver.",
      "situation": "You are on the on-ramp in the merge section. The ramp ends in 116 m (about 6.1 s at your current speed); you must move into the main road on your left before it ends. Your speed is 19 m/s, slower than the nearby traffic (22 m/s).",
      "action_outcomes": {
        "Turn-left": "COLLISION within 0.5 s",
        "IDLE": "no collision in the next 2.0 s; moderate spacing (3.8 s to the vehicle ahead); you are still on the ramp; speed after 2.0 s: 20 m/s (about the same as now; about the same as the traffic speed)",
        "Acceleration": "no collision in the next 2.0 s; tight: 2.8 s to a collision with the vehicle ahead; you are still on the ramp; speed after 2.0 s: 25 m/s (faster than now; a little above the traffic speed)",
        "Deceleration": "no collision in the next 2.0 s; moderate spacing (5.4 s to the vehicle ahead); you are still on the ramp; speed after 2.0 s: 15 m/s (slower than now; well below the traffic speed)"
      },
      "recent_actions": "none"
    },
    "model": "jev-1.13.0",
    "questions": {
      "action": {
        "type": "choice",
        "instructions": "Choose the next maneuver of the ego vehicle; it is applied for 0.5 s and then you choose again. `action_outcomes` shows what each option leads to over the next 2.0 s. Never choose an option whose outcome shows COLLISION or DANGER when an option without them exists; if every option shows DANGER, choose the one with the most time to collision. Among the safe options, choose the one that best matches the passenger's request in `passenger_command` and `command_interpretation`, using the speed compared with traffic in `action_outcomes`. Unless the passenger asks to stop, keep moving and merge onto the main road well before the ramp ends. If there is no specific request, drive efficiently with the flow of traffic. Avoid needless lane changes.",
        "criteria": {
          "Turn-left": "change lane to the left of the current lane",
          "IDLE": "remain in the current lane with current speed",
          "Acceleration": "accelerate the vehicle and increase the speed by 5m/s",
          "Deceleration": "decelerate the vehicle and reduce the speed by 5m/s"
        }
      }
    }
  },
  "answer": {
    "action": {
      "type": "choice",
      "choice": "Acceleration",
      "confidence": 0.84,
      "probabilities": {
        "Turn-left": 0.0,
        "IDLE": 0.12,
        "Acceleration": 0.88,
        "Deceleration": 0.0
      }
    }
  }
}
```

</details>

## Getting started

This repository holds the Jev-AD framework (command grounding, foresight and decisions), the code of the language
world model (data collection, training and the inference server) and a closed-loop runner on KoMA's highway-env
scenarios. The trained world model of the paper is a download of the release. The scripts of the paper's analyses and
the experiments on replayed NGSIM traffic are not part of this repository.

| You have | You can run | Time and cost in our runs |
|:--|:--|:--|
| no key, no GPU | the rule policy with foresight on KoMA's four scenarios, with videos | quick start 1: about 30 s, free |
| a Jev key | Jev-AD with constant-velocity or oracle foresight | quick start 2: less than one cent |
| a Jev key and a GPU | Jev-AD with our world model | quick start 3: 25 episodes in about a minute, about three cents |
| a Jev key and two GPUs | your own world model: data collection, training samples, training | full run: about $8 of Jev calls, 7 h of training |

### Installation

The code runs on Linux in two Python environments, one for the simulator and one for the world model. Run every
command from the repository root.

```bash
git clone https://github.com/ys-qu/jev-ad.git
cd jev-ad

# simulator environment: closed-loop runs and the data collection of the world model
conda create -n jevad-sim python=3.9 -y
conda activate jevad-sim
pip install -r requirements-sim.txt

# world-model environment: training and the inference server (GPU)
conda create -n jevad-wm python=3.8 -y
conda activate jevad-wm
pip install -r requirements-wm.txt
```

Jev-AD runs on KoMA's simulator, which is not part of this repository. Clone
[KoMA](https://github.com/jkmhhh/KoMA_Code) at the commit we used and link its two packages into the repository root:
`highway_env`, a modified highway-env with KoMA's merge and roundabout scenarios, and `scenario`, KoMA's scene
descriptions. Do not install `highway-env` from PyPI.

```bash
git clone https://github.com/jkmhhh/KoMA_Code.git third_party/KoMA_Code
git -C third_party/KoMA_Code checkout ebda71e
ln -s third_party/KoMA_Code/highway_env highway_env
ln -s third_party/KoMA_Code/scenario scenario
```

Jev-AD's decisions and its command grounding call Jev, which needs an API key from
[console.typesafe.ai/keys](https://console.typesafe.ai/keys). Set `export TYPESAFE_API_KEY=...`, or put the key in a
file `jev_key.txt` or in `config.yaml` (a copy of `config.example.yaml`); git ignores both files. Jev cost $0.042 per
million input tokens during our experiments. A decision has about 870 input tokens, so 250 merge episodes (about
8,000 decisions) cost about $0.30. `run_eval.py` adds the cost of every run to `result/jevad/cost_ledger.json` and
stops when the total reaches `--budget-usd`.

### Quick start

`--predictor` selects the foresight: `wm` the language world model, `cv` constant-velocity prediction, and `idm` (the
default) the oracle that copies the simulator.

**1. Without a key or a GPU.** A rule policy drives with oracle foresight, without a command and with a hurry command:

```bash
python run_eval.py --agent rule --seeds 1-3 --video --out result/jevad/demo_rule \
    --commands none "I'm late, please hurry."
```

This takes about half a minute and writes an annotated video of every episode next to the logs.

**2. Jev-AD with constant-velocity foresight.** This needs the Jev key and no GPU, and it costs less than one cent:

```bash
python run_eval.py --agent jevad --predictor cv --seeds 1-2 --video \
    --commands "I'm late for a meeting, please get me there quickly." \
               "Please pull over and stop the car." \
    --out result/jevad/demo_cv
```

**3. Jev-AD with the language world model.** Download the world model of the paper (43 MB), start its server on a GPU,
and run the agent against it:

```bash
wget https://github.com/ys-qu/jev-ad/releases/download/v1.0/wm_chunk_v1.zip
unzip wm_chunk_v1.zip -d checkpoints

# world-model environment; Qwen/Qwen2.5-0.5B is downloaded at the first start
python JevAD/wm/server.py --ckpt checkpoints/wm_chunk_v1/best --gpu 0 --port 8765

# simulator environment, in a second shell: the example commands on five scenes
python run_eval.py --agent jevad --predictor wm --command-set commands/example.json \
    --seeds 1-5 --out result/jevad/demo_wm
```

This run has 25 episodes and costs about three cents. With `--input koma`, Jev reads KoMA's scene text instead of the
foresight, which is the baseline without foresight. The test scenes of the paper are seeds 1 to 50, and
`python run_eval.py --help` lists all options.

A run writes four files to its output directory:

| File | Content |
|---|---|
| `episodes.csv` | one row per car and episode: collision, task success, mean and final speed, lane changes |
| `steps.csv` | one row per car and decision: action, confidence, latency, tokens, speed, lane |
| `decisions.jsonl` | per decision, the probability of every action and the foreseen outcome of every action |
| `run_config.json` | the settings of the run and the grounding of each command |

### Training the world model

`scripts/train_world_model.sh` holds the commands with which we trained the world model, one stage per call:

```bash
bash scripts/train_world_model.sh collect   # simulator env, Jev key: 18,482 episodes
bash scripts/train_world_model.sh samples   # simulator env: episodes -> training shards
bash scripts/train_world_model.sh train     # world-model env, 2 GPUs: 31,860 steps
```

In our run, the collection of 17,982 training and 500 validation episodes cost about $8 of Jev calls, and its largest
part, 10,000 episodes, took 4.7 h with 30 processes. The episodes and shards take about 11 GB, and training took 7.2 h on two Quadro RTX 6000 GPUs (24 GB each).
The model is written to `checkpoints/wm_trained`; start the server with `--ckpt checkpoints/wm_trained/best`. On one
GPU, run `python JevAD/wm/train_wm.py` with the same arguments; the batch is then half as large as in our run.

### Repository layout

```
run_eval.py              closed-loop runs on KoMA's scenarios
JevAD/
  command.py             command grounding: four typed questions, once per command
  agent.py               the Jev-AD agent: one typed decision per step
  jev_client.py          HTTP client for Jev
  preview.py             oracle and constant-velocity foresight
  rule_agent.py          a rule policy on the same foresight, which needs no model
  scenes.py, traffic.py  scenarios and the behavior of the surrounding vehicles
  video.py               annotated videos
  wm/                    the language world model
    text.py              the recent scene as text
    rollout.py           foresight from the world model
    kinematics.py        bicycle model
    consequences.py      trajectories -> consequences
    train_wm.py          model and training
    server.py            inference server
    collect.py           collection of training episodes
    build_samples.py     episodes -> training samples
commands/                example commands, and the command pool of the data collection
scripts/                 the training stages of the world model
```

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

Jev-AD runs on the driving scenarios and scene descriptions of [KoMA](https://github.com/jkmhhh/KoMA_Code), which
build on [DiLu](https://github.com/PJLab-ADG/DiLu) and [highway-env](https://github.com/Farama-Foundation/HighwayEnv);
please cite them as well when you use the simulator. The replayed traffic comes from the
[NGSIM](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj)
trajectories of the U.S. Department of Transportation, and the replay follows
[Driving-IRL-NGSIM](https://github.com/MCZhi/Driving-IRL-NGSIM). The world model starts from
[Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B).

The figures use icons from [Flaticon](https://www.flaticon.com) by Prosymbols Premium, Freepik, Good Ware,
sonnycandra and MetamorphLab, and the Qwen logo from [LobeHub Icons](https://github.com/lobehub/lobe-icons).

## License

The code and the world-model checkpoint are released under the [Apache License 2.0](LICENSE). The checkpoint holds
LoRA weights and prediction heads for Qwen2.5-0.5B, which is released under the Apache License 2.0 as well. KoMA's
simulator is not part of this repository.

# Minimal terrestrial–aerial DDQN demo

This example trains a small Double DQN with prioritized experience replay on a
7 × 5 × 3 voxel grid. The robot must reach a ground waypoint before flying to
its goal. One new obstacle blocks the planned route after the first move.
The same trained policy then replans from the robot's current position.

## Run

Use Python 3.11–3.13 in a clean environment. A CPU is sufficient. No model
download or external dataset is needed. Tested on Windows with Python 3.13.1
and PyTorch 2.8.0 using CPU operations.

```sh
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
python demo.py
```

If PyTorch 2.8.0 is already installed, only the second command is needed.
The script trains from scratch and prints both paths. It writes no files.

## What to check

- The start is (0, 2, 0), the required waypoint is (3, 2, 0), and the goal is (6, 2, 2).
- The added obstacle occupies (2, 2, 0). The initial path crosses that voxel.
  The executed path avoids it and reaches the waypoint before the goal.
- A successful run ends with

```text
Replanning calls: 1
Success: waypoint visited and aerial goal reached.
```

A failed rollout or invalid route raises an error. There is no search fallback.
Exact paths may vary across PyTorch builds.

## Implementation and scope

The network has 46 inputs, two 64-unit hidden layers and 26 action values.
The 20 task features include the active target and waypoint status. The 26
occupancy flags mask out occupied and out-of-bounds destinations during
exploration, greedy selection and Double DQN target computation. The online
network selects the next action and the target network estimates its value.
Replay samples are weighted by absolute temporal-difference error, with
importance weights to reduce sampling bias.

Training alternates between both map configurations for 140 episodes with
seed 10. The update is supplied externally and both maps are familiar to
the policy. This example illustrates map-triggered replanning with one call
available. It uses a simplified reward, point-robot destination checks and
a small network. It does not include the research checkpoints, benchmark
scenarios, hardware interfaces or full evaluation pipeline. It cannot
reproduce the paper's figures or quantitative results.

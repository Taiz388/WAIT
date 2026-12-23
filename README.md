# WAIT: When Can an Agent Trust Its World Model?

In this paper, we propose World Model Agent Interaction through Trust (WAIT), a harness framework that uses interaction-based trust to help agents decide when to rely on simulations from a world model. In this framework, we define separate trust boundaries for the world model and the agent, allowing the agent to account for the reliability of simulated trajectories in its reasoning. Notably, the harness assigns responsibility for different parts of each failed trajectory to the world model and the agent, enabling the two to co-evolve.

## Setup

Run from the repository root with Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The experiment policies are in wait/methods/. The local runner is wait.experiment.

## Controlled experiments

Start with the CPU pilot. Use `main` for the full finite-world study.

```bash
python controlled/run.py --mode pilot
python controlled/run.py --mode main
python controlled/run.py --mode online
python controlled/paired_attribution.py
python controlled/paired_plot.py
python controlled/scaling_reuse.py
```

For the neural transition models, install PyTorch and run both GPU groups before analysis.

```bash
python -m pip install torch
python controlled/run.py --mode neural --gpu 0
python controlled/run.py --mode neural --gpu 1
python controlled/analyze.py
python controlled/validate.py
```

## Agent experiments

### Prepare the environment

Install the dependencies for your benchmark in a dedicated environment. For [ALFWorld](https://github.com/alfworld/alfworld), run

```bash
python -m pip install -r requirements-agent.txt
python -m pip install alfworld
export ALFWORLD_DATA="$PWD/benchmarks/alfworld_data"
mkdir -p "$ALFWORLD_DATA"
alfworld-download
```

| Benchmark | Setup | Evaluation splits |
| --- | --- | --- |
| ALFWorld | Commands above | `valid_seen`, `valid_unseen` |
| [ScienceWorld](https://github.com/allenai/ScienceWorld) | Install Java and `pip install scienceworld` | `test` |
| [WebShop](https://github.com/princeton-nlp/WebShop) | Clone into `benchmarks/WebShop` and follow the upstream full catalog and search index setup | `test` |
| [AppWorld](https://github.com/StonyBrookNLP/appworld) | In an isolated environment, run `pip install appworld`, `appworld install` and `appworld download data` | `test_normal`, `test_challenge` |

### Load the models

Download the agent and world model once. The runner loads them on `cuda:0` and `cuda:1` by default. Use `--agent-device` and `--world-device` to change placement.

```bash
hf download Qwen/Qwen3-8B --local-dir models/agent
hf download Qwen/Qwen-AgentWorld-35B-A3B --local-dir models/world
```

### Calibrate and evaluate

Collect training evidence, fit the trust boundary, and evaluate the same model pair on held-out tasks. Calibration requires at least 20 distinct training tasks with verified gains.

```bash
python -m wait.experiment collect --benchmark alfworld --limit 120 \
  --output outputs/train.jsonl
python -m wait.experiment fit outputs/train.jsonl outputs/calibration.json
python -m wait.experiment evaluate --benchmark alfworld --split valid_seen \
  --calibration outputs/calibration.json --output outputs/seen.jsonl
```

### Co-evolution

For each failed training trajectory, save a checkpoint in `outputs/plans.jsonl` with `task_id`, `experience_id`, an `actions` prefix, and a short lesson in `text`. Supply `reference`, `world_plan`, and `agent_plan` as single-action lists. Use separate tasks for calibration, experience collection, and evaluation.

For the paper's 60/40 experience split, save the task IDs as a JSON object keyed by benchmark and split, such as `alfworld/valid_seen`. Run the splitter with seed 20261218 and keep the resulting manifest for both replay and evaluation. It groups AppWorld tasks by scenario. The shared memory budget across the agent and world model is 500 tokens per episode.

```bash
python -m wait.splits task_ids.json outputs/experience_split.json
python -m wait.replay --benchmark alfworld --manifest outputs/experience_split.json \
  outputs/plans.jsonl outputs/experience.jsonl
python -m wait.build_memory outputs/experience.jsonl outputs/memory.json --percent 100
python -m wait.experiment evaluate --benchmark alfworld --split valid_seen \
  --calibration outputs/calibration.json --memory outputs/memory.json \
  --manifest outputs/experience_split.json --output outputs/evolved.jsonl
```

# Experiment Walkthrough

This document shows the intended developer flow for `rl-lab`.

## Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .[dev]
```

If editable install is slow or blocked by environment constraints, the project can still be inspected and partially validated directly from source.

## Train

```bash
python scripts/train.py --config configs/cartpole_dqn.yaml
```

Expected artifact layout:

```text
artifacts/cartpole_dqn/
├── config.snapshot.json
├── metrics.jsonl
├── checkpoint_best.pt
├── checkpoint_last.pt
└── summary.json
```

## Evaluate

```bash
python scripts/evaluate.py \
  --config configs/cartpole_dqn.yaml \
  --checkpoint artifacts/cartpole_dqn/checkpoint_best.pt \
  --episodes 25
```

## Minimal verification

The project has already passed a source-tree compilation sanity check:

```bash
python3 -m compileall src scripts tests
```

## Why this matters

This repo is designed to communicate more than just “I ran DQN once.”
It aims to show:
- environment abstraction discipline
- config-driven experiment structure
- reusable training/evaluation separation
- practical artifact management for RL work

## Next upgrades

- PPO baseline
- better experiment visualization
- CI-backed validation
- richer benchmark configs

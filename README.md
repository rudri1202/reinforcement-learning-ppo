# Reinforcement Learning — PPO (Proximal Policy Optimization)

Implementation of the PPO algorithm on the CartPole-v1 environment using PyTorch, comparing clipped vs. unclipped policy objectives.

## Overview

This project implements PPO with an Actor-Critic architecture and benchmarks:
- **Clipped PPO** — standard PPO with ε-clip (ε = 0.2) to constrain policy updates
- **Unclipped PPO** — plain policy gradient without the clipping objective

Environment: `CartPole-v1` (OpenAI Gymnasium)

## Architecture

| Component | Details |
|-----------|---------|
| Actor | Linear(4→64, Tanh) → Linear(64→2, Softmax) |
| Critic | Linear(4→64, Tanh) → Linear(64→1) |
| Optimizer | Adam, lr = 3e-4 |
| Discount (γ) | 0.99 |
| Episodes | 300 |
| PPO epochs | 4 per episode |

## Results

![PPO Clipped vs Unclipped](Figure_1.png)

## Requirements

```
gymnasium
torch
numpy
matplotlib
```

Install with:
```bash
pip install gymnasium torch numpy matplotlib
```

## Usage

```bash
python ppo.py
```

This trains both clipped and unclipped PPO agents, plots the reward curves, and renders the final agent in the CartPole environment.

## Authors

- B22CS023
- B22CS044

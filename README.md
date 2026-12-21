# WMAH

WMAH revises an agent's proposed action using a world-model forecast and a calibrated uncertainty margin. Paired replay routes experience to the agent, the world model, both, or neither.

## Core modules

- `wmah/policy.py` scores a single forecast and chooses direct acceptance, verification, or fallback.
- `wmah/calibration.py` fits the margin from audited training decisions.
- `wmah/coevolution.py` implements isolated replay, attribution, routing, and validation.
- `wmah/memory.py` retrieves from two memory stores under a shared token budget.

## Integration

Use Python 3.10+ and the standard library. Supply your own environment, model outputs, and token counter. Call `fit` on disjoint calibration records, then pass the resulting margin and one forecast per reference action to `revise`. The caller handles action validation, checkpoint restoration, and tool accounting.

The single-pass defaults use one forecast, a calibration level of 0.20, and up to 16 verification calls. WebShop allows 25 decisions and 50 tool actions. The other environments allow 50 decisions and 100 tool actions.

This repository contains the method core only. Benchmark runners, datasets, weights, and inference services are excluded.

"""Kronos, a foundation model for candlestick (K-line) data (Shi et al., 2025, arXiv:2508.02739).

Copied unchanged from https://github.com/shiyu-coder/Kronos, commit 67b630e67f6a18c9e9be918d9b4337c960db1e9a
(model/kronos.py and model/module.py), MIT License (see LICENSE here). Two edits, both in kronos.py: it
imports `module` relatively, and no longer adds "../" to Python's search path (that would let a file in
whatever folder sits above the current one be imported by mistake). Kept as a copy so the model code the test ran
with cannot change underneath it. The weights are downloaded from Hugging Face at a pinned revision
(config.yaml `kronos`). Our own code is in tradebot/kronos_model.py.
"""
from .kronos import Kronos, KronosPredictor, KronosTokenizer

__all__ = ["Kronos", "KronosPredictor", "KronosTokenizer"]

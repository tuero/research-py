"""Modular building blocks for search, reinforcement learning, and model-training research.

    research.envs       environment rules plus their search / RL / rendering adapters
    research.search     single-agent search algorithms (BFS, A*, Levin TS, PHS*, root-LTS)
    research.bootstrap  search -> learn -> validate loop that trains a model from its own solutions
    research.rl         episode contract and RL algorithms
    research.models     PyTorch networks, batched inference, minibatch training
    research.parallel   worker pools for running many searches at once
    research.apps       command-line entry points that wire the pieces together from a YAML config

Anything selectable by name in a config (environment, search algorithm, model, RL algorithm)
lives in a `Registry`; see `research.registry`.
"""

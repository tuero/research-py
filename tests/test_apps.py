"""End-to-end runs of the config-driven apps on the built-in example boards."""

import json
import sys
from pathlib import Path

import pytest
import torch

from research.apps import bootstrap_test, bootstrap_train, rl_train
from research.bootstrap import Job, experiment
from research.config import load_config, to_dict
from research.envs import ENVS
from research.models import MODELS
from research.parallel import StopFlag

CONFIGS = Path(__file__).parents[1] / "configs"

# The options each algorithm's config section needs in the smoke setting
SEARCH = {
    "bfs": [],
    "levin": [],
    "astar": ["search.pruning_policy=cost_dominance", "~search.policy_mix_epsilon"],
    "phs": ["search.pruning_policy=lazy"],
    "rlts": ["search.pruning_policy=lazy"],
    "siirlts": ["search.pruning_policy=eager", "search.cluster_level=min"],
}


def smoke_config(tmp_path, *overrides):
    """The shipped smoke config, redirected into the test's temporary directory."""
    removed = [o[1:] for o in overrides if o.startswith("~")]
    config = load_config(
        CONFIGS / "bootstrap" / "smoke.yaml",
        [f"output_dir={tmp_path / 'run'}", *(o for o in overrides if not o.startswith("~"))],
    )
    for path in removed:  # "~a.b" deletes a key the base config set
        section, key = path.split(".")
        del config[section][key]
    return config


@pytest.mark.parametrize("env", ["sokoban", "boulderdash"])
@pytest.mark.parametrize("algorithm", ["levin", "astar", "phs", "rlts", "siirlts"])
def test_train_then_test_from_the_run_directory(tmp_path, env, algorithm):
    config = smoke_config(
        tmp_path, f"env.name={env}", f"search.name={algorithm}", *SEARCH[algorithm],
        "workers.backend=serial",
    )  # fmt: skip
    summary = bootstrap_train.run(config)

    # 4 training problems in batches of 2, for 2 rounds: 4 learn calls, all problems solved
    solution_length = 1 if env == "sokoban" else 2
    assert summary["totals"]["rounds"] == 2 and not summary["stopped"]
    assert summary["totals"]["training_examples"] == 2 * 4 * solution_length * 2  # x epochs
    first = summary["rounds"][0]
    assert first["training"]["statistics"] == {
        "searches": 4, "solved": 4,
        "expanded": first["training"]["statistics"]["expanded"],
        "generated": first["training"]["statistics"]["generated"],
        "search_seconds": first["training"]["statistics"]["search_seconds"],
    }  # fmt: skip
    assert first["validation"]["statistics"]["solved"] == 2

    run_dir = tmp_path / "run"
    split = json.loads((run_dir / "split.json").read_text())
    assert set(split["training_indices"]).isdisjoint(split["validation_indices"])
    assert {p.name for p in run_dir.iterdir()} == {
        "config.yaml", "split.json", "checkpoint.pt", "train_result.json", "train.log",
    }  # fmt: skip

    # Testing needs nothing but the run directory
    result = bootstrap_test.run(load_config(run_dir / "config.yaml"), run_dir)
    assert result["totals"]["instances"] == result["totals"]["solved"] == 1
    assert result["outstanding_instances"] == []
    with pytest.raises(FileExistsError):
        bootstrap_test.run(load_config(run_dir / "config.yaml"), run_dir)
    bootstrap_test.run(load_config(run_dir / "config.yaml"), run_dir, name="again")
    assert (run_dir / "test-again_result.json").exists()


@pytest.mark.parametrize("backend", ["serial", "process"])
def test_debug_logging_has_one_line_per_search(tmp_path, backend):
    overrides = [f"workers.backend={backend}", "logging.file=debug"]
    summary = bootstrap_train.run(smoke_config(tmp_path, *overrides))
    run_dir = tmp_path / "run"
    attempts = [
        a for r in summary["rounds"] for p in ("training", "validation") for a in r[p]["attempts"]
    ]
    lines = [x for x in (run_dir / "train.log").read_text().splitlines() if " problem " in x]
    assert len(lines) == len(attempts)
    for a in attempts:
        expected = (
            f"problem {a['instance_index']}: solved, cost {a['solution_cost']:g}, "
            f"expanded {a['expanded']}, generated {a['generated']}, budget {a['expansion_budget']}, "
        )
        assert any(expected in line for line in lines)

    # Run directories from before the `logging` section existed can still be tested
    config = load_config(run_dir / "config.yaml")
    del config["logging"]
    bootstrap_test.run(config, run_dir)
    assert " problem " not in (run_dir / "test.log").read_text()


@pytest.mark.parametrize("backend", ["thread", "process"])
def test_parallel_backends_give_the_same_training_result_as_serial(tmp_path, backend):
    def train(name, backend):
        config = smoke_config(tmp_path / name, f"workers.backend={backend}")
        summary = bootstrap_train.run(config)
        return [
            (a["instance_index"], a["expanded"], a["solution_log_path_probability"])
            for r in summary["rounds"]
            for phase in ("training", "validation")
            for a in r[phase]["attempts"]
        ], [x["mean_loss"] for r in summary["rounds"] for x in r["learning"]]

    # Same seeds and the same weights at every search, so results match exactly
    assert train("parallel", backend) == train("serial", "serial")


def test_process_workers_search_with_the_weights_last_synced(tmp_path):
    """The shared-memory replica is what workers read, and `sync_weights` is what updates it."""
    cfg = to_dict(smoke_config(tmp_path, "workers.backend=process")) | {"search": {"name": "levin"}}
    spec = ENVS.get("sokoban")
    instances = experiment.load_instances(spec, None)
    shape = experiment.observation_shape(spec, "one_hot", instances, [0])
    model = MODELS.build(experiment.model_spec(cfg["model"], shape, spec.num_actions))

    def prefer(action: int) -> None:
        """Make the policy put almost all probability on one action, whatever the input."""
        with torch.no_grad():
            for parameter in model.policy.parameters():
                parameter.zero_()
            list(model.policy.parameters())[-1][action] = 20.0

    pool, sync_weights = experiment.make_search_pool(cfg, instances, [0], model, StopFlag())

    def solution_log_probability() -> float:
        result = pool.map([Job(0, 10)])[0].report.result
        assert result is not None and result.log_path_probability is not None
        return result.log_path_probability

    with pool:
        # The example board is solved by UP (action 0). Log-probability of the solution path:
        prefer(0)
        sync_weights()
        assert solution_log_probability() > -0.01
        prefer(2)  # Changed in the main process only: workers still have the old weights
        assert solution_log_probability() > -0.01
        sync_weights()
        assert solution_log_probability() < -10


@pytest.mark.skipif(
    not torch.cuda.is_available() or sys.platform == "win32",
    reason="needs CUDA memory shared between processes",
)
def test_process_workers_search_with_the_trained_model_itself_on_a_gpu(tmp_path):
    """With a GPU model there is no replica: an in-place update alone reaches the workers."""
    cfg = to_dict(smoke_config(tmp_path, "workers.backend=process")) | {"search": {"name": "levin"}}
    spec = ENVS.get("sokoban")
    instances = experiment.load_instances(spec, None)
    shape = experiment.observation_shape(spec, "one_hot", instances, [0])
    model = MODELS.build(experiment.model_spec(cfg["model"], shape, spec.num_actions)).to("cuda:0")
    pool, sync_weights = experiment.make_search_pool(cfg, instances, [0], model, StopFlag())
    with pool:
        # The example board is solved by UP (action 0), so favour it and then DOWN
        for action, solution_is_likely in ((0, True), (2, False)):
            with torch.no_grad():
                for parameter in model.policy.parameters():
                    parameter.zero_()
                list(model.policy.parameters())[-1][action] = 20.0
            sync_weights()
            result = pool.map([Job(0, 10)])[0].report.result
            assert result is not None and result.log_path_probability is not None
            assert (result.log_path_probability > -0.01) == solution_is_likely
    assert next(model.parameters()).device.type == "cuda"


def test_a_stop_request_cancels_searches_in_worker_processes(tmp_path):
    cfg = to_dict(smoke_config(tmp_path, "workers.backend=process"))
    spec = ENVS.get("sokoban")
    instances = experiment.load_instances(spec, None)
    shape = experiment.observation_shape(spec, "one_hot", instances, [0])
    model = MODELS.build(experiment.model_spec(cfg["model"], shape, spec.num_actions))
    stop = StopFlag()
    pool, _ = experiment.make_search_pool(cfg, instances, [0], model, stop)
    with pool:
        assert pool.map([Job(0, 10)])[0].report.termination == "solved"
        stop.set()
        assert pool.map([Job(0, 10)])[0].report.termination == "cancelled"
        # A job whose time has already run out is cancelled the same way
    pool, _ = experiment.make_search_pool(cfg | {"workers": {}}, instances, [0], model, StopFlag())
    assert pool.map([Job(0, 10, time_left=0.0)])[0].report.termination == "cancelled"


def test_training_setup_errors_are_reported_before_any_search(tmp_path):
    # Levin needs a policy head
    config = smoke_config(tmp_path / "a", "model.heads=[value]")
    with pytest.raises(ValueError, match="needs model heads"):
        bootstrap_train.run(config)
    # A blank line in a dataset is located by file and line number
    data = tmp_path / "train.txt"
    data.write_text(f"{ENVS.get('sokoban').example}\n\n")
    config = smoke_config(tmp_path / "b", f"data.train={data}")
    with pytest.raises(ValueError, match=r"train.txt:2: blank record"):
        bootstrap_train.run(config)
    # A finished run directory is not silently replaced
    bootstrap_train.run(smoke_config(tmp_path / "c"))
    with pytest.raises(FileExistsError):
        bootstrap_train.run(smoke_config(tmp_path / "c"))
    bootstrap_train.run(smoke_config(tmp_path / "c"), overwrite=True)


def test_split_file_reuses_an_earlier_runs_split(tmp_path):
    data = tmp_path / "train.txt"
    data.write_text(f"{ENVS.get('sokoban').example}\n" * 6)
    split = tmp_path / "split.json"
    split.write_text('{"training_indices": [5, 0, 2, 3], "validation_indices": [1]}')
    config = smoke_config(tmp_path, f"data.train={data}", f"data.split_file={split}")
    bootstrap_train.run(config)
    written = json.loads((tmp_path / "run" / "split.json").read_text())
    assert written["training_indices"] == [5, 0, 2, 3] and written["validation_indices"] == [1]


@pytest.mark.parametrize("config", ["cart_pole_actor_critic", "mountain_car_actor_critic"])
def test_rl_training_writes_metrics_and_a_loadable_checkpoint(tmp_path, config):
    from research.models import load_checkpoint

    cfg = load_config(
        CONFIGS / "rl" / f"{config}.yaml",
        [f"output_dir={tmp_path / 'run'}", "algorithm.episodes=3", "env.max_steps=5"],
    )
    metrics = rl_train.run(cfg)
    assert len(metrics) == 3 and all(row["steps"] <= 5 for row in metrics)
    # Episodes cut off by the step limit bootstrap from the critic instead of ending at zero
    assert all(row["bootstrap_value"] != 0 for row in metrics if row["truncated"])
    assert json.loads((tmp_path / "run" / "metrics.json").read_text()) == metrics
    model, meta = load_checkpoint(tmp_path / "run" / "checkpoint.pt")
    assert meta["env"] == cfg.env.name and model.heads == ("policy", "value")


def test_actor_critic_improves_on_cart_pole(tmp_path):
    cfg = load_config(
        CONFIGS / "rl" / "cart_pole_actor_critic.yaml",
        [f"output_dir={tmp_path / 'run'}", "algorithm.episodes=200", "algorithm.log_interval=0"],
    )
    rewards = [row["reward"] for row in rl_train.run(cfg)]
    assert sum(rewards[-25:]) / 25 > 1.5 * sum(rewards[:25]) / 25


@pytest.mark.parametrize(
    "example",
    ["sokoban_bfs", "sokoban_guided", "weighted_graph", "cart_pole_episode", "parallel_search"],
)
def test_examples_run(example):
    import subprocess
    import sys

    script = Path(__file__).parents[1] / "examples" / f"{example}.py"
    subprocess.run([sys.executable, str(script)], check=True, capture_output=True, timeout=120)

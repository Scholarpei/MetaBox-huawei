"""Short GLEET training, parameter update and checkpoint evaluation on one device."""

import pickle
from pathlib import Path

import numpy as np
import torch

from metaevobox import Config, Tester, Trainer, construct_problem_set, get_baseline
from metaevobox.baseline.metabbo import GLEET
from metaevobox.environment.optimizer import GLEET_Optimizer


def main():
    config = Config({
        "train_problem": "bbob-10D",
        "user_train_problem_list": [1],
        "user_test_problem_list": [2],
        "train_batch_size": 2,
        "train_parallel_mode": "dummy",
        "test_parallel_mode": "Serial",
        "test_run": 1,
        "rollout_run": 1,
        "end_mode": "step",
        "max_learning_step": 3,
        "n_checkpoint": 1,
        "no_tb": True,
    })
    config.maxFEs = 1200
    config.n_logpoint = 12
    config.log_interval = 100
    config, datasets = construct_problem_set(config)
    torch.manual_seed(config.seed)
    agent = GLEET(config)
    before = [p.detach().cpu().clone() for p in agent.actor.parameters()]
    trainer = Trainer(config, agent, GLEET_Optimizer(config), datasets)
    trainer.train()

    params = list(agent.actor.parameters())
    device = torch.device(config.device)
    assert all(p.device == device for p in params)
    change = max((p.detach().cpu() - old).abs().max().item() for p, old in zip(params, before))
    assert np.isfinite(change) and change > 0
    log = Path("output/train_log") / config.run_time / "train_log.pkl"
    with log.open("rb") as file:
        losses = pickle.load(file)["loss"][0]
    assert len(losses) == 3 and np.isfinite(losses).all()

    checkpoint = Path(agent.config.agent_save_dir) / "checkpoint-1.pkl"
    config.baselines = {"GLEET": {
        "agent": "GLEET", "optimizer": GLEET_Optimizer, "model_load_path": str(checkpoint)
    }}
    baselines, config = get_baseline(config)
    restored = baselines[0][0]
    for original, loaded in zip(params, restored.actor.parameters(), strict=True):
        assert loaded.device == device and torch.equal(original.cpu(), loaded.cpu())
    tester = Tester(config, baselines, datasets)
    tester.test(log=False)
    result = Path(config.test_log_dir) / "test_results.pkl"
    with result.open("rb") as file:
        results = pickle.load(file)
    problem = str(datasets[1].data[0])
    costs = results["cost"][problem]["GLEET"][0]
    assert np.isfinite(costs).all() and results["fes"][problem]["GLEET"][0] == config.maxFEs
    print(f"PASS device={params[0].device} dtype={params[0].dtype} losses={losses} "
          f"max_update={change:.6g} final_cost={costs[-1]} results={result.resolve()}")


if __name__ == "__main__":
    main()

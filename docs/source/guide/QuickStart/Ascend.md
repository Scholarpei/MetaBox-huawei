# Ascend NPU

## Install on Ascend 910B

The tested stack uses aarch64 Python 3.11, CANN 9.1.1,
PyTorch 2.12.0+cpu and torch-npu 2.12.0.post2. The PyTorch CPU wheel
provides the framework and torch-npu registers the Ascend backend.
Run the following in Bash from the MetaBox checkout. If the platform
does not already initialize CANN, set `CANN_ROOT` to the directory
containing its `set_env.sh` and source that script before using the NPU.

```bash
conda create -n MetaBox -c conda-forge --override-channels python=3.11 pip -y
conda activate MetaBox
PYTHON_BASIC_REPL=1 python -m pip install 'torch==2.12.0+cpu' --index-url https://download.pytorch.org/whl/cpu
PYTHON_BASIC_REPL=1 python -m pip install 'torch==2.12.0+cpu' 'torch-npu==2.12.0.post2' 'numpy<2' 'setuptools<81' 'protobuf<6' pyyaml decorator attrs scipy sympy -e .
# Check the Conda environment independently of external CANN tooling on PYTHONPATH.
PYTHONPATH= PYTHON_BASIC_REPL=1 python -m pip check
```

## Check training and evaluation

```bash
conda activate MetaBox
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PYTHON_BASIC_REPL=1 python for_review/ascend_smoke.py --device npu:0
```

Choose the physical card with `ASCEND_RT_VISIBLE_DEVICES`. A process with
one visible card addresses it as `npu:0`. Run each experiment in a separate
working directory so its checkpoints and logs have their own paths.

The check trains GLEET on F1, checks three PPO updates, reloads checkpoint 1,
compares actor parameters and runs the serial Tester on F2 for 1,200 evaluations.
It prints the results file path on success. Use `--device cpu` in a separate
directory for a CPU check.

## Train with the normal MetaBox budget

```python
from metaevobox import Config, Trainer, construct_problem_set
from metaevobox.baseline.metabbo import GLEET
from metaevobox.environment.optimizer import GLEET_Optimizer

config = Config({
    "device": "npu:0",
    "train_problem": "bbob-10D",
    "train_batch_size": 16,
    "train_parallel_mode": "dummy",
    "test_parallel_mode": "Serial",
})
config, datasets = construct_problem_set(config)
Trainer(config, GLEET(config), GLEET_Optimizer(config), datasets).train()
```

NPU mode runs one process per card. It uses local environments and serial
evaluation because the existing Ray workers request CUDA GPUs. Networks use
FP32. The NumPy BBOB objective runs on the host. For `bbob-torch-10D` the
objective uses CPU FP64 with differentiable copies back to the policy.
Use the same device setting for `get_baseline` and `Tester.rollout_batch`.

During GLEET training, the NPU evaluates previously sampled actions across
all time steps of a PPO window in one batch. Environment steps still run in
order. The replay batch contains up to `n_step * train_batch_size` samples.
Reduce `train_batch_size` if peak activation memory is a constraint.

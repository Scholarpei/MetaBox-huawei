# Ascend NPU

## Run on Ascend 910B

The tested stack uses aarch64 Python 3.11, CANN 9.1.1,
PyTorch 2.12.0+cpu and torch-npu 2.12.0.post2. The PyTorch CPU wheel
provides the framework and torch-npu registers the Ascend backend.
Run these commands in Bash from the MetaBox checkout. Set `CANN_ROOT`
to the directory containing your CANN installation's `set_env.sh`.
Create the environment as shown below on first use.

```bash
source "${CANN_ROOT:?Set CANN_ROOT first}/set_env.sh"
source ../.venv/bin/activate
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p ../checks/npu
cd ../checks/npu
PYTHON_BASIC_REPL=1 python ../../MetaBox/for_review/ascend_smoke.py --device npu:0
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

## Recreate the isolated environment

From the checkout, with CANN initialized as above and a fresh sibling
`.venv` directory available, run the following commands.

```bash
uv venv --python 3.11 ../.venv
source ../.venv/bin/activate
uv pip install 'torch==2.12.0+cpu' --index https://download.pytorch.org/whl/cpu
uv pip install 'torch==2.12.0+cpu' 'torch-npu==2.12.0.post2' 'numpy<2' 'setuptools<81' 'protobuf<6' pyyaml decorator attrs scipy sympy -r pyproject.toml
uv pip install --no-deps -e .
uv pip check
```

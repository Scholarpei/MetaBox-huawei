"""Device selection shared by training, evaluation and environment workers."""

import warnings

import numpy as np
import torch


def is_npu(device):
    return str(device).split(':', 1)[0] == 'npu'


def model_dtype(device):
    return torch.float32 if is_npu(device) else torch.float64


def configure_device(config):
    if is_npu(config.device):
        try:
            import torch_npu  # Registers the NPU backend with PyTorch.
        except (ImportError, OSError) as exc:
            raise RuntimeError("NPU requested. Install matching torch-npu and source CANN set_env.sh.") from exc
        device = torch.device(config.device)
        if not torch.npu.is_available() or (device.index is not None and device.index >= torch.npu.device_count()):
            raise RuntimeError(f"Requested {device} is unavailable. Check ASCEND_RT_VISIBLE_DEVICES and npu-smi info.")
        if device.index is not None:
            torch.npu.set_device(device.index)
        config.device = f'npu:{torch.npu.current_device()}'
        # These workers currently allocate CUDA resources or fork after NPU initialization.
        if config.train_parallel_mode != 'dummy' or config.test_parallel_mode != 'Serial':
            warnings.warn("Single-NPU execution uses train_parallel_mode='dummy' and test_parallel_mode='Serial'.")
            config.train_parallel_mode = 'dummy'
            config.test_parallel_mode = 'Serial'
    torch.set_default_dtype(model_dtype(config.device))


def seed_runtime(seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if is_npu(device):
        torch.npu.manual_seed(seed)
    elif str(device).startswith('cuda'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.set_default_dtype(model_dtype(device))

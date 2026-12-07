"""Fail-fast instance guard for the reviewed DeepSpeed 0.18.5 ZeRO-1 norm path; no backend policy."""
import hashlib
import importlib.metadata
import inspect
import math
from pathlib import Path
from types import MethodType

VENDOR_SHA256 = '1d70db7f394193c35a9a4dc304404623d19839fb491bcc0a6c21978869a34b63'


def install_norm_guard(optimizer):
    """Install once, after engine initialization and before its first step."""
    cls = type(optimizer)
    if (importlib.metadata.version('deepspeed') != '0.18.5'
            or cls.__module__ != 'deepspeed.runtime.zero.stage_1_and_2'
            or cls.__name__ != 'DeepSpeedZeroOptimizer'):
        raise ValueError('Norm guard requires the reviewed DeepSpeed 0.18.5 optimizer')
    source = Path(inspect.getsourcefile(cls))
    if hashlib.sha256(source.read_bytes()).hexdigest() != VENDOR_SHA256:
        raise ValueError('DeepSpeed optimizer source differs from reviewed bytes')
    if (optimizer.partition_gradients or optimizer.cpu_offload
            or optimizer.has_moe_layers or optimizer.model_parallel_world_size != 1):
        raise ValueError('Norm guard supports ZeRO-1 without offload, MoE or model parallelism')
    names = ('get_grad_norm_direct', 'scaled_global_norm')
    if any(name in optimizer.__dict__ for name in names):
        raise ValueError('Norm methods are already wrapped on this optimizer')
    direct, scaled = optimizer.get_grad_norm_direct, optimizer.scaled_global_norm
    captured = None

    def observed_direct(self, *args, **kwargs):
        value = direct(*args, **kwargs)
        if captured is not None:
            captured.append(value)
        return value

    def guarded_scaled(self, *args, **kwargs):
        nonlocal captured
        if captured is not None:
            raise RuntimeError('Reentrant DeepSpeed norm computation')
        captured = []
        try:
            result = scaled(*args, **kwargs)
            # The original method has completed EVERY group's norm collectives.
            if len(captured) != len(self.bit16_groups):
                raise RuntimeError('DeepSpeed norm group count differs from reviewed path')
            bad = [(i, value) for i, norm in enumerate(captured)
                   if not math.isfinite(value := float(norm)) or value < 0]
            total = float(result)
            if bad or not math.isfinite(total) or total < 0:
                raise FloatingPointError(f'Invalid DeepSpeed gradient norm before Adam: groups={bad}, total={total}')
            return result
        finally:
            captured = None

    optimizer.get_grad_norm_direct = MethodType(observed_direct, optimizer)
    optimizer.scaled_global_norm = MethodType(guarded_scaled, optimizer)




def install_training_norm_guard(trainer):
    """Use the actual prepared engine; never mistake Accelerate's Adam wrapper for it."""
    import json
    import os
    kind = str(trainer.accelerator.distributed_type).split('.')[-1]
    if kind != 'DEEPSPEED':
        record = dict(event='UNIWAVE_TRAINING_NORM_GUARD', status='NOT_APPLICABLE_NON_DEEPSPEED',
                      distributed_type=kind)
    else:
        engine = trainer.model
        if type(engine).__module__ != 'deepspeed.runtime.engine' or type(engine).__name__ != 'DeepSpeedEngine':
            raise ValueError('Expected actual prepared DeepSpeedEngine')
        install_norm_guard(engine.optimizer)
        record = dict(event='UNIWAVE_TRAINING_NORM_GUARD', status='INSTALLED_BEFORE_FIRST_BACKWARD',
                      distributed_type=kind, optimizer_class=type(engine.optimizer).__name__,
                      vendor_sha256=VENDOR_SHA256)
    record['rank'] = os.environ.get('RANK')
    print(json.dumps(record), flush=True)
    return record

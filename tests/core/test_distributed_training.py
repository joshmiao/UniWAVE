"""Exercise the actual trainer dispatch with two CPU DDP ranks."""
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from fastwam.trainer import Wan22Trainer


class LossModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def training_loss(self, sample, stage_profiler=None):
        loss = self.weight * sample
        return loss, {"value": loss.detach()}

    def forward(self, sample, **kwargs):
        return self.training_loss(sample, **kwargs)


def _rank(rank, store):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + store,
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        # Cover both profiling branches and the ordinary public training route.
        for collecting, supports in ((False, True), (True, True), (True, False)):
            trainer = Wan22Trainer.__new__(Wan22Trainer)
            trainer.model = DistributedDataParallel(LossModel())
            trainer.stage_profiler = SimpleNamespace(
                collecting=collecting, cuda_stage=lambda _: nullcontext())
            optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)
            loss, _ = trainer._training_forward(torch.tensor(float(rank + 1)), supports)
            loss.backward()
            torch.testing.assert_close(trainer.model.module.weight.grad, torch.tensor(1.5))
            optimizer.step()
            torch.testing.assert_close(trainer.model.module.weight, torch.tensor(0.85))
            optimizer.zero_grad(set_to_none=True)
            # Same no_sync boundary used by Accelerator.accumulate for DDP.
            with trainer.model.no_sync():
                loss, _ = trainer._training_forward(torch.tensor(float(rank + 1)), supports)
                (loss / 2).backward()
            torch.testing.assert_close(trainer.model.module.weight.grad,
                                       torch.tensor(float(rank + 1) / 2))
            loss, _ = trainer._training_forward(torch.tensor(float(rank + 3)), supports)
            (loss / 2).backward()
            torch.testing.assert_close(trainer.model.module.weight.grad, torch.tensor(2.5))
            optimizer.step()
            torch.testing.assert_close(trainer.model.module.weight, torch.tensor(0.60))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="CPU Gloo backend is unavailable")
def test_trainer_forward_synchronizes_gradients_and_accumulation(tmp_path):
    mp.spawn(_rank, args=(str(tmp_path / "gloo_store"),), nprocs=2, join=True)


def test_prepared_engine_forward_hooks_are_preserved():
    """A wrapper exposing training_loss must still receive its forward hooks."""
    class Engine(LossModel):
        def forward(self, sample, **kwargs):
            self.forward_calls += 1
            return super().forward(sample, **kwargs)
    trainer = Wan22Trainer.__new__(Wan22Trainer)
    trainer.model = Engine()
    trainer.model.forward_calls = 0
    trainer.stage_profiler = SimpleNamespace(collecting=False)
    loss, _ = trainer._training_forward(torch.tensor(2.0), True)
    loss.backward()
    assert trainer.model.forward_calls == 1
    assert trainer.model.weight.grad.item() == 2.0

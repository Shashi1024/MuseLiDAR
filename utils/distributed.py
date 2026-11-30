"""Shared single-node PyTorch DistributedDataParallel (DDP) helpers for MuseLiDAR."""

import datetime
import os
import torch
import torch.distributed as dist


def init_distributed(timeout_minutes: int = 30) -> dict:
    """
    Initializes NCCL DDP process group when launched under `torchrun` (`WORLD_SIZE > 1`).
    Returns dict with keys: is_distributed, rank, local_rank, world_size, device.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP (WORLD_SIZE > 1) requires CUDA GPUs.")
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                timeout=datetime.timedelta(minutes=int(timeout_minutes)),
            )
        return {
            "is_distributed": True,
            "rank": rank,
            "local_rank": local_rank,
            "world_size": world_size,
            "device": torch.device("cuda", local_rank),
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return {
        "is_distributed": False,
        "rank": 0,
        "local_rank": 0,
        "world_size": 1,
        "device": device,
    }


def cleanup_distributed(is_distributed: bool):
    if is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def barrier(is_distributed: bool):
    if is_distributed and dist.is_initialized():
        dist.barrier()


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model


def reduce_sum_tensors(values: list[float], device: torch.device, is_distributed: bool) -> list[float]:
    """All-reduces a list of scalar floats by SUM across all DDP ranks."""
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if is_distributed and dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()

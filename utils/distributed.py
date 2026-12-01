"""Shared single-node PyTorch DistributedDataParallel (DDP) helpers for MuseLiDAR."""

import datetime
import os
import socket
import sys
import torch
import torch.distributed as dist


def require_cuda_device(device: torch.device, allow_cpu: bool = False):
    """Fail fast when CUDA is unavailable unless `--allow_cpu` is explicitly enabled."""
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError(
            f"CUDA GPU unavailable on {socket.gethostname()} "
            f"(torch.cuda.is_available()={torch.cuda.is_available()}, "
            f"device_count={torch.cuda.device_count()}). "
            "Refusing silent CPU fallback; pass --allow_cpu only for intentional CPU tests."
        )


def cli_cuda_preflight() -> int:
    """SLURM preflight check: logs CUDA device count/name and exits non-zero if unavailable."""
    avail = torch.cuda.is_available()
    count = torch.cuda.device_count() if avail else 0
    gpu_name = torch.cuda.get_device_name(0) if (avail and count >= 1) else "NONE"
    print(f"[CUDA Check] host={socket.gethostname()} available={avail} count={count} gpu={gpu_name}", flush=True)
    if not avail or count < 1:
        sys.stderr.write(
            f"ERROR: No working CUDA GPU detected by PyTorch on {socket.gethostname()} "
            f"(SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID', 'none')})!\n"
        )
        sys.exit(1)
    return count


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

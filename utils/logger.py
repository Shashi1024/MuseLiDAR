"""Fault-tolerant ExperimentLogger: W&B (online/offline), metrics.csv, summary.json, and checkpoints."""

import csv
import getpass
import json
import os
import socket
import warnings
import numpy as np
import torch

from data.dataset import NUSCENES_16_NAMES


def _sanitize_tls_env_for_compute_node():
    """Removes RHEL SSL_CERT_FILE inherited from ada-gw1 when running on Ubuntu compute nodes."""
    for var in ("SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS"):
        val = os.environ.get(var)
        if val and not os.path.exists(val):
            os.environ.pop(var, None)


def _atomic_write_json(path: str, payload: dict):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def _atomic_torch_save(payload: dict, path: str):
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


class ExperimentLogger:
    """
    Simultaneously logs epoch metrics and checkpoints to:
      1. Weights & Biases (`wandb`, automatic offline fallback if network/key unavailable)
      2. `outputs/<exp_name>/metrics.csv`
      3. `outputs/<exp_name>/summary.json`
      4. `outputs/<exp_name>/ckpts/latest.pth` and `outputs/<exp_name>/ckpts/best_miou.pth`
    """

    def __init__(
        self,
        exp_name: str,
        output_root: str = "outputs",
        metadata: dict | None = None,
        wandb_project: str = "MuseLiDAR",
        wandb_mode: str = "online",
        wandb_entity: str | None = None,
        class_names=None,
    ):
        self.exp_name = exp_name
        self.exp_dir = os.path.join(output_root, exp_name)
        self.ckpt_dir = os.path.join(self.exp_dir, "ckpts")
        os.makedirs(self.ckpt_dir, exist_ok=True)

        self.csv_path = os.path.join(self.exp_dir, "metrics.csv")
        self.summary_path = os.path.join(self.exp_dir, "summary.json")
        self.latest_ckpt_path = os.path.join(self.ckpt_dir, "latest.pth")
        self.best_ckpt_path = os.path.join(self.ckpt_dir, "best_miou.pth")

        self.class_names = list(class_names) if class_names is not None else list(NUSCENES_16_NAMES)
        self.metadata = dict(metadata) if metadata is not None else {}
        self.best_miou = -1.0
        self.best_acc = 0.0
        self.best_epoch = 0
        self.last_epoch = 0
        self.best_per_class_iou = None
        self.best_conf_mat = None

        self.csv_header = [
            "epoch",
            "lr",
            "train_loss",
            "val_loss",
            "val_acc",
            "val_miou",
        ] + [f"iou_{name}" for name in self.class_names]

        self.wandb_run = None
        self.effective_wandb_mode = wandb_mode
        self._init_wandb(wandb_project, wandb_mode, wandb_entity)
        self._write_summary()

    def _resolve_wandb_dir(self) -> str:
        env_dir = os.environ.get("WANDB_DIR")
        if env_dir:
            os.makedirs(env_dir, exist_ok=True)
            return env_dir
        user = getpass.getuser()
        scratch_dir = f"/scratch/{user}/.cache/wandb"
        if os.path.isdir("/scratch") and os.access("/scratch", os.W_OK):
            os.makedirs(scratch_dir, exist_ok=True)
            return scratch_dir
        local_dir = os.path.join(self.exp_dir, "wandb_cache")
        os.makedirs(local_dir, exist_ok=True)
        return local_dir

    def _init_wandb(self, project: str, mode: str, entity: str | None):
        if mode == "disabled":
            self.effective_wandb_mode = "disabled"
            return

        _sanitize_tls_env_for_compute_node()
        wandb_dir = self._resolve_wandb_dir()

        try:
            import wandb
        except ImportError:
            warnings.warn("wandb is not installed; continuing with CSV/JSON logging only.")
            self.effective_wandb_mode = "disabled"
            return

        # Try requested mode first (e.g. online); fall back to offline on any auth/network error.
        modes_to_try = [mode] if mode == "offline" else [mode, "offline"]
        for candidate_mode in modes_to_try:
            try:
                self.wandb_run = wandb.init(
                    project=project,
                    entity=entity,
                    name=self.exp_name,
                    config=self.metadata,
                    dir=wandb_dir,
                    mode=candidate_mode,
                    resume="allow",
                    reinit="finish_previous",
                    settings=wandb.Settings(init_timeout=30),
                )
                self.effective_wandb_mode = candidate_mode
                return
            except Exception as exc:
                warnings.warn(
                    f"wandb.init(mode='{candidate_mode}') failed ({type(exc).__name__}: {exc})."
                )
                self.wandb_run = None

        self.effective_wandb_mode = "disabled"

    def set_best_state(self, best_miou: float, best_epoch: int, best_acc: float = 0.0):
        """Restores tracked best metrics when resuming from an existing checkpoint."""
        self.best_miou = float(best_miou)
        self.best_epoch = int(best_epoch)
        self.best_acc = float(best_acc)

    def log_train_only(
        self,
        epoch: int,
        lr: float,
        train_loss: float,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler=None,
        scaler=None,
        extra_config: dict | None = None,
    ):
        """Logs a train-only epoch (when validation is skipped via --val_every) & saves latest.pth."""
        self.last_epoch = int(epoch)
        write_header = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        row = [int(epoch), f"{lr:.8e}", f"{train_loss:.6f}", "", "", ""] + [""] * len(self.class_names)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(self.csv_header)
            writer.writerow(row)

        ckpt_payload = {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_miou": float(self.best_miou),
            "best_acc": float(self.best_acc),
            "best_epoch": int(self.best_epoch),
            "val_miou": None,
            "val_acc": None,
            "confusion_matrix": None,
            "config": extra_config if extra_config is not None else self.metadata,
        }
        _atomic_torch_save(ckpt_payload, self.latest_ckpt_path)
        self._write_summary()

        if self.wandb_run is not None:
            try:
                self.wandb_run.log(
                    {"epoch": int(epoch), "lr": float(lr), "train/loss": float(train_loss)},
                    step=int(epoch),
                )
            except Exception as exc:
                warnings.warn(f"wandb.log failed on epoch {epoch}: {exc}")

    def log_epoch(
        self,
        epoch: int,
        lr: float,
        train_loss: float,
        val_loss: float,
        val_acc: float,
        val_miou: float,
        per_class_iou: np.ndarray,
        confusion_matrix: np.ndarray,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler=None,
        scaler=None,
        extra_config: dict | None = None,
    ) -> bool:
        """Logs epoch metrics to W&B, metrics.csv, summary.json, latest.pth, and best_miou.pth."""
        self.last_epoch = int(epoch)
        is_best = float(val_miou) > self.best_miou
        if is_best:
            self.best_miou = float(val_miou)
            self.best_acc = float(val_acc)
            self.best_epoch = int(epoch)
            self.best_per_class_iou = np.asarray(per_class_iou, dtype=np.float64).copy()
            self.best_conf_mat = np.asarray(confusion_matrix, dtype=np.int64).copy()

        # 1. Append metrics.csv
        write_header = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        row = [
            int(epoch),
            f"{lr:.8e}",
            f"{train_loss:.6f}",
            f"{val_loss:.6f}",
            f"{val_acc:.4f}",
            f"{val_miou:.4f}",
        ]
        for iou in per_class_iou:
            row.append("" if np.isnan(iou) else f"{float(iou):.4f}")

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(self.csv_header)
            writer.writerow(row)

        # 2. Save latest.pth & best_miou.pth atomically
        ckpt_payload = {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_miou": float(self.best_miou),
            "best_acc": float(self.best_acc),
            "best_epoch": int(self.best_epoch),
            "val_miou": float(val_miou),
            "val_acc": float(val_acc),
            "confusion_matrix": np.asarray(confusion_matrix, dtype=np.int64).tolist(),
            "config": extra_config if extra_config is not None else self.metadata,
        }
        _atomic_torch_save(ckpt_payload, self.latest_ckpt_path)
        if is_best:
            _atomic_torch_save(ckpt_payload, self.best_ckpt_path)

        # 3. Update summary.json
        self._write_summary(
            latest_per_class_iou=per_class_iou,
            latest_conf_mat=confusion_matrix,
        )

        # 4. Log to W&B safely
        if self.wandb_run is not None:
            wandb_payload = {
                "epoch": int(epoch),
                "lr": float(lr),
                "train/loss": float(train_loss),
                "val/loss": float(val_loss),
                "val/acc": float(val_acc),
                "val/miou": float(val_miou),
                "val/best_miou": float(self.best_miou),
            }
            for cls_name, iou in zip(self.class_names, per_class_iou):
                if not np.isnan(iou):
                    wandb_payload[f"val_iou/{cls_name}"] = float(iou)
            try:
                self.wandb_run.log(wandb_payload, step=int(epoch))
            except Exception as exc:
                warnings.warn(f"wandb.log failed on epoch {epoch}: {exc}")

        return is_best

    def _write_summary(self, latest_per_class_iou=None, latest_conf_mat=None):
        iou_src = (
            self.best_per_class_iou
            if self.best_per_class_iou is not None
            else latest_per_class_iou
        )
        mat_src = (
            self.best_conf_mat if self.best_conf_mat is not None else latest_conf_mat
        )

        per_class_dict = {}
        if iou_src is not None:
            for cls_name, val in zip(self.class_names, iou_src):
                per_class_dict[cls_name] = None if np.isnan(val) else round(float(val), 4)

        hardware = dict(self.metadata.get("hardware", {}))
        hardware.setdefault("hostname", socket.gethostname())
        hardware.setdefault("torch_version", torch.__version__)
        hardware.setdefault("cuda_version", torch.version.cuda)

        summary = {
            "exp_name": self.exp_name,
            "metadata": self.metadata,
            "hardware": hardware,
            "wandb_mode": self.effective_wandb_mode,
            "wandb_run_id": getattr(self.wandb_run, "id", None),
            "last_epoch": self.last_epoch,
            "best_epoch": self.best_epoch,
            "best_miou": None if self.best_miou < 0 else round(float(self.best_miou), 4),
            "best_acc": round(float(self.best_acc), 4) if self.best_epoch > 0 else None,
            "per_class_iou": per_class_dict,
            "confusion_matrix": mat_src.tolist() if mat_src is not None else None,
        }
        _atomic_write_json(self.summary_path, summary)

    def finish(self):
        if self.wandb_run is not None:
            try:
                self.wandb_run.summary["best_miou"] = self.best_miou
                self.wandb_run.summary["best_epoch"] = self.best_epoch
                self.wandb_run.finish()
            except Exception as exc:
                warnings.warn(f"wandb.finish warning: {exc}")
            finally:
                self.wandb_run = None

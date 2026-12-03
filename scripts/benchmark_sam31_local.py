"""Comprehensive 4-GPU Benchmark Suite for Local Meta SAM 3.1 Mask Caching.

Tests accuracy, tiny-object recall, temporal hotstart retention, bf16 vs fp16 on RTX 2080 Ti,
torch.compile overhead/speedup, SAM 3.1 Video Multiplex vs SAM 3 Image ViT-cached,
K=13 vs K=6 concept sets, multi-GPU sharding throughput, .npz compression footprint, and
MuseLiDAR cache compatibility.

Usage (via .venv_sam3 on a 4-GPU u22 compute node):
    .venv_sam3/bin/python -u scripts/benchmark_sam31_local.py \
        --dataroot "$DATA_DIR" \
        --cache_out_dir "$SCRATCH_BASE/sam31_bench_cache" \
        --report_dir outputs/sam31_benchmark_report
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.segmentation import slic

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.cache_sam31_local import (
    CORE_FG_CONCEPTS,
    DRIVING_CONCEPTS,
    build_sam31_video_predictor_configured,
    ensure_hf_token,
    load_scene_camera_clips_fast,
    merge_masks_smallest_first_with_slic,
    run_sam31_video_clip,
    run_sam3_image_clip,
)

TINY_FG_CONCEPTS = ("pedestrian", "motorcycle", "bicycle", "traffic cone")
FULL_TRAINVAL_PRETRAIN_IMAGES = 24109 * 6  # 600 pretrain scenes (~144,654 images)
PREVIEW_FRAME_INDICES = (0, 10, 25)


def query_visible_gpus() -> list[dict]:
    """Queries nvidia-smi for GPU model names, VRAM, and compute capability."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "vram_mb": int(float(parts[2])),
                        "compute_cap": parts[3],
                    }
                )
        return gpus
    except Exception:
        return []


def _reset_gpu_stats():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def _summarize_clip_run(
    tag: str,
    backend: str,
    frame_paths: list[str],
    per_frame_masks: list[list[np.ndarray]],
    per_concept_counts: dict[str, int],
    concepts: list[str],
    infer_s: float,
    build_s: float,
    peak_vram_mb: float,
    dtype_str: str,
    extra: dict | None = None,
    preview_save_dir: str | None = None,
) -> dict:
    """Computes rich accuracy, recall, coverage, temporal stability, and speed metrics."""
    n_frames = len(frame_paths)
    total_masks = sum(len(m) for m in per_frame_masks)
    early_masks = sum(len(m) for m in per_frame_masks[: min(15, n_frames)])
    late_masks = sum(len(m) for m in per_frame_masks[15:]) if n_frames > 15 else 0
    zero_mask_frames = sum(1 for m in per_frame_masks if len(m) == 0)
    tiny_fg_total = sum(int(per_concept_counts.get(c, 0)) for c in TINY_FG_CONCEPTS)

    covs = []
    region_counts = []
    for f_i, fpath in enumerate(frame_paths):
        with Image.open(fpath) as im:
            img_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        m_map, cov = merge_masks_smallest_first_with_slic(img_rgb, per_frame_masks[f_i])
        covs.append(float(cov))
        region_counts.append(int(m_map.max()) + 1)
        if preview_save_dir and f_i in PREVIEW_FRAME_INDICES:
            os.makedirs(preview_save_dir, exist_ok=True)
            np.save(os.path.join(preview_save_dir, f"{tag}_f{f_i:02d}.npy"), m_map)

    mean_cov_pct = 100.0 * float(np.mean(covs)) if covs else 0.0
    img_per_s = float(n_frames / max(infer_s, 1e-6))
    est_hours_4gpu = (FULL_TRAINVAL_PRETRAIN_IMAGES / max(img_per_s * 4.0, 1e-6)) / 3600.0
    est_hours_8gpu = est_hours_4gpu / 2.0

    rec = {
        "tag": tag,
        "status": "ok",
        "backend": backend,
        "dtype": dtype_str,
        "num_concepts": len(concepts),
        "num_frames": n_frames,
        "build_s": round(float(build_s), 2),
        "infer_s": round(float(infer_s), 2),
        "img_per_s": round(img_per_s, 3),
        "ms_per_img": round(1000.0 / max(img_per_s, 1e-6), 1),
        "peak_vram_mb": round(float(peak_vram_mb), 1),
        "total_masks": int(total_masks),
        "mean_masks_per_frame": round(total_masks / max(n_frames, 1), 2),
        "early_masks_f0_14": int(early_masks),
        "late_masks_f15_39": int(late_masks),
        "early_to_late_ratio": round(
            (early_masks / 15.0) / max(late_masks / max(n_frames - 15, 1), 1e-6),
            3,
        )
        if n_frames > 15
        else 1.0,
        "tiny_fg_masks": int(tiny_fg_total),
        "zero_mask_frames": int(zero_mask_frames),
        "sam_coverage_pct": round(mean_cov_pct, 2),
        "mean_regions_per_img": round(float(np.mean(region_counts)), 1),
        "est_full_144k_hours_4gpu": round(est_hours_4gpu, 2),
        "est_full_144k_hours_8gpu": round(est_hours_8gpu, 2),
        "per_concept_counts": {k: int(v) for k, v in per_concept_counts.items()},
    }
    if extra:
        rec.update(extra)
    print(
        f"[Bench] {tag:22s} | {img_per_s:5.2f} img/s | VRAM={peak_vram_mb:6.0f} MB | "
        f"masks/img={rec['mean_masks_per_frame']:5.2f} | f0-14={early_masks:4d} | tinyFG={tiny_fg_total:4d} | "
        f"cov={mean_cov_pct:5.1f}% | est_4gpu={est_hours_4gpu:5.1f}h",
        flush=True,
    )
    return rec


def _run_video_bench(
    tag: str,
    frame_paths: list[str],
    concepts: list[str],
    ckpt_path: str,
    dtype_str: str,
    hotstart_delay: int,
    recondition_every: int,
    score_thresh: float,
    compile_model: bool,
    preview_save_dir: str | None = None,
    predictor=None,
) -> tuple[dict, object]:
    """Runs one SAM 3.1 Video Multiplex config safely with peak VRAM and timing capture."""
    import torch

    own_predictor = predictor is None
    try:
        _reset_gpu_stats()
        t_build = time.perf_counter()
        if own_predictor:
            predictor = build_sam31_video_predictor_configured(
                dtype_str=dtype_str,
                hotstart_delay=hotstart_delay,
                recondition_every=recondition_every,
                score_thresh=score_thresh,
                compile_model=compile_model,
                use_fa3=False,
                checkpoint_path=ckpt_path,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        build_s = (time.perf_counter() - t_build) if own_predictor else 0.0

        _reset_gpu_stats()
        t_inf = time.perf_counter()
        per_frame_masks, per_concept_counts = run_sam31_video_clip(predictor, frame_paths, concepts)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_s = time.perf_counter() - t_inf
        peak_vram = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0

        rec = _summarize_clip_run(
            tag=tag,
            backend="sam31_video",
            frame_paths=frame_paths,
            per_frame_masks=per_frame_masks,
            per_concept_counts=per_concept_counts,
            concepts=concepts,
            infer_s=infer_s,
            build_s=build_s,
            peak_vram_mb=peak_vram,
            dtype_str=dtype_str,
            extra={
                "hotstart_delay": hotstart_delay,
                "recondition_every": recondition_every,
                "score_thresh": score_thresh,
                "compile": compile_model,
            },
            preview_save_dir=preview_save_dir,
        )
        return rec, predictor
    except Exception as exc:
        print(f"[Bench FAIL] {tag}: {exc}", flush=True)
        return {
            "tag": tag,
            "status": "error",
            "backend": "sam31_video",
            "dtype": dtype_str,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }, predictor


def _run_image_bench(
    tag: str,
    frame_paths: list[str],
    concepts: list[str],
    ckpt_path: str,
    dtype_str: str,
    score_thresh: float,
    compile_model: bool = False,
    preview_save_dir: str | None = None,
    img_model=None,
) -> tuple[dict, object]:
    """Runs one SAM 3 Image (Sam3Processor, cached ViT encoding per frame) config."""
    import torch
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    try:
        _reset_gpu_stats()
        t_build = time.perf_counter()
        own_model = img_model is None
        if own_model:
            img_model = build_sam3_image_model(checkpoint_path=ckpt_path, compile=bool(compile_model))
        processor = Sam3Processor(img_model, confidence_threshold=float(score_thresh))
        if compile_model and len(frame_paths) > 0:
            # Warm up torch.compile graphs on 2 frames x 2 prompts so infer_s reflects steady state.
            run_sam3_image_clip(processor, frame_paths[:2], concepts[:2], dtype_str=dtype_str)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        build_s = (time.perf_counter() - t_build) if own_model else 0.0

        _reset_gpu_stats()
        t_inf = time.perf_counter()
        per_frame_masks, per_concept_counts = run_sam3_image_clip(
            processor, frame_paths, concepts, dtype_str=dtype_str
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        infer_s = time.perf_counter() - t_inf
        peak_vram = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if torch.cuda.is_available() else 0.0

        rec = _summarize_clip_run(
            tag=tag,
            backend="sam3_image",
            frame_paths=frame_paths,
            per_frame_masks=per_frame_masks,
            per_concept_counts=per_concept_counts,
            concepts=concepts,
            infer_s=infer_s,
            build_s=build_s,
            peak_vram_mb=peak_vram,
            dtype_str=dtype_str,
            extra={"score_thresh": score_thresh, "compile": bool(compile_model)},
            preview_save_dir=preview_save_dir,
        )
        return rec, img_model
    except Exception as exc:
        print(f"[Bench FAIL] {tag}: {exc}", flush=True)
        return {
            "tag": tag,
            "status": "error",
            "backend": "sam3_image",
            "dtype": dtype_str,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }, img_model


def _free_model(obj):
    if obj is None:
        return
    if hasattr(obj, "bf16_context") and obj.bf16_context is not None:
        try:
            obj.bf16_context.__exit__(None, None, None)
        except Exception:
            pass
    del obj
    _reset_gpu_stats()


def resolve_visible_gpu_tokens(gpus: list[dict]) -> list[str]:
    """Returns exact CUDA_VISIBLE_DEVICES tokens for each allocated GPU slot."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        toks = [t.strip() for t in cvd.split(",") if t.strip()]
        if toks:
            return toks
    if gpus:
        return [str(g["index"]) for g in gpus]
    return ["0"]


def run_worker(worker_id: int, spec_path: str, out_json: str, preview_dir: str):
    """Runs isolated benchmark experiments assigned to GPU worker `worker_id`."""
    ensure_hf_token()
    with open(spec_path, "r") as f:
        spec = json.load(f)
    frame_paths = spec["frame_paths"]
    ckpt_sam31 = spec["ckpt_sam31"]
    ckpt_sam3 = spec["ckpt_sam3"]
    results = []

    if worker_id == 0:
        r1, pred = _run_video_bench(
            tag="v31_default_k13",
            frame_paths=frame_paths,
            concepts=DRIVING_CONCEPTS,
            ckpt_path=ckpt_sam31,
            dtype_str="bfloat16",
            hotstart_delay=15,
            recondition_every=16,
            score_thresh=0.40,
            compile_model=False,
            preview_save_dir=preview_dir,
        )
        results.append(r1)
        if pred is not None:
            r2, pred = _run_video_bench(
                tag="v31_default_k6_fg",
                frame_paths=frame_paths,
                concepts=CORE_FG_CONCEPTS,
                ckpt_path=ckpt_sam31,
                dtype_str="bfloat16",
                hotstart_delay=15,
                recondition_every=16,
                score_thresh=0.40,
                compile_model=False,
                predictor=pred,
            )
            results.append(r2)
        _free_model(pred)

    elif worker_id == 1:
        r1, pred_bf = _run_video_bench(
            tag="v31_tuned_bf16",
            frame_paths=frame_paths,
            concepts=DRIVING_CONCEPTS,
            ckpt_path=ckpt_sam31,
            dtype_str="bfloat16",
            hotstart_delay=0,
            recondition_every=4,
            score_thresh=0.40,
            compile_model=False,
            preview_save_dir=preview_dir,
        )
        results.append(r1)
        _free_model(pred_bf)

        r2, pred_fp = _run_video_bench(
            tag="v31_tuned_fp16",
            frame_paths=frame_paths,
            concepts=DRIVING_CONCEPTS,
            ckpt_path=ckpt_sam31,
            dtype_str="float16",
            hotstart_delay=0,
            recondition_every=4,
            score_thresh=0.40,
            compile_model=False,
            preview_save_dir=preview_dir,
        )
        results.append(r2)
        _free_model(pred_fp)

    elif worker_id == 2:
        r1, img_m = _run_image_bench(
            tag="sam3_img_s050_bf16",
            frame_paths=frame_paths,
            concepts=DRIVING_CONCEPTS,
            ckpt_path=ckpt_sam3,
            dtype_str="bfloat16",
            score_thresh=0.50,
            preview_save_dir=preview_dir,
        )
        results.append(r1)
        r2, img_m = _run_image_bench(
            tag="sam3_img_s035_bf16",
            frame_paths=frame_paths,
            concepts=DRIVING_CONCEPTS,
            ckpt_path=ckpt_sam3,
            dtype_str="bfloat16",
            score_thresh=0.35,
            preview_save_dir=preview_dir,
            img_model=img_m,
        )
        results.append(r2)
        r3, img_m = _run_image_bench(
            tag="sam3_img_s035_fp16",
            frame_paths=frame_paths,
            concepts=DRIVING_CONCEPTS,
            ckpt_path=ckpt_sam3,
            dtype_str="float16",
            score_thresh=0.35,
            preview_save_dir=preview_dir,
            img_model=img_m,
        )
        results.append(r3)
        r4, img_m = _run_image_bench(
            tag="sam3_img_s035_k6_fp16",
            frame_paths=frame_paths,
            concepts=CORE_FG_CONCEPTS,
            ckpt_path=ckpt_sam3,
            dtype_str="float16",
            score_thresh=0.35,
            img_model=img_m,
        )
        results.append(r4)
        _free_model(img_m)

    elif worker_id == 3:
        r1, img_c = _run_image_bench(
            tag="sam3_img_comp_fp16",
            frame_paths=frame_paths,
            concepts=DRIVING_CONCEPTS,
            ckpt_path=ckpt_sam3,
            dtype_str="float16",
            score_thresh=0.35,
            compile_model=True,
            preview_save_dir=preview_dir,
        )
        results.append(r1)
        _free_model(img_c)

        r2, pred_r2 = _run_video_bench(
            tag="v31_recond2_s035",
            frame_paths=frame_paths,
            concepts=DRIVING_CONCEPTS,
            ckpt_path=ckpt_sam31,
            dtype_str="bfloat16",
            hotstart_delay=0,
            recondition_every=2,
            score_thresh=0.35,
            compile_model=False,
            preview_save_dir=preview_dir,
        )
        results.append(r2)
        _free_model(pred_r2)

    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)


def _colorize_mask_overlay(img_rgb: np.ndarray, m_map: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    """Deterministic colorful region overlay with crisp boundaries for visual grid inspection."""
    rng = np.random.default_rng(42)
    max_id = int(m_map.max())
    palette = rng.integers(30, 255, size=(max(max_id + 1, 1), 3), dtype=np.uint8)
    color_mask = palette[np.clip(m_map, 0, max(max_id, 0))]
    blend = ((1.0 - alpha) * img_rgb.astype(np.float32) + alpha * color_mask.astype(np.float32)).astype(np.uint8)
    edges = np.zeros(m_map.shape, dtype=bool)
    edges[1:, :] |= m_map[1:, :] != m_map[:-1, :]
    edges[:, 1:] |= m_map[:, 1:] != m_map[:, :-1]
    blend[edges] = np.array([255, 255, 255], dtype=np.uint8)
    return blend


def generate_visual_comparison_grid(frame_paths: list[str], preview_dir: str, out_png: str):
    """Generates side-by-side SLIC vs Default SAM 3.1 vs Tuned SAM 3.1 vs SAM 3 Image grid."""
    columns = [
        ("SLIC-150 (ScaLR)", None),
        ("SAM 3.1 Video Default\n(h=15, r=16)", "v31_default_k13"),
        ("SAM 3.1 Video Tuned\n(h=0, r=4, bf16)", "v31_tuned_bf16"),
        ("SAM 3 Image Cached\n(score=0.35)", "sam3_img_s035_bf16"),
    ]
    n_rows = len(PREVIEW_FRAME_INDICES)
    n_cols = len(columns)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.8 * n_cols, 3.0 * n_rows), dpi=180)
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for r_i, f_idx in enumerate(PREVIEW_FRAME_INDICES):
        with Image.open(frame_paths[f_idx]) as im:
            img_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        for c_i, (col_title, tag) in enumerate(columns):
            ax = axes[r_i, c_i]
            if tag is None:
                m_map = slic(img_rgb, n_segments=150, compactness=15.0, start_label=0).astype(np.int16)
                vis = _colorize_mask_overlay(img_rgb, m_map, alpha=0.42)
                sub = f"G={int(m_map.max()) + 1} (SLIC only)"
            else:
                npy_path = os.path.join(preview_dir, f"{tag}_f{f_idx:02d}.npy")
                if os.path.isfile(npy_path):
                    m_map = np.load(npy_path)
                    vis = _colorize_mask_overlay(img_rgb, m_map, alpha=0.48)
                    sub = f"G={int(m_map.max()) + 1}"
                else:
                    vis = img_rgb
                    sub = "N/A (failed)"
            ax.imshow(vis)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(f"{col_title}\nFrame {f_idx} | {sub}", fontsize=9, fontweight="bold")
            else:
                ax.set_title(f"Frame {f_idx} | {sub}", fontsize=9)
    fig.suptitle("SAM 3.1 Local Mask Caching Ablation (nuScenes v1.0-trainval CAM_FRONT)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png)
    plt.close(fig)


def generate_summary_charts(records: list[dict], shard_info: dict, out_png: str):
    """Creates 3-panel bar charts for tiny-object recall, coverage/VRAM, and 4-GPU speedup."""
    ok_recs = [r for r in records if r.get("status") == "ok"]
    if not ok_recs:
        return
    tags = [r["tag"] for r in ok_recs]
    x = np.arange(len(tags))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)
    axes[0].bar(x - 0.18, [r["mean_masks_per_frame"] for r in ok_recs], width=0.35, label="Total Masks/img", color="#2563eb")
    axes[0].bar(x + 0.18, [r["tiny_fg_masks"] / max(r["num_frames"], 1) for r in ok_recs], width=0.35, label="Tiny FG/img", color="#f97316")
    axes[0].set_title("Object Recall (All vs Tiny FG)", fontweight="bold")
    axes[0].set_xticks(x, tags, rotation=32, ha="right", fontsize=8)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    ax1 = axes[1]
    ax1.bar(x, [r["sam_coverage_pct"] for r in ok_recs], width=0.55, color="#16a34a", label="SAM Coverage %")
    ax1.set_ylabel("SAM Coverage (%)", color="#16a34a")
    ax1.set_ylim(0, 105)
    ax1.set_xticks(x, tags, rotation=32, ha="right", fontsize=8)
    ax1.set_title("Pixel Coverage & Peak VRAM", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1_r = ax1.twinx()
    ax1_r.plot(x, [r["peak_vram_mb"] for r in ok_recs], color="#dc2626", marker="o", lw=1.8, label="Peak VRAM (MB)")
    ax1_r.set_ylabel("Peak VRAM (MB)", color="#dc2626")

    axes[2].bar(x, [r["est_full_144k_hours_4gpu"] for r in ok_recs], width=0.55, color="#7c3aed", label="4-GPU Extrap (h)")
    if shard_info.get("status") == "ok":
        axes[2].axhline(
            shard_info["est_full_144k_hours_4gpu"],
            color="#0f172a",
            ls="--",
            lw=1.4,
            label=f"Measured 4-GPU Shard: {shard_info['est_full_144k_hours_4gpu']:.1f}h",
        )
    axes[2].set_title("Est. Full Pretrain Cache Time (144,654 imgs, 4 GPUs)", fontweight="bold")
    axes[2].set_ylabel("Hours (4 GPUs)")
    axes[2].set_xticks(x, tags, rotation=32, ha="right", fontsize=8)
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _select_phase2_config(records: list[dict]) -> dict:
    """Chooses best practical K=13 Phase 1 winner (prefers SAM 3.1 Video if <=24h on 4 GPUs, else fastest high-recall)."""
    cands = [
        r for r in records
        if r.get("status") == "ok"
        and r.get("num_concepts", 0) >= len(DRIVING_CONCEPTS)
        and r.get("est_full_144k_hours_4gpu", 999.0) <= 30.0
    ]
    vid_fast = [r for r in cands if r.get("backend") == "sam31_video" and r.get("hotstart_delay", 15) == 0]
    if vid_fast:
        return max(vid_fast, key=lambda r: (r.get("tiny_fg_masks", 0), r.get("img_per_s", 0.0)))
    if cands:
        return max(cands, key=lambda r: (round(r.get("tiny_fg_masks", 0) * 1.5 + r.get("sam_coverage_pct", 0.0), 1), r.get("img_per_s", 0.0)))
    return {
        "tag": "fallback_sam3_img_fp16",
        "backend": "sam3_image",
        "dtype": "float16",
        "score_thresh": 0.35,
        "compile": False,
        "hotstart_delay": 0,
        "recondition_every": 4,
    }


def run_sharded_caching_benchmark(args, gpus: list[dict], gpu_tokens: list[str], records: list[dict]) -> dict:
    """Runs Phase 2: Real 4-GPU concurrent `cache_sam31_local.py` across 4 scenes (6 cameras each)."""
    n_shards = min(args.num_gpus, max(len(gpu_tokens), 1))
    os.makedirs(args.cache_out_dir, exist_ok=True)
    # Remove any pre-existing files in bench cache dir so throughput measurement isn't skewed by skip.
    for fn in os.listdir(args.cache_out_dir):
        if fn.endswith(".npz"):
            os.remove(os.path.join(args.cache_out_dir, fn))

    p2_cfg = _select_phase2_config(records)
    print("\n" + "=" * 88, flush=True)
    print(
        f"PHASE 2: {n_shards}-GPU Concurrent Sharded Caching ({args.shard_scenes} scenes x 6 cams | "
        f"selected={p2_cfg['tag']} backend={p2_cfg['backend']} dtype={p2_cfg['dtype']} "
        f"score={p2_cfg.get('score_thresh', 0.4)} compile={p2_cfg.get('compile', False)})",
        flush=True,
    )
    print("=" * 88, flush=True)

    t0 = time.perf_counter()
    procs = []
    for s_id in range(n_shards):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_tokens[s_id % len(gpu_tokens)]
        cmd = [
            sys.executable,
            "-u",
            os.path.join(REPO_ROOT, "scripts", "cache_sam31_local.py"),
            "--version", "v1.0-trainval",
            "--split", "pretrain",
            "--dataroot", args.dataroot,
            "--out_dir", args.cache_out_dir,
            "--backend", str(p2_cfg["backend"]),
            "--dtype", str(p2_cfg["dtype"]),
            "--hotstart_delay", str(p2_cfg.get("hotstart_delay", 0)),
            "--recondition_every", str(p2_cfg.get("recondition_every", 4)),
            "--score_thresh", str(p2_cfg.get("score_thresh", 0.35)),
            "--num_shards", str(n_shards),
            "--shard_id", str(s_id),
            "--max_scenes", str(args.shard_scenes),
        ]
        if p2_cfg.get("compile", False):
            cmd.append("--compile")
        procs.append((s_id, subprocess.Popen(cmd, env=env)))

    failures = []
    for s_id, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failures.append({"shard_id": s_id, "returncode": rc})

    wall_s = time.perf_counter() - t0
    npz_files = [f for f in os.listdir(args.cache_out_dir) if f.endswith(".npz")]
    total_bytes = sum(os.path.getsize(os.path.join(args.cache_out_dir, f)) for f in npz_files)
    kb_per_img = (total_bytes / 1024.0) / max(len(npz_files), 1)
    est_total_gb = (kb_per_img * FULL_TRAINVAL_PRETRAIN_IMAGES) / (1024.0 ** 2)

    # Validate MuseLiDAR .npz schema on up to 60 files and summarize per-camera size/regions
    n_valid = 0
    per_cam_stats: dict[str, dict] = {}
    for fn in npz_files[:60]:
        cam = fn.split("_", 1)[1].replace(".npz", "") if "_" in fn else "UNKNOWN"
        fpath = os.path.join(args.cache_out_dir, fn)
        with np.load(fpath) as d:
            m = d["mask"]
            assert m.dtype == np.int16 and m.ndim == 2 and int(m.min()) >= 0
            n_valid += 1
            st = per_cam_stats.setdefault(cam, {"count": 0, "sum_regions": 0, "sum_kb": 0.0})
            st["count"] += 1
            st["sum_regions"] += int(m.max()) + 1
            st["sum_kb"] += os.path.getsize(fpath) / 1024.0
    per_cam_summary = {
        cam: {
            "checked": st["count"],
            "mean_regions": round(st["sum_regions"] / max(st["count"], 1), 1),
            "mean_kb": round(st["sum_kb"] / max(st["count"], 1), 2),
        }
        for cam, st in sorted(per_cam_stats.items())
    }

    agg_img_s = len(npz_files) / max(wall_s, 1e-6)
    est_hours_4gpu = (FULL_TRAINVAL_PRETRAIN_IMAGES / max((agg_img_s / n_shards) * 4.0, 1e-6)) / 3600.0
    est_hours_8gpu = est_hours_4gpu / 2.0

    info = {
        "status": "ok" if not failures and len(npz_files) > 0 else "error",
        "selected_config": p2_cfg["tag"],
        "num_shards": n_shards,
        "scenes_cached": args.shard_scenes,
        "num_npz_written": len(npz_files),
        "schema_checked": n_valid,
        "wall_s": round(wall_s, 2),
        "aggregate_img_per_s": round(agg_img_s, 3),
        "per_gpu_img_per_s": round(agg_img_s / max(n_shards, 1), 3),
        "kb_per_img": round(kb_per_img, 2),
        "est_full_144k_disk_gb": round(est_total_gb, 2),
        "est_full_144k_hours_4gpu": round(est_hours_4gpu, 2),
        "est_full_144k_hours_8gpu": round(est_hours_8gpu, 2),
        "per_cam_sample_stats": per_cam_summary,
        "failures": failures,
    }
    print(
        f"[Phase 2] Wrote {len(npz_files)} .npz files in {wall_s:.1f}s | "
        f"{agg_img_s:.2f} img/s ({n_shards} GPUs) | {kb_per_img:.1f} KB/img (~{est_total_gb:.2f} GB full) | "
        f"Est 144k: {est_hours_4gpu:.1f}h (4 GPUs) / {est_hours_8gpu:.1f}h (8 GPUs)",
        flush=True,
    )
    return info


def main():
    p = argparse.ArgumentParser(description="4-GPU Benchmark Suite for Local SAM 3.1 Caching")
    p.add_argument("--dataroot", type=str, default=None)
    p.add_argument("--cache_out_dir", type=str, default=None)
    p.add_argument("--report_dir", type=str, default="outputs/sam31_benchmark_report")
    p.add_argument("--num_gpus", type=int, default=4)
    p.add_argument("--shard_scenes", type=int, default=4, help="Scenes for Phase 2 multi-GPU sharding test")
    p.add_argument("--worker", type=int, default=None, help="Internal worker mode for single-GPU isolation")
    p.add_argument("--spec_path", type=str, default=None)
    p.add_argument("--worker_out", type=str, default=None)
    p.add_argument("--preview_dir", type=str, default=None)
    args = p.parse_args()

    if args.worker is not None:
        run_worker(args.worker, args.spec_path, args.worker_out, args.preview_dir)
        return

    ensure_hf_token()
    user = os.environ.get("USER", "user")
    if args.dataroot is None:
        for cand in (f"/ssd_scratch/{user}/datasets/nuscenes", f"/scratch/{user}/datasets/nuscenes"):
            if os.path.isdir(cand):
                args.dataroot = cand
                break
    if not args.dataroot or not os.path.isdir(args.dataroot):
        raise FileNotFoundError(f"nuScenes v1.0-trainval dataroot not found: {args.dataroot}")
    if args.cache_out_dir is None:
        base = f"/ssd_scratch/{user}" if os.path.isdir(f"/ssd_scratch/{user}") else f"/scratch/{user}"
        args.cache_out_dir = os.path.join(base, "sam31_bench_cache")

    os.makedirs(args.report_dir, exist_ok=True)
    preview_dir = os.path.join(args.report_dir, "_previews")
    os.makedirs(preview_dir, exist_ok=True)

    gpus = query_visible_gpus()
    gpu_tokens = resolve_visible_gpu_tokens(gpus)
    print("=" * 88, flush=True)
    print(f"Visible GPUs ({len(gpus)}): {gpus} | tokens={gpu_tokens}", flush=True)
    print("Pre-downloading Meta SAM 3.1 & SAM 3 checkpoints once into HF_HOME before GPU fan-out...", flush=True)
    from sam3.model_builder import download_ckpt_from_hf

    ckpt_sam31 = download_ckpt_from_hf(version="sam3.1")
    ckpt_sam3 = download_ckpt_from_hf(version="sam3")
    print(f"Checkpoints ready:\n  SAM 3.1: {ckpt_sam31}\n  SAM 3  : {ckpt_sam3}", flush=True)

    train_scenes, split_hash, clips = load_scene_camera_clips_fast(
        args.dataroot, version="v1.0-trainval", split="pretrain", cam_names=("CAM_FRONT",)
    )
    bench_clip = clips[0]
    frame_paths = [fp for _, fp in bench_clip["frames"]]
    spec_path = os.path.join(args.report_dir, "bench_spec.json")
    with open(spec_path, "w") as f:
        json.dump(
            {
                "scene_name": bench_clip["scene_name"],
                "cam_name": bench_clip["cam_name"],
                "split_hash": split_hash,
                "num_frames": len(frame_paths),
                "frame_paths": frame_paths,
                "ckpt_sam31": ckpt_sam31,
                "ckpt_sam3": ckpt_sam3,
            },
            f,
            indent=2,
        )

    print(
        f"\nPHASE 1: Parallel 4-GPU Ablation on Scene 0 ({bench_clip['scene_name']} CAM_FRONT, "
        f"{len(frame_paths)} frames, split_hash={split_hash})",
        flush=True,
    )
    print("-" * 88, flush=True)

    active_workers = min(4, max(len(gpu_tokens), 1))
    worker_procs = []
    worker_outs = []
    for w_id in range(4):
        gpu_tok = gpu_tokens[w_id % active_workers]
        w_out = os.path.join(args.report_dir, f"worker_{w_id}.json")
        worker_outs.append(w_out)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_tok
        cmd = [
            sys.executable,
            "-u",
            os.path.abspath(__file__),
            "--worker", str(w_id),
            "--spec_path", spec_path,
            "--worker_out", w_out,
            "--preview_dir", preview_dir,
        ]
        p_sub = subprocess.Popen(cmd, env=env)
        worker_procs.append((w_id, p_sub))
        # If fewer than 4 physical GPUs exist (unexpected), run sequentially rather than colliding VRAM.
        if active_workers < 4:
            p_sub.wait()

    for w_id, p_sub in worker_procs:
        if p_sub.poll() is None:
            p_sub.wait()

    records = []
    for w_out in worker_outs:
        if os.path.isfile(w_out):
            with open(w_out, "r") as f:
                records.extend(json.load(f))

    shard_info = run_sharded_caching_benchmark(args, gpus, gpu_tokens, records)

    grid_png = os.path.join(args.report_dir, "sam31_comparison_grid.png")
    charts_png = os.path.join(args.report_dir, "sam31_benchmark_charts.png")
    generate_visual_comparison_grid(frame_paths, preview_dir, grid_png)
    generate_summary_charts(records, shard_info, charts_png)

    # Recommend highest-recall SAM 3.1/SAM 3 config that fits VRAM and practical walltime.
    ok_recs = [r for r in records if r.get("status") == "ok" and r.get("num_concepts", 0) >= len(DRIVING_CONCEPTS)]
    ranked = sorted(
        ok_recs,
        key=lambda r: (
            round(r.get("tiny_fg_masks", 0) * 2.0 + r.get("mean_masks_per_frame", 0) * 10.0 + r.get("sam_coverage_pct", 0), 2),
            r.get("img_per_s", 0.0),
        ),
        reverse=True,
    )
    summary = {
        "gpus": gpus,
        "bench_scene": bench_clip["scene_name"],
        "bench_frames": len(frame_paths),
        "phase1_ablations": records,
        "phase2_sharded_caching": shard_info,
        "recommended_top3": [r["tag"] for r in ranked[:3]],
        "artifacts": {
            "comparison_grid": grid_png,
            "summary_charts": charts_png,
            "sample_cache_dir": args.cache_out_dir,
        },
    }
    summary_json = os.path.join(args.report_dir, "benchmark_summary.json")
    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 88, flush=True)
    print("FINAL SAM 3.1 BENCHMARK SUMMARY TABLE", flush=True)
    print("=" * 88, flush=True)
    print(f"{'Tag':22s} | {'Status':6s} | {'img/s':6s} | {'VRAM(MB)':8s} | {'Masks/img':9s} | {'f0-14':5s} | {'TinyFG':6s} | {'Cov%':6s} | {'4GPU Est':8s}")
    print("-" * 88)
    for r in records:
        if r.get("status") != "ok":
            print(f"{r['tag']:22s} | ERROR  | {r.get('error', '')[:55]}")
            continue
        print(
            f"{r['tag']:22s} | OK     | {r['img_per_s']:6.2f} | {r['peak_vram_mb']:8.0f} | "
            f"{r['mean_masks_per_frame']:9.2f} | {r['early_masks_f0_14']:5d} | {r['tiny_fg_masks']:6d} | "
            f"{r['sam_coverage_pct']:6.1f} | {r['est_full_144k_hours_4gpu']:7.1f}h"
        )
    print(f"\nTop Quality/Speed Candidates: {summary['recommended_top3']}", flush=True)
    print(f"Saved report JSON & plots to: {args.report_dir}", flush=True)


if __name__ == "__main__":
    main()

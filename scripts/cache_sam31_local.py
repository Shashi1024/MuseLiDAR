"""Local GPU sharded SAM 3.1 / SAM 3 mask caching for MuseLiDAR (no API costs)."""

import argparse
from contextlib import nullcontext
import inspect
import json
import os
import sys
import tarfile
import tempfile
import time
import numpy as np
from PIL import Image
from skimage.segmentation import slic
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from data.dataset import CAM_NAMES
from data.splits import LOCKED_SPLIT_HASHES, SLIDR_CUSTOM_SPLIT, compute_split_hash


DRIVING_CONCEPTS = [
    "car",
    "truck",
    "bus",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic cone",
    "barrier",
    "road",
    "sidewalk",
    "terrain",
    "building",
    "vegetation",
]

CORE_FG_CONCEPTS = ["car", "truck", "bus", "pedestrian", "motorcycle", "bicycle"]


def ensure_hf_token() -> str | None:
    """Propagates HF token from env / ~/.hf_token / ~/.cache/huggingface/token cleanly."""
    for env_k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_k, "").strip()
        if val:
            os.environ["HF_TOKEN"] = val
            return val
    for path in (
        os.path.join(os.environ.get("HF_HOME", ""), "token"),
        os.path.expanduser("~/.cache/huggingface/token"),
        os.path.expanduser("~/.hf_token"),
    ):
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                val = f.read().strip()
            if val:
                os.environ["HF_TOKEN"] = val
                return val
    return None


def load_scene_camera_clips_fast(
    dataroot: str,
    version: str = "v1.0-trainval",
    split: str = "pretrain",
    cam_names=CAM_NAMES,
):
    """
    Loads scene-grouped, chronologically ordered camera clips directly from nuScenes JSON tables
    in <1s / ~300 MB RAM (avoiding 8.4 GB full NuScenes annotation load), verifying split_hash.
    """
    from nuscenes.utils.splits import create_splits_scenes

    tbl_dir = os.path.join(dataroot, version)
    with open(os.path.join(tbl_dir, "scene.json"), "r", encoding="utf-8") as f:
        scenes = json.load(f)
    with open(os.path.join(tbl_dir, "sample.json"), "r", encoding="utf-8") as f:
        samples = json.load(f)
    with open(os.path.join(tbl_dir, "sample_data.json"), "r", encoding="utf-8") as f:
        sample_datas = json.load(f)

    official = create_splits_scenes()
    present = {s["name"] for s in scenes}
    if split == "mini":
        train_scenes = [s for s in official["mini_train"] if s in present]
        val_scenes = [s for s in official["mini_val"] if s in present]
    elif split == "pretrain":
        custom_set = set(SLIDR_CUSTOM_SPLIT)
        train_scenes = [s for s in official["train"] if s in present and s not in custom_set]
        val_scenes = [s for s in SLIDR_CUSTOM_SPLIT if s in present]
    elif split == "100pct":
        train_scenes = [s for s in official["train"] if s in present]
        val_scenes = [s for s in official["val"] if s in present]
    else:
        raise ValueError(f"Unsupported split '{split}' for fast clip loader")

    split_hash = compute_split_hash(train_scenes, val_scenes)
    expected = LOCKED_SPLIT_HASHES.get((version, split))
    if expected is not None and split_hash != expected:
        raise AssertionError(f"Split hash mismatch for ({version}, {split}): {split_hash} != {expected}")

    sample_by_tok = {s["token"]: s for s in samples}
    sd_by_tok = {sd["token"]: sd for sd in sample_datas}
    sd_by_sample_cam = {}
    for sd in sample_datas:
        if sd.get("is_key_frame") and sd["sample_token"] in sample_by_tok:
            chan = sd.get("channel")
            if not chan:
                fn = sd["filename"]
                for c in cam_names:
                    if f"/{c}/" in fn or f"__{c}__" in fn:
                        chan = c
                        break
            if chan in cam_names:
                sd_by_sample_cam[(sd["sample_token"], chan)] = sd

    # Walk linked list first_sample_token -> next for exact chronological scene frame order
    scene_by_name = {s["name"]: s for s in scenes}
    clips = []
    for s_name in train_scenes:
        sc = scene_by_name[s_name]
        ordered_samples = []
        tok = sc["first_sample_token"]
        while tok:
            smp = sample_by_tok[tok]
            ordered_samples.append(smp)
            tok = smp["next"]
        for cam_name in cam_names:
            frames = []
            for smp in ordered_samples:
                sd = sd_by_sample_cam[(smp["token"], cam_name)]
                frames.append((smp["token"], os.path.join(dataroot, sd["filename"])))
            clips.append({"scene_name": s_name, "cam_name": cam_name, "frames": frames})

    return train_scenes, split_hash, clips


def merge_masks_smallest_first_with_slic(
    img_rgb: np.ndarray,
    raw_masks: list[np.ndarray],
    slic_segments: int = 150,
    slic_compactness: float = 15.0,
) -> tuple[np.ndarray, float]:
    """Merges boolean SAM masks smallest-area-first, fills unclaimed pixels via SLIC, returns (int16 map, sam_coverage)."""
    H, W = img_rgb.shape[:2]
    m_map = np.full((H, W), -1, dtype=np.int32)
    ordered = sorted((m for m in raw_masks if m is not None and m.any()), key=lambda m: int(m.sum()))
    next_id = 0
    for m in ordered:
        claim = (m_map == -1) & m
        if claim.any():
            m_map[claim] = next_id
            next_id += 1

    sam_coverage = float((m_map >= 0).mean())
    empty = m_map == -1
    if empty.any():
        slic_bg = slic(
            img_rgb,
            n_segments=int(slic_segments),
            compactness=float(slic_compactness),
            start_label=0,
        )
        _, inv = np.unique(slic_bg[empty], return_inverse=True)
        m_map[empty] = next_id + inv

    if m_map.max() >= np.iinfo(np.int16).max:
        raise ValueError(f"Region count {m_map.max() + 1} exceeds int16 limit")
    return m_map.astype(np.int16), sam_coverage


def build_sam31_video_predictor_configured(
    dtype_str: str = "bfloat16",
    hotstart_delay: int = 0,
    recondition_every: int = 4,
    score_thresh: float = 0.4,
    compile_model: bool = False,
    use_fa3: bool = False,
    checkpoint_path: str | None = None,
):
    """Builds SAM 3.1 Object Multiplex predictor configured for Ada HPC (2080 Ti / 3080)."""
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=checkpoint_path,
        use_fa3=bool(use_fa3),
        use_rope_real=True,
        compile=bool(compile_model),
        warm_up=bool(compile_model),
    )
    predictor.default_output_prob_thresh = float(score_thresh)
    dm = predictor.model
    orig_init_state = dm.init_state
    accepted_init = set(inspect.signature(orig_init_state).parameters.keys())
    if "offload_state_to_cpu" not in accepted_init or "video_loader_type" not in accepted_init:
        def _compat_init_state(*args, **kwargs):
            filtered = {k: v for k, v in kwargs.items() if k in accepted_init}
            return orig_init_state(*args, **filtered)

        dm.init_state = _compat_init_state

    dm.score_threshold_detection = float(score_thresh)
    dm.hotstart_delay = int(hotstart_delay)
    dm.recondition_every_nth_frame = int(recondition_every)
    if hotstart_delay == 0:
        dm.hotstart_unmatch_thresh = 0
        dm.hotstart_dup_thresh = 0
        dm.masklet_confirmation_enable = False

    if dtype_str == "float16":
        if hasattr(predictor, "bf16_context") and predictor.bf16_context is not None:
            predictor.bf16_context.__exit__(None, None, None)
        predictor.bf16_context = torch.autocast(device_type="cuda", dtype=torch.float16)
        predictor.bf16_context.__enter__()
        orig_add_prompt = dm.add_prompt

        def _fp16_add_prompt(*args, **kwargs):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                return orig_add_prompt(*args, **kwargs)

        dm.add_prompt = _fp16_add_prompt
    return predictor


def run_sam31_video_clip(
    predictor,
    frame_paths: list[str],
    concepts: list[str],
) -> tuple[list[list[np.ndarray]], dict]:
    """Runs SAM 3.1 Multiplex Video tracking across one chronological clip for all `concepts`."""
    T = len(frame_paths)
    per_frame_masks: list[list[np.ndarray]] = [[] for _ in range(T)]
    per_concept_counts: dict[str, int] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for f_idx, src in enumerate(frame_paths):
            os.symlink(os.path.abspath(src), os.path.join(tmpdir, f"{f_idx:05d}.jpg"))

        sess_resp = predictor.handle_request({"type": "start_session", "resource_path": tmpdir})
        session_id = sess_resp["session_id"]
        try:
            for concept in concepts:
                predictor.handle_request({"type": "reset_session", "session_id": session_id})
                predictor.handle_request(
                    {"type": "add_prompt", "session_id": session_id, "frame_index": 0, "text": concept}
                )
                c_total = 0
                for resp in predictor.handle_stream_request(
                    {
                        "type": "propagate_in_video",
                        "session_id": session_id,
                        "propagation_direction": "forward",
                        "start_frame_index": 0,
                    }
                ):
                    f_i = int(resp["frame_index"])
                    out = resp["outputs"]
                    if not out:
                        continue
                    bmasks = out.get("out_binary_masks")
                    if bmasks is None or len(bmasks) == 0:
                        continue
                    for m in bmasks:
                        if m.any():
                            per_frame_masks[f_i].append(np.asarray(m, dtype=bool))
                            c_total += 1
                per_concept_counts[concept] = c_total
        finally:
            predictor.handle_request({"type": "close_session", "session_id": session_id})

    return per_frame_masks, per_concept_counts


def run_sam3_image_clip(
    processor,
    frame_paths: list[str],
    concepts: list[str],
    dtype_str: str = "bfloat16",
) -> tuple[list[list[np.ndarray]], dict]:
    """Runs Sam3Image + Sam3Processor reusing 1 single ViT image encoding across all `concepts`."""
    amp_dtype = torch.float16 if dtype_str == "float16" else torch.bfloat16
    per_frame_masks: list[list[np.ndarray]] = [[] for _ in range(len(frame_paths))]
    per_concept_counts = {c: 0 for c in concepts}

    ctx = torch.autocast(device_type="cuda", dtype=amp_dtype) if torch.cuda.is_available() else nullcontext()
    with ctx, torch.inference_mode():
        for f_i, fpath in enumerate(frame_paths):
            with Image.open(fpath) as im:
                pil_img = im.convert("RGB")
            state = processor.set_image(pil_img)
            for concept in concepts:
                out = processor.set_text_prompt(prompt=concept, state=state)
                masks_t = out.get("masks")
                if masks_t is not None and masks_t.numel() > 0:
                    masks_np = masks_t.squeeze(1).detach().cpu().numpy().astype(bool)
                    for m in masks_np:
                        if m.any():
                            per_frame_masks[f_i].append(m)
                            per_concept_counts[concept] += 1
    return per_frame_masks, per_concept_counts


def main():
    p = argparse.ArgumentParser(description="Local GPU Sharded SAM 3.1 Mask Caching for MuseLiDAR")
    p.add_argument("--version", type=str, default="v1.0-trainval", choices=["v1.0-mini", "v1.0-trainval"])
    p.add_argument("--split", type=str, default="pretrain", choices=["mini", "pretrain", "100pct"])
    p.add_argument("--dataroot", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--backend", type=str, default="sam31_video", choices=["sam31_video", "sam3_image"])
    p.add_argument("--concepts", nargs="+", default=DRIVING_CONCEPTS)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    p.add_argument("--hotstart_delay", type=int, default=0)
    p.add_argument("--recondition_every", type=int, default=4)
    p.add_argument("--score_thresh", type=float, default=0.4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--use_fa3", action="store_true")
    p.add_argument("--slic_segments", type=int, default=150)
    p.add_argument("--slic_compactness", type=float, default=15.0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--shard_id", type=int, default=0)
    p.add_argument("--max_scenes", type=int, default=None)
    p.add_argument("--pack_tar", type=str, default=None)
    args = p.parse_args()

    ensure_hf_token()
    os.makedirs(args.out_dir, exist_ok=True)
    train_scenes, split_hash, all_clips = load_scene_camera_clips_fast(
        args.dataroot, version=args.version, split=args.split
    )
    target_scenes = train_scenes[: args.max_scenes] if args.max_scenes else train_scenes
    shard_scenes = set(target_scenes[args.shard_id :: args.num_shards])
    clips = [c for c in all_clips if c["scene_name"] in shard_scenes]
    print(
        f"[Shard {args.shard_id}/{args.num_shards}] backend={args.backend} | split={args.split} "
        f"(hash={split_hash}) | scenes={len(shard_scenes)} | clips={len(clips)} | concepts={len(args.concepts)}",
        flush=True,
    )

    if args.backend == "sam31_video":
        predictor = build_sam31_video_predictor_configured(
            dtype_str=args.dtype,
            hotstart_delay=args.hotstart_delay,
            recondition_every=args.recondition_every,
            score_thresh=args.score_thresh,
            compile_model=args.compile,
            use_fa3=args.use_fa3,
        )
        processor = None
    else:
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        img_model = build_sam3_image_model(compile=args.compile)
        processor = Sam3Processor(img_model, confidence_threshold=args.score_thresh)
        predictor = None

    t_start = time.time()
    n_saved, n_skipped = 0, 0
    for c_idx, clip in enumerate(clips, start=1):
        frames = clip["frames"]
        cam_name = clip["cam_name"]
        pending_check = [
            not os.path.isfile(os.path.join(args.out_dir, f"{tok}_{cam_name}.npz"))
            for tok, _ in frames
        ]
        if not any(pending_check):
            n_skipped += len(frames)
            continue

        frame_paths = [fp for _, fp in frames]
        if args.backend == "sam31_video":
            per_frame_masks, _ = run_sam31_video_clip(predictor, frame_paths, args.concepts)
        else:
            per_frame_masks, _ = run_sam3_image_clip(processor, frame_paths, args.concepts, dtype_str=args.dtype)

        covs = []
        for f_i, (smp_tok, fpath) in enumerate(frames):
            out_path = os.path.join(args.out_dir, f"{smp_tok}_{cam_name}.npz")
            if os.path.isfile(out_path):
                n_skipped += 1
                continue
            with Image.open(fpath) as im:
                img_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            m_map, cov = merge_masks_smallest_first_with_slic(
                img_rgb,
                per_frame_masks[f_i],
                slic_segments=args.slic_segments,
                slic_compactness=args.slic_compactness,
            )
            covs.append(cov)
            tmp_path = os.path.join(args.out_dir, f".{smp_tok}_{cam_name}.{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp_path, mask=m_map, source=args.backend)
            os.replace(tmp_path, out_path)
            n_saved += 1

        if c_idx == 1 or c_idx % 12 == 0 or c_idx == len(clips):
            elapsed = time.time() - t_start
            fps = n_saved / max(elapsed, 1e-6)
            mean_cov = (sum(covs) / len(covs) * 100.0) if covs else 0.0
            print(
                f"  [Shard {args.shard_id}] Clip {c_idx}/{len(clips)} ({clip['scene_name']} {cam_name}) | "
                f"saved={n_saved} skipped={n_skipped} | speed={fps:.2f} img/s | sam_cov={mean_cov:.1f}%",
                flush=True,
            )

    if args.pack_tar and args.shard_id == 0:
        os.makedirs(os.path.dirname(args.pack_tar) or ".", exist_ok=True)
        tmp_tar = f"{args.pack_tar}.tmp"
        with tarfile.open(tmp_tar, "w") as tf:
            tf.add(args.out_dir, arcname="sam31_cache")
        os.replace(tmp_tar, args.pack_tar)
        print(f"[Pack] Saved single archive: {args.pack_tar}", flush=True)


if __name__ == "__main__":
    main()

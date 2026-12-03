"""Pre-generate and cache compressed 2D SAM 3.1 / SLIC mask maps (.npz) for MuseLiDAR."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import os
import sys
import tarfile
import threading
import time
import numpy as np
from PIL import Image
from skimage.segmentation import slic

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nuscenes.nuscenes import NuScenes

from data.dataset import CAM_NAMES
from data.splits import get_split_sample_indices
from scripts.train_downstream import resolve_dataroot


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

# Meta Model API sam-3.1 image rate: $2.50 per 1,000 image calls ($0.0025 / call)
META_SAM31_COST_PER_IMAGE_CALL = 0.0025


def resolve_meta_api_key() -> str:
    """Reads Meta Model API key from environment or ~/.meta_api_key (never hardcoded in repo)."""
    for env_name in ("MODEL_API_KEY", "META_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    key_file = os.path.expanduser("~/.meta_api_key")
    if os.path.isfile(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            val = f.read().strip()
        if val:
            return val
    raise RuntimeError(
        "Meta SAM 3.1 API key not found. Export MODEL_API_KEY=<your_key> or write it to "
        "chmod-600 ~/.meta_api_key before running --mode sam31."
    )


def encode_image_data_url(img_rgb: np.ndarray, max_side: int = 1024) -> tuple[str, tuple[int, int]]:
    """Encodes an RGB numpy array into a scaled JPEG base64 data URL and returns (url, (h_s, w_s))."""
    pil_img = Image.fromarray(img_rgb)
    w0, h0 = pil_img.size
    scale = min(1.0, float(max_side) / float(max(w0, h0)))
    w_s, h_s = int(round(w0 * scale)), int(round(h0 * scale))
    if scale < 1.0:
        pil_img = pil_img.resize((w_s, h_s), Image.BILINEAR)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", (h_s, w_s)


def decode_sam_record_to_hw(rec, orig_hw: tuple[int, int], sent_hw: tuple[int, int]) -> np.ndarray:
    """Converts one decoded Meta SAM 3.1 mask record into a full (H, W) boolean mask."""
    from meta_sam_parser import decode_mask_to_raster

    H, W = orig_hw
    h_s, w_s = sent_hw
    mh, mw = rec.mask.height, rec.mask.width
    raster = np.frombuffer(decode_mask_to_raster(rec.mask), dtype=np.uint8).reshape(mh, mw)

    b = rec.bounds
    x1 = int(getattr(b, "x1", getattr(b, "left", 0)))
    y1 = int(getattr(b, "y1", getattr(b, "top", 0)))
    src_w = int(getattr(b, "image_width", getattr(b, "w", getattr(b, "width", w_s))))
    src_h = int(getattr(b, "image_height", getattr(b, "h", getattr(b, "height", h_s))))
    ox = int(getattr(rec.mask, "x", 0))
    oy = int(getattr(rec.mask, "y", 0))

    canvas = np.zeros((src_h, src_w), dtype=np.uint8)
    px, py = x1 + ox, y1 + oy
    ch, cw = min(mh, max(0, src_h - py)), min(mw, max(0, src_w - px))
    if ch > 0 and cw > 0 and py >= 0 and px >= 0:
        canvas[py : py + ch, px : px + cw] = raster[:ch, :cw]

    if (src_h, src_w) != (H, W):
        canvas = np.array(Image.fromarray(canvas).resize((W, H), Image.NEAREST))
    return canvas.astype(bool)


class _RateLimiter:
    """Thread-safe token interval rate limiter for Meta API requests."""

    def __init__(self, max_rps: float):
        self.min_interval = (1.0 / float(max_rps)) if max_rps and max_rps > 0 else 0.0
        self._lock = threading.Lock()
        self._next_ts = 0.0

    def wait(self):
        if self.min_interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            if now < self._next_ts:
                time.sleep(self._next_ts - now)
                now = time.monotonic()
            self._next_ts = max(now, self._next_ts) + self.min_interval


def query_sam31_single_concept(
    api_key: str,
    data_url: str,
    concept: str,
    orig_hw: tuple[int, int],
    sent_hw: tuple[int, int],
    rate_limiter: _RateLimiter | None = None,
    max_retries: int = 5,
    base_url: str = "https://api.meta.ai/v1",
) -> list[np.ndarray]:
    """Queries Meta SAM 3.1 for a single noun-phrase concept with retry/backoff."""
    from openai import OpenAI
    from meta_sam_parser import CompletedOutcome, image_segmentation_format, records_of_kind

    last_err = None
    for attempt in range(max_retries):
        try:
            if rate_limiter is not None:
                rate_limiter.wait()
            client = OpenAI(base_url=base_url, api_key=api_key)
            stream = client.responses.create(
                model="sam-3.1",
                stream=True,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": concept},
                            {"type": "input_image", "image_url": data_url},
                        ],
                    }
                ],
            )
            parser = image_segmentation_format().create_parser()
            for event in stream:
                if getattr(event, "type", None) == "response.output_text.delta":
                    for _ in parser.push(event.delta):
                        pass
            finished = parser.finish(CompletedOutcome())
            return [
                decode_sam_record_to_hw(r, orig_hw, sent_hw)
                for r in records_of_kind(finished.result.records, "mask")
            ]
        except Exception as exc:
            last_err = exc
            sleep_s = min(30.0, (2.0**attempt) + float(np.random.uniform(0.0, 0.5)))
            time.sleep(sleep_s)
    raise RuntimeError(f"SAM 3.1 query failed for concept '{concept}' after {max_retries} retries: {last_err}")


def merge_sam31_and_slic_masks(
    img_rgb: np.ndarray,
    raw_masks: list[np.ndarray],
    slic_segments: int = 150,
    slic_compactness: float = 15.0,
) -> np.ndarray:
    """Sorts SAM masks smallest-area-first so small objects survive, then fills gaps with SLIC -> int16."""
    H, W = img_rgb.shape[:2]
    m_map = np.full((H, W), -1, dtype=np.int32)
    ordered = sorted(raw_masks, key=lambda m: int(m.sum()))
    next_id = 0
    for m in ordered:
        claim = (m_map == -1) & m
        if claim.any():
            m_map[claim] = next_id
            next_id += 1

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
    return m_map.astype(np.int16)


def select_cache_tasks(nusc: NuScenes, indices: list[int], stride: int, cam_mode: str):
    """Builds deterministic list of (sample_token, cam_name, cam_path) to cache."""
    tasks = []
    for k, s_idx in enumerate(indices[:: max(1, int(stride))]):
        sample = nusc.sample[s_idx]
        if cam_mode == "all6":
            cams = list(CAM_NAMES)
        elif cam_mode == "front":
            cams = ["CAM_FRONT"]
        elif cam_mode == "round_robin":
            cams = [CAM_NAMES[k % len(CAM_NAMES)]]
        else:
            raise ValueError(f"Unknown cam_mode '{cam_mode}'")
        for cam_name in cams:
            cam_sd = nusc.get("sample_data", sample["data"][cam_name])
            tasks.append((sample["token"], cam_name, os.path.join(nusc.dataroot, cam_sd["filename"])))
    return tasks


def main():
    p = argparse.ArgumentParser(description="Offline SAM 3.1 + SLIC 2D mask caching for MuseLiDAR")
    p.add_argument("--version", type=str, default="v1.0-trainval", choices=["v1.0-mini", "v1.0-trainval"])
    p.add_argument("--split", type=str, default="pretrain", choices=["mini", "pretrain", "1pct", "10pct", "100pct"])
    p.add_argument("--dataroot", type=str, default=None)
    p.add_argument("--out_dir", type=str, required=True, help="Directory on /ssd_scratch or local cache for .npz files")
    p.add_argument("--mode", type=str, default="sam31", choices=["sam31", "slic_only"])
    p.add_argument("--concepts", nargs="+", default=DRIVING_CONCEPTS)
    p.add_argument("--cam_mode", type=str, default="all6", choices=["all6", "round_robin", "front"])
    p.add_argument("--stride", type=int, default=1, help="Sample every Nth keyframe (e.g. 2 for 1 Hz)")
    p.add_argument("--workers", type=int, default=4, help="Parallel threads for concept queries")
    p.add_argument("--max_rps", type=float, default=2.8, help="Global Meta API rate limit (requests/sec)")
    p.add_argument("--max_api_calls", type=int, default=55000, help="Hard API call cap ($150 credit = 60,000 calls)")
    p.add_argument("--slic_segments", type=int, default=150)
    p.add_argument("--slic_compactness", type=float, default=15.0)
    p.add_argument("--pack_tar", type=str, default=None, help="Optional output .tar archive path (inode-safe for /share1)")
    p.add_argument("--dry_run", action="store_true", help="Print workload & Meta API cost estimate and exit")
    args = p.parse_args()

    dataroot = resolve_dataroot(args.dataroot, args.version, require_lidarseg=False)
    nusc = NuScenes(version=args.version, dataroot=dataroot, verbose=False)
    split_info = get_split_sample_indices(nusc, args.split, return_metadata=True)
    tasks = select_cache_tasks(nusc, split_info["train_indices"], stride=args.stride, cam_mode=args.cam_mode)

    os.makedirs(args.out_dir, exist_ok=True)
    pending = [
        t for t in tasks if not os.path.isfile(os.path.join(args.out_dir, f"{t[0]}_{t[1]}.npz"))
    ]
    n_concepts = len(args.concepts) if args.mode == "sam31" else 0
    total_calls = len(pending) * n_concepts
    est_cost = total_calls * META_SAM31_COST_PER_IMAGE_CALL
    est_hours = (total_calls / max(args.max_rps, 0.1)) / 3600.0 if args.mode == "sam31" else 0.0

    print(
        f"[SAM Cache Plan] version={args.version} split={args.split} (hash={split_info['split_hash']}) "
        f"| mode={args.mode} | cam_mode={args.cam_mode} stride={args.stride}",
        flush=True,
    )
    print(
        f"  Total target views: {len(tasks):,} | Already cached: {len(tasks) - len(pending):,} "
        f"| Pending: {len(pending):,}",
        flush=True,
    )
    if args.mode == "sam31":
        print(
            f"  Concepts ({n_concepts}): {args.concepts}\n"
            f"  API calls needed: {total_calls:,} | Est. cost @ $2.50/1k: ${est_cost:,.2f} "
            f"| Est. time @ {args.max_rps:.1f} req/s: {est_hours:.2f}h",
            flush=True,
        )

    if args.dry_run:
        return

    if args.mode == "sam31":
        if total_calls > args.max_api_calls:
            raise RuntimeError(
                f"Requested {total_calls:,} SAM 3.1 API calls exceeds --max_api_calls={args.max_api_calls:,} "
                f"(est. ${est_cost:,.2f}). Adjust --cam_mode, --stride, --concepts, or --max_api_calls."
            )
        api_key = resolve_meta_api_key()
        rate_limiter = _RateLimiter(args.max_rps)
    else:
        api_key = None
        rate_limiter = None

    for i, (sample_tok, cam_name, cam_path) in enumerate(pending, start=1):
        with Image.open(cam_path) as im:
            img_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        H, W = img_rgb.shape[:2]

        if args.mode == "sam31":
            data_url, sent_hw = encode_image_data_url(img_rgb, max_side=1024)
            raw_masks = []
            with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
                futs = [
                    ex.submit(
                        query_sam31_single_concept,
                        api_key,
                        data_url,
                        concept,
                        (H, W),
                        sent_hw,
                        rate_limiter,
                    )
                    for concept in args.concepts
                ]
                for fut in futs:
                    raw_masks.extend(fut.result())
            source = "Meta SAM 3.1"
        else:
            raw_masks = []
            source = "SLIC"

        m_map = merge_sam31_and_slic_masks(
            img_rgb,
            raw_masks,
            slic_segments=args.slic_segments,
            slic_compactness=args.slic_compactness,
        )
        out_path = os.path.join(args.out_dir, f"{sample_tok}_{cam_name}.npz")
        tmp_path = os.path.join(args.out_dir, f".{sample_tok}_{cam_name}.tmp.npz")
        np.savez_compressed(tmp_path, mask=m_map, source=source)
        os.replace(tmp_path, out_path)

        if i == 1 or i % 100 == 0 or i == len(pending):
            print(f"  [{i}/{len(pending)}] Cached {os.path.basename(out_path)} (regions={int(m_map.max()) + 1})", flush=True)

    if args.pack_tar:
        os.makedirs(os.path.dirname(args.pack_tar) or ".", exist_ok=True)
        tmp_tar = f"{args.pack_tar}.tmp"
        with tarfile.open(tmp_tar, "w") as tf:
            tf.add(args.out_dir, arcname="sam31_cache")
        os.replace(tmp_tar, args.pack_tar)
        print(f"Packed {len(tasks):,} mask files into single archive: {args.pack_tar}", flush=True)


if __name__ == "__main__":
    main()

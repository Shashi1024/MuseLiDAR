"""Official nuScenes scene splits for mini, SLidR 1%/10%/100%, and pretraining."""

import hashlib
import json
from nuscenes.utils.splits import create_splits_scenes


# Cryptographically locked SHA-256[:16] checksums of (train_scenes, val_scenes) per split.
# Enforces Invariant 1: 100% identical train/val scenes across all tracks.
LOCKED_SPLIT_HASHES = {
    ("v1.0-mini", "mini"): "f6a69fce0e427821",
    ("v1.0-trainval", "pretrain"): "af1c6d42b8ed9a15",
    ("v1.0-trainval", "1pct"): "54d1917031452c5c",
    ("v1.0-trainval", "10pct"): "9664a4010cd5b979",
    ("v1.0-trainval", "100pct"): "666ea76166c681cc",
}


def compute_split_hash(train_scenes: list[str], val_scenes: list[str]) -> str:
    """Returns deterministic 16-hex-char SHA-256 digest of ordered train/val scene lists."""
    payload = json.dumps(
        {"train_scenes": list(train_scenes), "val_scenes": list(val_scenes)},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# Official 100-scene validation split used during SLidR pretraining ("verifying").
# Source: valeoai/SLidR (downstream/dataloader_nuscenes.py)
SLIDR_CUSTOM_SPLIT = [
    "scene-0008", "scene-0009", "scene-0019", "scene-0029", "scene-0032", "scene-0042",
    "scene-0045", "scene-0049", "scene-0052", "scene-0054", "scene-0056", "scene-0066",
    "scene-0067", "scene-0073", "scene-0131", "scene-0152", "scene-0166", "scene-0168",
    "scene-0183", "scene-0190", "scene-0194", "scene-0208", "scene-0210", "scene-0211",
    "scene-0241", "scene-0243", "scene-0248", "scene-0259", "scene-0260", "scene-0261",
    "scene-0287", "scene-0292", "scene-0297", "scene-0305", "scene-0306", "scene-0350",
    "scene-0352", "scene-0358", "scene-0361", "scene-0365", "scene-0368", "scene-0377",
    "scene-0388", "scene-0391", "scene-0395", "scene-0413", "scene-0427", "scene-0428",
    "scene-0438", "scene-0444", "scene-0452", "scene-0453", "scene-0459", "scene-0463",
    "scene-0464", "scene-0475", "scene-0513", "scene-0533", "scene-0544", "scene-0575",
    "scene-0587", "scene-0589", "scene-0642", "scene-0652", "scene-0658", "scene-0669",
    "scene-0678", "scene-0687", "scene-0701", "scene-0703", "scene-0706", "scene-0710",
    "scene-0715", "scene-0726", "scene-0735", "scene-0740", "scene-0758", "scene-0786",
    "scene-0790", "scene-0804", "scene-0806", "scene-0847", "scene-0856", "scene-0868",
    "scene-0882", "scene-0897", "scene-0899", "scene-0976", "scene-0996", "scene-1012",
    "scene-1015", "scene-1016", "scene-1018", "scene-1020", "scene-1024", "scene-1044",
    "scene-1058", "scene-1094", "scene-1098", "scene-1107",
]


def _select_slidr_skip_scenes(nusc, candidate_scenes, skip_step):
    """Selects every `skip_step`-th scene in `nusc.scene` table order (SLidR protocol)."""
    candidate_set = set(candidate_scenes)
    selected = []
    skip_counter = 0
    for scene in nusc.scene:
        if scene["name"] in candidate_set:
            skip_counter += 1
            if skip_counter % skip_step == 0:
                selected.append(scene["name"])
    return selected


def get_split_scenes(nusc, split: str):
    """
    Returns (train_scene_names, val_scene_names) for the requested split:
      - 'mini':          8 mini_train scenes / 2 mini_val scenes
      - '1pct':          SLidR official 1% (skip_step=100 over 700 train scenes -> 7 scenes) / 150 val
      - '10pct':         SLidR official 10% (skip_step=10 over 700 train scenes -> 70 scenes) / 150 val
      - '100pct':        700 train scenes / 150 val scenes
      - 'pretrain':      600 parametrizing train scenes / 100 SLIDR_CUSTOM_SPLIT verifying scenes
    """
    official = create_splits_scenes()
    present_scenes = {s["name"] for s in nusc.scene}

    if split == "mini":
        train_scenes = [s for s in official["mini_train"] if s in present_scenes]
        val_scenes = [s for s in official["mini_val"] if s in present_scenes]
    elif split == "1pct":
        train_scenes = _select_slidr_skip_scenes(nusc, official["train"], skip_step=100)
        val_scenes = [s for s in official["val"] if s in present_scenes]
    elif split == "10pct":
        train_scenes = _select_slidr_skip_scenes(nusc, official["train"], skip_step=10)
        val_scenes = [s for s in official["val"] if s in present_scenes]
    elif split == "100pct":
        train_scenes = [s for s in official["train"] if s in present_scenes]
        val_scenes = [s for s in official["val"] if s in present_scenes]
    elif split == "pretrain":
        custom_set = set(SLIDR_CUSTOM_SPLIT)
        train_scenes = [
            s for s in official["train"] if s in present_scenes and s not in custom_set
        ]
        val_scenes = [s for s in SLIDR_CUSTOM_SPLIT if s in present_scenes]
    else:
        raise ValueError(
            f"Unknown split '{split}'. Expected one of: mini, 1pct, 10pct, 100pct, pretrain."
        )

    if not train_scenes or not val_scenes:
        raise ValueError(
            f"Split '{split}' yielded empty scenes (train={len(train_scenes)}, val={len(val_scenes)}). "
            f"Check that loaded nuScenes version '{nusc.version}' matches split '{split}'."
        )
    return train_scenes, val_scenes


def get_split_sample_indices(
    nusc,
    split: str,
    return_metadata: bool = False,
    verify_hash: bool = True,
):
    """Maps scene-level train/val split into ordered sample indices into `nusc.sample`."""
    train_scenes, val_scenes = get_split_scenes(nusc, split)
    split_hash = compute_split_hash(train_scenes, val_scenes)

    expected_hash = LOCKED_SPLIT_HASHES.get((getattr(nusc, "version", None), split))
    if verify_hash and expected_hash is not None and split_hash != expected_hash:
        raise AssertionError(
            f"Invariant 1 violation for ({nusc.version}, {split}): "
            f"expected split_hash={expected_hash}, got {split_hash}."
        )

    train_set = set(train_scenes)
    val_set = set(val_scenes)

    scene_token_to_name = {s["token"]: s["name"] for s in nusc.scene}
    train_indices, val_indices = [], []

    for idx, sample in enumerate(nusc.sample):
        s_name = scene_token_to_name[sample["scene_token"]]
        if s_name in train_set:
            train_indices.append(idx)
        elif s_name in val_set:
            val_indices.append(idx)

    if return_metadata:
        return {
            "train_indices": train_indices,
            "val_indices": val_indices,
            "train_scenes": train_scenes,
            "val_scenes": val_scenes,
            "split_hash": split_hash,
        }
    return train_indices, val_indices, train_scenes, val_scenes

"""Paired 2.5D PSMA PET/CT experiment on the existing patient-level split."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gc
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import find_objects, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import torch
from torch import nn
from torch.nn import functional as F


GROUPS = ("A", "B", "C")
SIZE = 256
STRUCTURE = np.ones((3, 3, 3), dtype=bool)


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, records):
    if not records:
        return
    columns = list(dict.fromkeys(key for record in records for key in record))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def load_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted((row for row in csv.DictReader(stream) if row["fold"] == "1"), key=lambda row: row["exam_id"])
    by_split = Counter(row["split"] for row in rows)
    if by_split != {"train": 49, "val": 14, "test": 17}:
        raise ValueError(f"Unexpected fold-1 counts: {by_split}")
    patients = defaultdict(set)
    ids = set()
    for row in rows:
        exam = row["exam_id"]
        if exam in ids or not re.fullmatch(r"[\w-]+", exam):
            raise ValueError(f"Invalid or duplicate exam ID: {exam}")
        ids.add(exam)
        patients[row["patient_id"]].add(row["split"])
    if len(patients) != 50 or any(len(splits) != 1 for splits in patients.values()):
        raise ValueError("Fold 1 is not a 50-patient disjoint partition")
    return rows


def read_pair(row):
    images = [sitk.ReadImage(row[key]) for key in ("pet_path", "ct_path", "label_path")]
    ref = images[0]
    for image in images[1:]:
        for fn in ("GetSize", "GetSpacing", "GetOrigin", "GetDirection"):
            if not np.allclose(getattr(ref, fn)(), getattr(image, fn)(), rtol=1e-5, atol=1e-4):
                raise ValueError(f"Geometry mismatch in {row['exam_id']}: {fn}")
    spacing = float(ref.GetSpacing()[2])
    if not np.isclose(spacing, float(row["pet_z_spacing_mm"]), atol=0.01):
        raise ValueError(f"Spacing differs from manifest: {row['exam_id']}")
    pet = sitk.GetArrayFromImage(images[0]).astype(np.float32, copy=False)
    ct = sitk.GetArrayFromImage(images[1]).astype(np.float32, copy=False)
    mask = sitk.GetArrayFromImage(images[2]) > 0
    # Save metadata separately so the input ITK images can be released.
    geometry = (ref.GetSpacing(), ref.GetOrigin(), ref.GetDirection(), ref.GetSize())
    del images, ref
    np.nan_to_num(pet, copy=False, nan=0)
    np.nan_to_num(ct, copy=False, nan=-1000)
    np.clip(pet, 0, 20, out=pet)
    np.clip(ct, -1000, 1000, out=ct)
    pet /= 20
    ct += 1000
    ct /= 2000
    return pet, ct, mask, spacing, geometry


def sample_plane(volume, index):
    index = min(max(float(index), 0.0), float(volume.shape[0] - 1))
    lower = int(np.floor(index))
    fraction = index - lower
    if fraction < 1e-7 or lower == volume.shape[0] - 1:
        return volume[lower]
    return (1.0 - fraction) * volume[lower] + fraction * volume[lower + 1]


def crop_slices(shape):
    height, width = shape
    if height > SIZE or width > SIZE:
        raise ValueError(f"Unexpected axial size {shape}")
    top, left = (SIZE - height) // 2, (SIZE - width) // 2
    return slice(top, top + height), slice(left, left + width)


def pack(pet, ct, centers, spacing, group):
    if group == "A":
        offsets = (0, 0, 0)
    elif group == "B":
        offsets = (-1, 0, 1)
    elif group == "C":
        distance = 5.0 / spacing
        offsets = (-distance, 0, distance)
    else:
        raise ValueError(f"Unknown group {group}")
    ys, xs = crop_slices(pet.shape[-2:])
    result = np.zeros((len(centers), 6, SIZE, SIZE), dtype=np.float16)
    for i, center in enumerate(centers):
        for modality, volume in enumerate((pet, ct)):
            for k, offset in enumerate(offsets):
                result[i, modality * 3 + k, ys, xs] = sample_plane(volume, center + offset)
    return result


def prepare(rows, cache, config):
    train = [row for row in rows if row["split"] == "train"]
    count = config["centers_per_exam"]
    cache.mkdir(parents=True, exist_ok=True)
    meta = cache / "train_cache.json"
    if meta.exists():
        saved = json.loads(meta.read_text(encoding="utf-8"))
        if saved["config"] == config:
            return saved["samples"]
    rng = np.random.default_rng(config["seed"])
    shape = (len(train) * count,)
    features = {
        g: np.lib.format.open_memmap(cache / f"fold1_train_{g}.npy", mode="w+", dtype="float16", shape=shape + (6, SIZE, SIZE))
        for g in GROUPS
    }
    targets = np.lib.format.open_memmap(cache / "fold1_train_labels.npy", mode="w+", dtype="uint8", shape=shape + (1, SIZE, SIZE))
    samples = []
    for index, row in enumerate(train):
        pet, ct, mask, spacing, _ = read_pair(row)
        flags = np.flatnonzero(mask.any(axis=(1, 2)))
        background = np.flatnonzero(~mask.any(axis=(1, 2)))
        pos_count = count // 2 if flags.size and background.size else count if flags.size else 0
        labels = rng.choice(flags, size=pos_count, replace=flags.size < pos_count) if pos_count else []
        neg_count = count - pos_count
        negatives = rng.choice(background, size=neg_count, replace=background.size < neg_count) if neg_count else []
        centers = list(map(int, [*labels, *negatives]))
        start = index * count
        region = slice(start, start + count)
        for group in GROUPS:
            features[group][region] = pack(pet, ct, centers, spacing, group)
        ys, xs = crop_slices(mask.shape[-2:])
        for j, center in enumerate(centers):
            targets[start + j, 0, ys, xs] = mask[center]
            samples.append({"patient_id": row["patient_id"], "exam_id": row["exam_id"], "z": center, "positive": bool(mask[center].any()), "height": pet.shape[1], "width": pet.shape[2]})
        if np.isclose(spacing, 5.0, atol=1e-6) and not np.array_equal(features["B"][region], features["C"][region]):
            raise AssertionError("B and C differ on 5 mm training grid")
        print(f"Prep {index + 1}/{len(train)}", flush=True)
        del pet, ct, mask
    for array in (*features.values(), targets):
        array.flush()
    write_json(meta, {"config": config, "samples": samples})
    return samples


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(4, out_channels), nn.SiLU(),
    )


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (16, 32, 64, 128)
        self.down = nn.ModuleList(block(a, b) for a, b in zip((6, *widths), widths))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, level in enumerate(self.down):
            if i:
                x = F.max_pool2d(x, 2)
            x = level(x)
            skips.append(x)
        for decoder, skip in zip(self.up, reversed(skips[:-1])):
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = decoder(torch.cat((x, skip), dim=1))
        return self.head(x)


def combined_loss(logits, labels, valid, positive_weight):
    logits = logits.float()
    prob = logits.sigmoid()
    class_weights = torch.where(labels > 0, positive_weight, 1.0)
    bce = (F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * valid * class_weights).sum() / (valid * class_weights).sum()
    dims = (1, 2, 3)
    intersection = (prob * labels * valid).sum(dims)
    denominator = ((prob + labels) * valid).sum(dims)
    dice = (2 * intersection + 1.0) / (denominator + 1.0)
    return 0.5 * bce + 0.5 * (1 - dice.mean())


def torch_array(array, dtype):
    return torch.as_tensor(array, device="cuda", dtype=dtype).contiguous(memory_format=torch.channels_last)


def batch_schedule(samples, config):
    positions = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(samples):
        positions[row["patient_id"]][row["exam_id"]].append(index)
    patients = sorted(positions)
    rng = np.random.default_rng(config["seed"] + 241)
    epochs = []
    for _ in range(config["epochs"]):
        ids = []
        needed = config["steps"] * config["batch"]
        while len(ids) < needed:
            for person in rng.permutation(patients):
                exam = rng.choice(sorted(positions[person]))
                ids.append(int(rng.choice(positions[person][exam])))
        epochs.append(np.array(ids[:needed]).reshape(-1, config["batch"]))
    return epochs


def fit(group, samples, cache, run, config, schedule):
    path = run / f"checkpoint_{group}.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"Checkpoint config mismatch: {path}")
        print(f"Resume: checkpoint {group} found", flush=True)
        return saved["epochs"]
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    network = SmallUNet().to("cuda", memory_format=torch.channels_last)
    optim = torch.optim.AdamW(network.parameters(), lr=0.0003, weight_decay=0.0001)
    scaler = torch.amp.GradScaler("cuda")
    features = np.load(cache / f"fold1_train_{group}.npy", mmap_mode="r")
    targets = np.load(cache / "fold1_train_labels.npy", mmap_mode="r")
    results = []
    for epoch, batches in enumerate(schedule, 1):
        network.train()
        started = time.perf_counter()
        losses = []
        for indices in batches:
            x = torch_array(features[indices], torch.float16)
            y = torch_array(targets[indices], torch.float32)
            valid_np = np.zeros((len(indices), 1, SIZE, SIZE), dtype=np.float32)
            for j, index in enumerate(indices):
                item = samples[index]
                ys, xs = crop_slices((item["height"], item["width"]))
                valid_np[j, 0, ys, xs] = 1.0
            valid = torch_array(valid_np, torch.float32)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.float16):
                logits = network(x)
            loss = combined_loss(logits, y, valid, config["positive_weight"])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Non-finite loss: {group}, epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            losses.append(float(loss.detach().item()))
        elapsed = time.perf_counter() - started
        results.append({"group": group, "epoch": epoch, "steps": len(losses), "loss": float(np.mean(losses)), "seconds": elapsed, "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20})
        print(f"Train {group} epoch {epoch}/{config['epochs']}: {results[-1]['loss']:.5f}, {elapsed:.1f}s", flush=True)
    temp = path.with_suffix(".tmp")
    torch.save({"config": config, "epochs": results, "state_dict": network.state_dict()}, temp)
    temp.replace(path)
    del network, optim, scaler, features, targets
    torch.cuda.empty_cache()
    return results


def measure(reference, prediction, ref_parts=None):
    ref_labels, ref_count, small = ref_parts if ref_parts is not None else reference_components(reference)
    candidate_labels, candidate_count = label(prediction, STRUCTURE)
    overlap = reference & prediction
    intersection = int(overlap.sum())
    truth_voxels = int(reference.sum())
    predicted_voxels = int(prediction.sum())
    matched_ref = np.zeros(ref_count, dtype=bool)
    if intersection:
        refs = ref_labels[overlap].astype(np.int64, copy=False) - 1
        preds = candidate_labels[overlap].astype(np.int64, copy=False) - 1
        # Deduplicate overlaps to keep only the bipartite adjacency, not volume.
        pairs = np.unique(refs * candidate_count + preds)
        graph = csr_matrix((np.ones(len(pairs), dtype=np.uint8), (pairs // candidate_count, pairs % candidate_count)), shape=(ref_count, candidate_count))
        matched_ref = maximum_bipartite_matching(graph, perm_type="column") >= 0
    hits = int(matched_ref.sum())
    total = truth_voxels + predicted_voxels
    return {
        "dice": 2 * intersection / total if total else None,
        "ref_voxels": truth_voxels, "pred_voxels": predicted_voxels,
        "lesions": ref_count, "lesion_tp": hits, "lesion_fn": ref_count - hits, "lesion_fp": candidate_count - hits,
        "ref_small_1to2_slices": int(small.sum()), "hit_small_1to2_slices": int((matched_ref & small).sum()),
        "ref_3plus_slices": ref_count - int(small.sum()), "hit_3plus_slices": int((matched_ref & ~small).sum()),
    }


def reference_components(mask):
    labels, count = label(mask, STRUCTURE)
    small = np.array([extent[0].stop - extent[0].start <= 2 for extent in find_objects(labels, max_label=count)], dtype=bool)
    return labels, count, small


@torch.inference_mode()
def predict(network, pet, ct, spacing, group, infer_batch):
    out = np.empty(pet.shape, dtype=bool)
    ys, xs = crop_slices(pet.shape[-2:])
    for start in range(0, pet.shape[0], infer_batch):
        centers = range(start, min(start + infer_batch, pet.shape[0]))
        x = torch_array(pack(pet, ct, centers, spacing, group), torch.float16)
        with torch.autocast("cuda", torch.float16):
            logits = network(x)
        # A sigmoid threshold of 0.5 is exactly equivalent to logits >= 0.
        out[start : start + len(centers)] = (logits[:, 0, ys, xs] >= 0).cpu().numpy()
    return out


def write_mask(path, pred, geometry):
    spacing, origin, direction, expected_size = geometry
    image = sitk.GetImageFromArray(pred.astype(np.uint8))
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    image.SetDirection(direction)
    temp = path.with_name(path.name.replace(".nii.gz", ".tmp.nii.gz"))
    sitk.WriteImage(image, str(temp), useCompression=True)
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(temp))
    reader.ReadImageInformation()
    if (
        reader.GetSize() != expected_size
        or not np.allclose(reader.GetSpacing(), spacing, atol=1e-5)
        or not np.allclose(reader.GetOrigin(), origin, atol=1e-4)
        or not np.allclose(reader.GetDirection(), direction, atol=1e-5)
    ):
        raise ValueError(f"Saved mask geometry differs from reference: {path}")
    temp.replace(path)


def read_partial(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["dice"] = float(row["dice"]) if row["dice"] else None
        row["spacing_mm"] = float(row["spacing_mm"])
        for key in list(row):
            if key not in {"group", "split", "exam_id", "patient_id", "dice", "spacing_mm", "mask"}:
                row[key] = int(row[key])
    return rows


def evaluate(rows, run, config):
    models = {}
    for group in GROUPS:
        model = SmallUNet().to("cuda", memory_format=torch.channels_last)
        saved = torch.load(run / f"checkpoint_{group}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state_dict"])
        models[group] = model.eval()
    output = run / "per_exam.csv"
    metrics = read_partial(output)
    completed = {(r["group"], r["exam_id"]) for r in metrics if (run / r["mask"]).is_file()}
    metrics = [r for r in metrics if (r["group"], r["exam_id"]) in completed]
    for group in GROUPS:
        (run / "masks" / group).mkdir(parents=True, exist_ok=True)
    evaluation = [row for row in rows if row["split"] in {"val", "test"}]
    evaluation.sort(key=lambda row: (row["split"] != "val", row["exam_id"]))
    for index, row in enumerate(evaluation, 1):
        groups = [g for g in GROUPS if (g, row["exam_id"]) not in completed]
        if not groups:
            continue
        started = time.perf_counter()
        pet, ct, reference, spacing, geometry = read_pair(row)
        ref_parts = reference_components(reference)
        for group in groups:
            prediction = predict(models[group], pet, ct, spacing, group, config["inference_batch"])
            mask = Path("masks") / group / f"{row['exam_id']}.nii.gz"
            write_mask(run / mask, prediction, geometry)
            values = measure(reference, prediction, ref_parts)
            metrics.append({"group": group, "split": row["split"], "exam_id": row["exam_id"], "patient_id": row["patient_id"], "spacing_mm": round(spacing, 2), **values, "mask": mask.as_posix()})
            write_csv(output, metrics)
            del prediction
        del pet, ct, reference, ref_parts
        print(f"Evaluate {index}/{len(evaluation)} {row['split']} {time.perf_counter() - started:.1f}s", flush=True)
    return metrics


def division(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(metrics, run, seed):
    summary, stratified = [], []
    for split in ("val", "test"):
        for group in GROUPS:
            sample = [row for row in metrics if row["split"] == split and row["group"] == group]
            patients = defaultdict(list)
            for row in sample:
                if row["dice"] is not None:
                    patients[row["patient_id"]].append(row["dice"])
            lesions = sum(row["lesions"] for row in sample)
            tp = sum(row["lesion_tp"] for row in sample)
            fp = sum(row["lesion_fp"] for row in sample)
            summary.append({
                "split": split, "group": group, "exams": len(sample),
                "patients": len({r["patient_id"] for r in sample}), "patients_with_defined_dice": len(patients),
                "patient_mean_dice": float(np.mean([np.mean(d) for d in patients.values()])) if patients else None,
                "double_empty_exams": sum(r["dice"] is None for r in sample),
                "reference_lesions": lesions, "tp_lesions": tp, "fn_lesions": lesions - tp, "fp_lesions": fp,
                "lesion_recall": division(tp, lesions), "fp_per_exam": division(fp, len(sample)),
            })
            for spacing in sorted({r["spacing_mm"] for r in sample}):
                subset = [r for r in sample if r["spacing_mm"] == spacing]
                n_ref = sum(r["lesions"] for r in subset)
                n_hit = sum(r["lesion_tp"] for r in subset)
                stratified.append({"split": split, "group": group, "stratum": f"spacing_{spacing:.2f}_mm", "exams": len(subset), "reference_lesions": n_ref, "matched_lesions": n_hit, "lesion_recall": division(n_hit, n_ref), "fp_per_exam": division(sum(r["lesion_fp"] for r in subset), len(subset))})
            for stratum, rkey, hkey in (("span_1-2", "ref_small_1to2_slices", "hit_small_1to2_slices"), ("span_3+", "ref_3plus_slices", "hit_3plus_slices")):
                n_ref, n_hit = sum(r[rkey] for r in sample), sum(r[hkey] for r in sample)
                stratified.append({"split": split, "group": group, "stratum": stratum, "exams": len(sample), "reference_lesions": n_ref, "matched_lesions": n_hit, "lesion_recall": division(n_hit, n_ref), "fp_per_exam": None})
    pool = {(r["exam_id"], r["group"]): r for r in metrics if r["split"] == "test"}
    per_patient = defaultdict(list)
    for (exam, group), row in pool.items():
        if group == "B":
            other = pool.get((exam, "C"))
            if other is not None and other["dice"] is not None and row["dice"] is not None:
                per_patient[row["patient_id"]].append(other["dice"] - row["dice"])
    diffs = np.array([np.mean(v) for _, v in sorted(per_patient.items())])
    delta = {"paired_patients": len(diffs), "paired_mean_dice_delta_C_minus_B": None, "bootstrap_95_low": None, "bootstrap_95_high": None}
    if len(diffs) >= 2:
        resampled = np.random.default_rng(seed).choice(diffs, size=(3000, len(diffs)), replace=True).mean(axis=1)
        delta.update(paired_mean_dice_delta_C_minus_B=float(diffs.mean()), bootstrap_95_low=float(np.quantile(resampled, 0.025)), bootstrap_95_high=float(np.quantile(resampled, 0.975)))
    write_csv(run / "summary.csv", summary)
    write_csv(run / "stratified.csv", stratified)
    write_json(run / "paired_test.json", delta)
    return summary, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--inference-batch", type=int, default=8)
    parser.add_argument("--centers-per-exam", type=int, default=8)
    parser.add_argument("--positive-weight", type=float, default=1.0)
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.batch, args.inference_batch, args.centers_per_exam) < 1 or not np.isfinite(args.positive_weight) or args.positive_weight < 1:
        parser.error("All size arguments must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA verification failed")
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rows = load_manifest(args.manifest)
    config = {
        "schema": 1, "seed": 20261123, "epochs": args.epochs, "steps": args.steps, "batch": args.batch,
        "inference_batch": args.inference_batch, "centers_per_exam": args.centers_per_exam,
        "positive_weight": args.positive_weight,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    config_file = args.out / "settings.json"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != config:
        raise ValueError("Output path contains a different experiment configuration")
    write_json(config_file, config)
    toy = np.arange(5, dtype=np.float32).reshape(5, 1, 1)
    assert float(sample_plane(toy, 2.5)[0, 0]) == 2.5
    assert np.array_equal(pack(toy, toy, [0, 2, 4], 5.0, "B"), pack(toy, toy, [0, 2, 4], 5.0, "C"))
    write_json(args.out / "runtime.json", {
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "numpy": np.__version__, "simpleitk": sitk.Version_VersionString(),
        "params": sum(p.numel() for p in SmallUNet().parameters()), "check_interpolation": True, "check_5mm": True,
    })
    samples = prepare(rows, args.cache, config)
    schedule = batch_schedule(samples, config)
    write_csv(args.out / "training_centers.csv", samples)
    write_json(args.out / "training_schedule.json", [part.tolist() for part in schedule])
    train_log = []
    for group in GROUPS:
        train_log.extend(fit(group, samples, args.cache, args.out, config, schedule))
        write_csv(args.out / "training_log.csv", train_log)
        gc.collect()
    metrics = evaluate(rows, args.out, config)
    if len(metrics) != 3 * (14 + 17):
        raise ValueError("Validation or test inference is incomplete")
    summary, delta = summarize(metrics, args.out, config["seed"])
    write_json(args.out / "completion.json", {"masks_geometry_checked": len(metrics), "summary": summary, "paired_test": delta, "train_epochs": len(train_log)})
    print(json.dumps({"metrics": summary, "paired_test": delta}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

"""Fit a fresh B-mode candidate generator for each outer patient fold."""
import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core

EPOCHS = 12
STEPS = 96
BATCH = 2
CENTERS = 12
SEED = 20261124
FOLDS = range(1, 6)


def partitions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    assert len(manifest) == 400
    test_exams, test_patients = [], {}
    for fold in FOLDS:
        rows = [r for r in manifest if int(r["fold"]) == fold]
        roles = defaultdict(set)
        for row in rows:
            roles[row["patient_id"]].add(row["split"])
            if row["split"] == "test":
                test_exams.append(row["exam_id"])
                assert test_patients.setdefault(row["patient_id"], fold) == fold
        assert len(rows) == len({r["exam_id"] for r in rows}) == 80
        assert all(len(v) == 1 for v in roles.values())
        assert Counter(next(iter(v)) for v in roles.values()) == {"train": 30, "val": 10, "test": 10}
        yield fold, rows
    assert len(test_exams) == len(set(test_exams)) == 80 and len(test_patients) == 50


def prepare_train(fold, rows, cache):
    rng = np.random.default_rng(SEED + fold)
    train = sorted((r for r in rows if r["split"] == "train"), key=lambda r:r["exam_id"])
    cache.mkdir(exist_ok=True, parents=True)
    shape = (len(train) * CENTERS, core.SIZE, core.SIZE)
    inputs = np.lib.format.open_memmap(cache/"inputs.npy", mode="w+", dtype="float16", shape=(shape[0], 6, *shape[1:]))
    targets = np.lib.format.open_memmap(cache/"labels.npy", mode="w+", dtype="uint8", shape=(shape[0], 1, *shape[1:]))
    samples = []
    pos = valid = 0
    for row in train:
        pet, ct, gt, spacing, _ = core.read_pair(row)
        flags = gt.any(axis=(1, 2))
        positives, negatives = np.flatnonzero(flags), np.flatnonzero(~flags)
        count = CENTERS//2 if positives.size and negatives.size else CENTERS if positives.size else 0
        centers = [int(z) for pool,n in ((positives,count),(negatives,CENTERS-count))
                   if n for z in rng.choice(pool,n,replace=n>len(pool))]
        ys,xs = core.crop_slices(gt.shape[1:])
        idx = slice(len(samples),len(samples)+CENTERS)
        inputs[idx] = core.pack(pet,ct,centers,spacing,"B")
        targets[idx] = 0
        targets[idx,0,ys,xs] = gt[centers]
        pos += int(gt[centers].sum())
        valid += CENTERS * gt.shape[1] * gt.shape[2]
        samples.extend(dict(patient_id=row["patient_id"],exam_id=row["exam_id"],z=z,
                            height=gt.shape[1],width=gt.shape[2]) for z in centers)
    if not pos:
        raise ValueError("No positive training voxels")
    return inputs, targets, samples, float(np.clip(np.sqrt((valid-pos)/pos),1,64))


def train_fold(fold, rows, base):
    work = base/f"fold_{fold}"
    work.mkdir(exist_ok=True, parents=True)
    checkpoint = work/"generator.pt"
    if checkpoint.is_file() and (work/"train_complete.json").is_file():
        print(f"Fold {fold}: checked completion marker",flush=True)
        return
    started=perf_counter()
    inputs, targets, samples, weight = prepare_train(fold,rows,work/"cache")
    cfg = dict(epochs=EPOCHS,steps=STEPS,batch=BATCH,seed=SEED+fold)
    schedule = core.batch_schedule(samples,cfg)
    core.write_csv(work/"training_centers.csv",samples)
    core.write_json(work/"schedule.json",[a.tolist() for a in schedule])
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    net = core.SmallUNet().to("cuda",memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    blank = np.zeros_like(targets[0],dtype=np.float32)
    valid = {}
    for s in samples:
        shape = (s["height"],s["width"])
        if shape not in valid:
            ys,xs=core.crop_slices(shape)
            item=blank.copy()
            item[:,ys,xs]=1
            valid[shape]=item
    log=[]
    for i,batches in enumerate(schedule,1):
        start=perf_counter()
        losses=[]
        for ids in batches:
            x=core.torch_array(inputs[ids],torch.float16)
            y=core.torch_array(targets[ids],torch.float32)
            active=core.torch_array(np.stack([valid[samples[k]["height"],samples[k]["width"]] for k in ids]),torch.float32)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",torch.float16):
                logits=net(x)
            loss=core.combined_loss(logits,y,active,weight)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Nonfinite loss in fold {fold}, epoch {i}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss))
        log.append(dict(fold=fold,epoch=i,steps=STEPS,loss=float(np.mean(losses)),weight=weight,
                        seconds=perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20))
        core.write_csv(work/"generator_training.csv",log)
        print(f"Fold {fold} epoch {i}/{EPOCHS} loss {log[-1]['loss']:.5f}",flush=True)
    tmp=checkpoint.with_suffix(".tmp")
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in net.state_dict().items()},
                    fold=fold,epochs=EPOCHS,weight=weight,train_exams=sorted({s["exam_id"] for s in samples}),
                    train_patients=sorted({s["patient_id"] for s in samples})),tmp)
    tmp.replace(checkpoint)
    core.write_json(work/"train_complete.json",dict(seconds=perf_counter()-started,epochs=EPOCHS,steps=STEPS,
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    print(f"Fold {fold} generator complete",flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",type=Path,default=Path(__file__).parent/"manifest.csv")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    torch.backends.cudnn.deterministic=True
    args.out.mkdir(exist_ok=True,parents=True)
    core.write_json(args.out/"generator_protocol.json",dict(epochs=EPOCHS,steps_per_epoch=STEPS,batch=BATCH,
                    seed=SEED,centers_per_train_exam=CENTERS,weight="sqrt sampled train voxel ratio clipped [1,64]",
                    input="PET and CT with native adjacent layers",checkpoint="fixed final epoch",threshold=.5,
                    lr=.0003,weight_decay=.0001,torch=torch.__version__,device=torch.cuda.get_device_name(0),
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest()))
    for fold,rows in list(partitions(args.manifest)):
        train_fold(fold,rows,args.out)


if __name__=="__main__":
    main()


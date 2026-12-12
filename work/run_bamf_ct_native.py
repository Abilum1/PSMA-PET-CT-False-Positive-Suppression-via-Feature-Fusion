import gc
import ctypes
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import SimpleITK as sitk
import torch
from scipy import ndimage

from cohort_paths import BASE, WEIGHTS, run_batch
from tumor_reading_core import (cli, completed, file_sha256, output_lock, publish_outputs,
                                staged_output, store_prediction, validate_geometry)

sys.path[:0] = [str(BASE / "nnunetv1"), str(WEIGHTS / "BAMF-CT/app/src")]
from nnunet.training.model_restore import load_model_and_checkpoint_files
from nnunet.training.network_training.network_trainer import NetworkTrainer
from run_carles import log_inference
from nnunet_v1_resampling import install, save_classes

NetworkTrainer.print_to_log_file = log_inference
install()


def fold_signature(weights, inputs, fold_ids):
    if not fold_ids or len(set(fold_ids)) != len(fold_ids) or any(i not in range(5) for i in fold_ids):
        raise ValueError(f"Invalid fold IDs: {fold_ids}")
    digest = hashlib.sha256(b"bamf-folds-v1")
    names = ("model_final_checkpoint.model", "model_final_checkpoint.model.pkl")
    required = [*(Path(p) for p in inputs),
                *(weights / f"fold_{i}" / name for i in fold_ids for name in names)]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty imaging input/model checkpoint: {path}")
        stat = path.stat()
        digest.update(repr((str(path.resolve()), stat.st_size, stat.st_mtime_ns)).encode())
    plans = weights / "plans.pkl"
    if plans.is_file():
        digest.update(file_sha256(plans).encode())
    return digest.hexdigest()


def read_geometry(path):
    header = sitk.ImageFileReader()
    header.SetFileName(str(path))
    header.ReadImageInformation()
    return header


def require_matching_geometry(image, reference, output):
    if (image.GetSize() != reference.GetSize()
            or not np.allclose(image.GetOrigin(),reference.GetOrigin(),atol=1e-3,rtol=0)
            or not np.allclose(image.GetSpacing(),reference.GetSpacing(),atol=1e-4,rtol=0)
            or not np.allclose(image.GetDirection(),reference.GetDirection(),atol=1e-5,rtol=0)):
        raise ValueError(f"Prediction grid differs from its original input: {output}")


def predict_folds(weights, inputs, folder, prefix, fold_ids=(0, 1, 2, 3, 4), *, signature=None):
    outputs = [folder / f"{prefix}_{i}.nii.gz" for i in fold_ids]
    receipts = [path.with_name(path.name + ".complete.json") for path in outputs]
    ready = [completed(path, receipt, signature) if signature is not None else path.is_file()
             for path,receipt in zip(outputs,receipts)]
    if all(ready):
        return
    reference = read_geometry(inputs[0]) if signature is not None else None
    trainer, checkpoints = load_model_and_checkpoint_files(
        str(weights), [fold_ids[0]], mixed_precision=True, checkpoint_name="model_final_checkpoint")
    trainer.network._bench_probabilities_only = True
    del checkpoints
    data, _, properties = trainer.preprocess_patient(inputs)
    settings = trainer.plans.get("segmentation_export_params", {})
    for output, receipt, fold, done in zip(outputs, receipts, fold_ids, ready):
        if done:
            continue
        filename = weights / f"fold_{fold}/model_final_checkpoint.model"
        checkpoint = torch.load(filename, map_location="cpu", weights_only=False)
        trainer.load_checkpoint_ram(checkpoint, train=False)
        del checkpoint
        segmentation, probabilities = trainer.predict_preprocessed_data_return_seg_and_softmax(
            data, do_mirroring=False, mirror_axes=(), use_sliding_window=True, step_size=0.75, use_gaussian=True,
            all_in_gpu=False, mixed_precision=True)
        del segmentation
        if not all(np.isfinite(channel).all() for channel in probabilities):
            raise ValueError(f"Nonfinite probabilities for {prefix} fold {fold}")
        probabilities = probabilities.transpose([0] + [i + 1 for i in trainer.transpose_backward])
        with staged_output(output) as staging:
            save_classes(probabilities, str(staging), properties, settings, trainer.regions_class_order)
            del probabilities
            if signature is None:
                publish_outputs(output,{output:staging})
            else:
                require_matching_geometry(read_geometry(staging),reference,output)
                store_prediction(output, staging, receipt, {"input_signature":signature})
        print(prefix, output.name, flush=True)
        cleanup()


def cleanup():
    gc.collect()
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).malloc_trim(0)
    torch.cuda.empty_cache()


def get_votes(folder, prefix, predicate, fold_ids, reference):
    votes = None
    for fold in fold_ids:
        path = folder / f"{prefix}_{fold}.nii.gz"
        image = sitk.ReadImage(str(path), sitk.sitkUInt8)
        require_matching_geometry(image,reference,path)
        selected = predicate(sitk.GetArrayViewFromImage(image))
        if votes is None:
            votes = selected.astype(np.uint8)
        else:
            votes += selected
    return votes >= math.ceil(0.6 * len(fold_ids))


def lung_filter(folder, reference, fold_ids):
    header = read_geometry(reference)
    lungs = get_votes(folder, "nsclc", lambda labels: labels > 0, fold_ids,header)
    components, _ = ndimage.label(lungs, structure=np.ones((3, 3, 3), dtype=bool))
    ids, sizes = np.unique(components, return_counts=True)
    order = np.argsort(-sizes, kind="stable")[1:3]
    lung_roi = np.isin(components, ids[order][sizes[order] > 20])
    if not lung_roi.any():
        raise ValueError("Lung localization returned no usable lung region")
    del components, lungs
    nodules = get_votes(folder, "nodules", lambda labels: labels == 1, fold_ids,header)
    result = sitk.GetImageFromArray((lung_roi & nodules).astype(np.uint8))
    result.SetOrigin(header.GetOrigin())
    result.SetSpacing(header.GetSpacing())
    result.SetDirection(header.GetDirection())
    return result


def run_ct(thin=False):
    np.float = float
    np.int = int
    torch.set_num_threads(4 if thin else 5)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    weights = WEIGHTS / "BAMF-checkpoints/3d_fullres"
    trainer = "nnUNetTrainerV2__nnUNetPlansv2.1"
    requested_folds = BASE / "bamf_ct_eval_folds.txt"
    fold_ids = (tuple(map(int, requested_folds.read_text().split()))
                if not thin and requested_folds.exists() else tuple(range(5)))
    lung_folds = (0,) if thin else fold_ids
    filter_folds = (0,) if thin else fold_ids
    print("BAMF-CT folds", fold_ids, flush=True)
    dest = BASE / "predictions/BAMF-CT"
    dest.mkdir(parents=True, exist_ok=True)
    def process(case, inputs):
        output = dest / f"{case}.nii.gz"
        receipt = output.with_name(output.name + ".complete.json")
        nodule_model = weights / "Task777_CT_Nodules" / trainer
        lung_model = weights / "Task775_CT_NSCLC_RG" / trainer
        with output_lock(dest / f"{case}.inference"):
            nodule_key = fold_signature(nodule_model, inputs, fold_ids)
            lung_key = fold_signature(lung_model, inputs, lung_folds)
            key = f"{nodule_key}:{lung_key}:{filter_folds}"
            if completed(output, receipt, key):
                return "cached"
            ref = sitk.ReadImage(inputs[0])
            validate_geometry(ref, inputs[0])
            intensity = sitk.GetArrayViewFromImage(ref)
            if np.iscomplexobj(intensity) or not np.isfinite(intensity).all():
                raise ValueError("CT contains invalid intensities")
            del intensity, ref
            folds = BASE / "bamf_ct_folds" / case
            folds.mkdir(parents=True, exist_ok=True)
            try:
                predict_folds(nodule_model, inputs, folds, "nodules", fold_ids, signature=nodule_key)
                cleanup()
                predict_folds(lung_model, inputs, folds, "nsclc", lung_folds, signature=lung_key)
                result = lung_filter(folds, inputs[0], filter_folds)
                if (fold_signature(nodule_model, inputs, fold_ids) != nodule_key
                        or fold_signature(lung_model, inputs, lung_folds) != lung_key):
                    raise RuntimeError("CT input or checkpoints changed during inference")
                with staged_output(output) as staging:
                    sitk.WriteImage(result, str(staging), True)
                    store_prediction(output,staging,receipt,{"input_signature":key})
                return "success"
            finally:
                cleanup()

    return run_batch("ct", "BAMF-CT-thin" if thin else "BAMF-CT", process)


if __name__ == "__main__":
    raise SystemExit(cli(run_ct))

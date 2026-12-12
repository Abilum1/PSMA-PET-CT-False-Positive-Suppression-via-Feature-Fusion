"""Verified native PET/CT inference with resumable per-case work directories."""
import gc
import hashlib
import importlib.util
import json
import sys

import numpy as np
import SimpleITK as sitk
import torch

from cohort_paths import BASE, WEIGHTS, run_batch
from run_bamf_ct_native import fold_signature, predict_folds
from bamf_registration import align_ct_to_pet, read_dicom_pair, write_registration
from tumor_reading_core import (cli, completed, file_sha256, output_lock, staged_output,
                                store_prediction, validate_geometry)
from nnunet.training import model_restore
from nnunet.training.network_training.nnUNetTrainerV2 import nnUNetTrainerV2

SOURCE = WEIGHTS / "BAMF-PETCT/app/src"


def register_organs_trainer():
    find = model_restore.recursive_find_python_class

    def find_trainer(folder, trainer_name, current_module):
        if trainer_name == "nnUNetTrainerV2_ep4000_nomirror":
            return nnUNetTrainerV2
        return find(folder, trainer_name, current_module)

    model_restore.recursive_find_python_class = find_trainer


def input_signature(raw):
    digest = hashlib.sha256(b"verified-petct-v3")
    for modality in ("wb", "pet"):
        directory = raw / modality
        if not directory.is_dir():
            raise ValueError(f"Missing DICOM directory: {modality}")
        files = sorted(p for p in directory.iterdir() if p.is_file())
        if not files:
            raise ValueError(f"Empty DICOM directory: {modality}")
        for path in files:
            stat = path.stat()
            digest.update(repr((modality, path.name, stat.st_size, stat.st_mtime_ns)).encode("utf-8"))
    return digest.hexdigest()


def prepare(raw, work, signature):
    pet, registered = (work / name for name in ("pet.nii.gz", "ct_registered.nii.gz"))
    receipt = work / "pet.complete.json"
    audit = registered.with_name(registered.name + ".registration.json")
    if completed(pet, receipt, signature):
        try:
            registration = json.loads(audit.read_text(encoding="utf-8"))
            if registration["image_sha256"] == file_sha256(registered):
                return pet, registered, registration
        except (OSError, ValueError, TypeError, KeyError):
            pass
    moving, fixed, same_frame = read_dicom_pair(raw / "wb", raw / "pet")
    image, registration = align_ct_to_pet(moving, fixed, same_frame=same_frame)
    write_registration(image, registration, registered)
    with staged_output(pet) as staging:
        sitk.WriteImage(fixed, str(staging), True)
        store_prediction(pet, staging, receipt, {"input_signature":signature})
    return pet, registered, json.loads(audit.read_text(encoding="utf-8"))


def main():
    np.float = float
    np.int = int
    register_organs_trainer()
    torch.set_num_threads(5)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    lesion_model = WEIGHTS / "BAMF-checkpoints/3d_fullres/Task762_PET_CT_Breast/nnUNetTrainerV2__nnUNetPlansv2.1"
    out = BASE / "predictions/BAMF-PETCT-verified"
    runs = BASE / "bamf_pet_folds_verified"

    def process(case, _):
        output = out / f"{case}.nii.gz"
        receipt = out / f"{case}.registration.json"
        raw = BASE / "dicom" / case
        with output_lock(out / f"{case}.inference"):
            source_key = input_signature(raw)
            organ_folders = sorted((WEIGHTS / "TotalSegmentator-Task251").rglob("plans.pkl"))
            if len(organ_folders) != 1:
                raise ValueError("TotalSegmentator v1 organ checkpoint unavailable")
            organs = organ_folders[0].parent
            lesion_key = fold_signature(lesion_model, (), tuple(range(5)))
            organ_key = fold_signature(organs, (), (0,))
            source = SOURCE / "lung_processor.py"
            processor_key = file_sha256(source)
            signature = hashlib.sha256(f"{source_key}:{lesion_key}:{organ_key}:{processor_key}".encode()).hexdigest()
            if completed(output, receipt, signature):
                return "cached"
            work = runs / f"{case}-{signature[:20]}"
            work.mkdir(parents=True, exist_ok=True)
            pet, registered, registration = prepare(raw, work, source_key)
            frames = file_sha256(registered) + file_sha256(pet)
            try:
                predict_folds(lesion_model, [str(registered), str(pet)], work, "lesion",
                              signature=lesion_key + frames)
                gc.collect()
                torch.cuda.empty_cache()
                predict_folds(organs, [str(registered)], work, "organs", (0,),
                              signature=organ_key + frames)
                gc.collect()
                torch.cuda.empty_cache()
                labelled = work / "combined.nii.gz"
                sys.path.insert(0, str(SOURCE))
                try:
                    spec = importlib.util.spec_from_file_location("bamf_pet_lung_processor", source)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                finally:
                    sys.path.pop(0)
                module.LungPostProcessor().postprocessing(
                    str(work), str(registered), str(work / "organs_0.nii.gz"), str(labelled), "lesion", 9)
                result = sitk.Cast(sitk.ReadImage(str(labelled)) == 2, sitk.sitkUInt8)
                validate_geometry(result, str(labelled))
                if not result.IsSameImageGeometryAs(sitk.ReadImage(str(pet)), 1e-4, 1e-5):
                    raise RuntimeError("PET/CT prediction geometry differs from the reference")
                if (input_signature(raw) != source_key or file_sha256(source) != processor_key
                        or fold_signature(lesion_model, (), tuple(range(5))) != lesion_key
                        or fold_signature(organs, (), (0,)) != organ_key):
                    raise RuntimeError("CT/PET inputs or checkpoints changed during inference")
                with staged_output(output) as staging:
                    sitk.WriteImage(result, str(staging), True)
                    registration.update(input_signature=signature, fold_directory=work.name)
                    store_prediction(output,staging,receipt,registration)
                return "success"
            finally:
                gc.collect()
                torch.cuda.empty_cache()

    return run_batch("petct", "BAMF-PETCT", process)


if __name__ == "__main__":
    raise SystemExit(cli(main))


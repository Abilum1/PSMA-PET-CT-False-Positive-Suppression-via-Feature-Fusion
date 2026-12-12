import sys
import traceback

import numpy as np
import torch

from cohort_paths import BASE, WEIGHTS, cases

sys.path.insert(0, str(BASE / "nnunetv1"))
from nnunet.inference.segmentation_export import save_segmentation_nifti_from_softmax
from nnunet.postprocessing.connected_components import load_postprocessing, load_remove_save
from nnunet.training.model_restore import load_model_and_checkpoint_files
from nnunet.training.network_training.network_trainer import NetworkTrainer
from nnunet_v1_resampling import install


def log_inference(self, *messages, **kwargs):
    if kwargs.get("also_print_to_console", True):
        print(*messages, flush=True)


if __name__ == "__main__":
    NetworkTrainer.print_to_log_file = log_inference
    install()
    np.float = float
    np.int = int
    torch.set_num_threads(6)
    models = [plan.parent for plan in (WEIGHTS / "Carles-CT").rglob("plans.pkl")
              if (plan.parent / "fold_0/model_final_checkpoint.model").exists()]
    if len(models) != 1:
        raise ValueError(f"Expected one Carles model root, found {len(models)}")
    weights = models[0]
    folds = [i for i in range(5) if
             (weights / f"fold_{i}/model_final_checkpoint.model").exists()]
    print(f"Using folds {folds}", flush=True)
    trainer, checkpoints = load_model_and_checkpoint_files(str(weights), folds, mixed_precision=True,
                                                           checkpoint_name="model_final_checkpoint")
    dest = BASE / "predictions/Carles-CT"
    dest.mkdir(exist_ok=True, parents=True)
    for case, inputs in cases("ct"):
        output = dest / f"{case}.nii.gz"
        if output.exists():
            continue
        try:
            print("Carles-CT", case, "started", flush=True)
            data, _, properties = trainer.preprocess_patient(inputs)
            ensemble = None
            for checkpoint in checkpoints:
                trainer.load_checkpoint_ram(checkpoint, train=False)
                _, probabilities = trainer.predict_preprocessed_data_return_seg_and_softmax(
                    data, do_mirroring=False, mirror_axes=(), use_sliding_window=True, step_size=0.75, use_gaussian=True,
                    all_in_gpu=False, mixed_precision=True)
                if ensemble is None:
                    ensemble = probabilities
                else:
                    ensemble += probabilities
            ensemble /= len(checkpoints)
            if trainer.transpose_backward is not None:
                ensemble = ensemble.transpose([0] + [i + 1 for i in trainer.transpose_backward])
            staging = dest / f"{case}.tmp.nii.gz"
            save_segmentation_nifti_from_softmax(ensemble, str(staging), properties, order=1)
            policy = weights / "postprocessing.json"
            if policy.exists():
                classes, sizes = load_postprocessing(str(policy))
                load_remove_save(str(staging), str(staging), classes, sizes)
            staging.replace(output)
            print("Carles-CT", case, "success", flush=True)
        except Exception:
            traceback.print_exc()

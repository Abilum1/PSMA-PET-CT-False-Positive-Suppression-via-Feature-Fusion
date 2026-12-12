"""Verify CT/PET pairing and resample CT onto the PET grid in physical LPS coordinates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from tumor_reading_core import (cli, file_sha256, physical_coverage, protect_outputs,
                                publish_outputs, staged_output, validate_geometry)


def reconcile_slice_geometry(image, positions, modality):
    """Tie volume index order to the DICOM positions of the files actually loaded."""
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    first, last = positions[0], positions[-1]
    unit_normal = np.cross(direction[:, 0], direction[:, 1])
    unit_normal /= np.linalg.norm(unit_normal)
    signed_step = float((last - first) @ unit_normal / (len(positions) - 1))
    if not np.isfinite(positions).all() or abs(signed_step) < 1e-5:
        raise ValueError(f"{modality}: invalid DICOM slice positions")
    expected = first + np.arange(len(positions))[:, None] * signed_step * unit_normal
    increments = np.diff(positions, axis=0) @ unit_normal
    residual = float(np.max(np.linalg.norm(positions - expected, axis=1)))
    if residual > .25 or np.any(np.abs(increments - signed_step) > min(.25, .25 * abs(signed_step))):
        raise ValueError(f"{modality}: irregular DICOM stack, maximum position error {residual:.3f} mm")
    original = np.asarray([image.TransformIndexToPhysicalPoint((0, 0, i)) for i in range(len(positions))])
    corrected = not np.allclose(positions, original, atol=.25, rtol=0)
    direction[:, 2] = np.sign(signed_step) * unit_normal
    image.SetOrigin(first.tolist())
    image.SetDirection(direction.ravel().tolist())
    image.SetSpacing((*image.GetSpacing()[:2], abs(signed_step)))
    return corrected


def dicom_series(folder, modality):
    reader = sitk.ImageSeriesReader()
    series = reader.GetGDCMSeriesIDs(str(folder))
    if len(series) != 1:
        raise ValueError(f"{modality}: expected one DICOM series, got {len(series)}")
    files = reader.GetGDCMSeriesFileNames(str(folder), series[0])
    if not files:
        raise ValueError(f"{modality}: empty DICOM series")
    reader.SetFileNames(files)
    reader.MetaDataDictionaryArrayUpdateOn()
    image = reader.Execute()
    validate_geometry(image, modality)
    tags = ("0010|0020", "0020|0052", "0008|0060")
    identity = None
    positions = []
    expected_orientation = np.asarray(image.GetDirection()).reshape(3, 3)[:, :2].T.ravel()
    for index in range(len(files)):
        values = tuple(reader.GetMetaData(index, tag).strip() if reader.HasMetaDataKey(index, tag) else ""
                       for tag in tags)
        if identity is None:
            identity = values
        if values != identity or not values[0] or values[2] != modality:
            raise ValueError(f"{modality}: inconsistent patient, frame or modality in DICOM stack")
        if len(files) > 1:
            position = reader.GetMetaData(index, "0020|0032")
            positions.append([float(value) for value in position.split(chr(92))])
            orientation = [float(value) for value in reader.GetMetaData(index, "0020|0037").split(chr(92))]
            spacing = [float(value) for value in reader.GetMetaData(index, "0028|0030").split(chr(92))]
            if (not np.allclose(orientation, expected_orientation, atol=1e-4, rtol=0)
                    or not np.allclose(spacing[::-1], image.GetSpacing()[:2], atol=.001, rtol=0)):
                raise ValueError(f"{modality}: inconsistent DICOM slice orientation or in-plane spacing")
    if positions:
        corrected = reconcile_slice_geometry(image, np.asarray(positions), modality)
        if corrected:
            data = sitk.GetArrayViewFromImage(image)
            for index in (0, len(files) // 2, len(files) - 1):
                single = sitk.GetArrayFromImage(sitk.ReadImage(files[index])).reshape(data[index].shape)
                if not np.array_equal(data[index], single):
                    raise ValueError(f"{modality}: decoded slice order could not be verified")
        image.SetMetaData("tumor_reading_stack_geometry_corrected", str(int(corrected)))
    return image, identity[:2]


def read_dicom_pair(ct_folder, pet_folder):
    ct, (ct_patient, ct_frame) = dicom_series(ct_folder, "CT")
    pet, (pet_patient, pet_frame) = dicom_series(pet_folder, "PT")
    if ct_patient != pet_patient:
        raise ValueError("CT/PET DICOM patient identifiers differ")
    return ct, pet, bool(ct_frame and ct_frame == pet_frame)


def align_ct_to_pet(ct, pet, *, same_frame=False, external=None, refine=True):
    """Use an explicit PET-to-CT transform or a verified DICOM frame."""
    if external is None and not same_frame:
        raise ValueError("CT/PET need a verified common DICOM frame or an explicit PET-to-CT LPS transform")
    for image, name in ((ct, "CT"), (pet, "PET")):
        validate_geometry(image, name)
        array = sitk.GetArrayViewFromImage(image)
        if np.iscomplexobj(array) or not np.isfinite(array).all():
            raise ValueError(f"{name}: expected finite real intensities")
    original_overlap = physical_coverage(ct, pet) if same_frame else None
    transform = external if external is not None else sitk.TranslationTransform(3)
    if transform.GetDimension() != 3 or not np.isfinite(
            transform.GetParameters() + transform.GetFixedParameters()).all():
        raise ValueError("PET-to-CT transform must be finite and three-dimensional")
    coverage = physical_coverage(ct, pet, transform)
    if coverage < .80:
        raise ValueError(f"CT covers only {coverage:.1%} of sampled PET grid centers after mapping")
    result = {"mode": "external_transform" if external is not None else "verified_dicom_frame",
              "same_dicom_frame": same_frame, "identity_pet_coverage": original_overlap,
              "final_pet_coverage": coverage, "transform_direction": "PET_LPS_to_CT_LPS"}
    key = "tumor_reading_stack_geometry_corrected"
    for name, image in (("ct", ct), ("pet", pet)):
        if image.HasMetaDataKey(key):
            result[f"{name}_stack_geometry_corrected"] = image.GetMetaData(key) == "1"
    if external is None and refine:
        # Keep the DICOM solution as baseline; the registration proposes only a limited translation.
        fixed = sitk.Cast(pet, sitk.sitkFloat32)
        moving = sitk.Cast(ct, sitk.sitkFloat32)
        if min(fixed.GetSize()) < 8 or min(moving.GetSize()) < 8:
            raise ValueError("CT/PET volumes are too small for translation refinement")
        method = sitk.ImageRegistrationMethod()
        method.SetNumberOfThreads(1)
        method.SetMetricAsMattesMutualInformation(24)
        method.SetMetricSamplingStrategy(method.RANDOM)
        method.SetMetricSamplingPercentage(.10, 20261212)
        method.SetOptimizerAsRegularStepGradientDescent(1., .001, 200)
        method.SetInitialTransform(sitk.TranslationTransform(3))
        method.SetInterpolator(sitk.sitkLinear)
        proposal = method.Execute(fixed, moving)
        shift = np.asarray(proposal.TransformPoint((0., 0., 0.)))
        if not np.isfinite(shift).all():
            raise ValueError("CT/PET registration returned a nonfinite translation")
        proposed_coverage = physical_coverage(ct, pet, proposal)
        result.update(proposed_shift_mm=shift.tolist(), proposed_pet_coverage=proposed_coverage,
                      optimizer_valid_points=int(method.GetMetricNumberOfValidPoints()),
                      optimizer_stop=method.GetOptimizerStopConditionDescription())
        if np.linalg.norm(shift) > 15 or proposed_coverage < max(.80, coverage - .03):
            result["refinement_decision"] = "rejected_shift_or_coverage"
        else:
            # Evaluate both candidates on the same deterministic subset of PET voxels
            # supported by both mappings so changes in background do not drive the comparison.
            check = sitk.Shrink(fixed, [2, 2, 2])
            common = sitk.Image(check.GetSize(), sitk.sitkUInt8) + 1
            common.CopyInformation(check)
            support = sitk.Image(ct.GetSize(), sitk.sitkUInt8) + 1
            support.CopyInformation(ct)
            for mapping in (transform, proposal):
                common = common & sitk.Resample(support, check, mapping, sitk.sitkNearestNeighbor, 0)
            def metric(mapping):
                evaluator = sitk.ImageRegistrationMethod()
                evaluator.SetNumberOfThreads(1)
                evaluator.SetMetricAsMattesMutualInformation(24)
                evaluator.SetMetricFixedMask(common)
                evaluator.SetInterpolator(sitk.sitkLinear)
                evaluator.SetInitialTransform(mapping)
                score = -float(evaluator.MetricEvaluate(check, moving))
                if not np.isfinite(score):
                    raise ValueError("Nonfinite mutual information")
                return score
            before, after = metric(transform), metric(proposal)
            result.update(identity_mi=before, proposed_mi=after,
                          refinement_decision="rejected_no_mi_gain")
            if after - before >= .001:
                transform = proposal
                result.update(mode="verified_frame_translation", final_pet_coverage=proposed_coverage,
                              refinement_decision="accepted")
    result["transform"] = transform.GetName()
    result["transform_parameters"] = list(transform.GetParameters())
    result["transform_fixed_parameters"] = list(transform.GetFixedParameters())
    # Preserve PET values and sampling. CT is the only resampled channel.
    registered = sitk.Resample(ct, pet, transform, sitk.sitkLinear, -1024., sitk.sitkFloat32)
    if not registered.IsSameImageGeometryAs(pet):
        raise RuntimeError("Registered CT does not match the PET reference grid")
    return registered, result


def write_registration(image, report, destination):
    if not destination.name.endswith((".nii", ".nii.gz")):
        raise ValueError("Registered CT output must end in .nii or .nii.gz")
    audit = destination.with_name(destination.name + ".registration.json")
    with staged_output(destination) as image_stage, staged_output(audit) as audit_stage:
        sitk.WriteImage(image, str(image_stage), True)
        audit_stage.write_text(json.dumps(dict(report, image_sha256=file_sha256(image_stage)),
                                          indent=2, allow_nan=False), encoding="utf-8")
        publish_outputs(destination, {destination:image_stage, audit:audit_stage})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ct", "pet", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--pet-to-ct-transform", type=Path)
    parser.add_argument("--frame-only", action="store_true",
                        help="Use the confirmed common DICOM frame without image-based refinement")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    audit = args.out.with_name(args.out.name + ".registration.json")
    protect_outputs([args.out, audit], [args.ct, args.pet, args.pet_to_ct_transform])
    if any(p.resolve().is_relative_to(folder.resolve())
           for p in (args.out, audit) for folder in (args.ct, args.pet) if folder.is_dir()):
        parser.error("Write registration outputs outside the source DICOM folders")
    if args.frame_only and args.pet_to_ct_transform:
        parser.error("--frame-only and --pet-to-ct-transform cannot be combined")
    external = sitk.ReadTransform(str(args.pet_to_ct_transform)) if args.pet_to_ct_transform else None
    if args.ct.is_dir() and args.pet.is_dir():
        ct, pet, same_frame = read_dicom_pair(args.ct, args.pet)
    elif args.ct.is_file() and args.pet.is_file() and external is not None:
        ct, pet = (sitk.ReadImage(str(path)) for path in (args.ct, args.pet))
        same_frame = False
    else:
        parser.error("Supply two DICOM folders, or two NIfTI files plus an explicit PET-to-CT transform")
    aligned, report = align_ct_to_pet(ct, pet, same_frame=same_frame, external=external,
                                      refine=not args.frame_only)
    if args.pet_to_ct_transform:
        report["external_transform_sha256"] = hashlib.sha256(args.pet_to_ct_transform.read_bytes()).hexdigest()
    write_registration(aligned, report, args.out)


if __name__ == "__main__":
    raise SystemExit(cli(main))


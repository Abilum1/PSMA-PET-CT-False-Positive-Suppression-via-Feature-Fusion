"""Exercise the frozen rules on generated intensities and labels only."""
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from apply_latest_tumor_reading import apply_nodule, apply_tumor
from bamf_registration import align_ct_to_pet, reconcile_slice_geometry, write_registration
from cohort_paths import run_batch
from tumor_reading_core import (aligned, boxes, completed, output_lock, pixels,
                                protect_outputs, publish_outputs, store_prediction)


def expect_error(action, detail):
    try:
        action()
    except ValueError as error:
        assert detail in str(error), str(error)
    else:
        raise AssertionError(f"Expected failure matching {detail!r}")


def check_geometry(folder):
    reader_volume = sitk.Image((7, 8, 5), sitk.sitkInt16)
    positions = np.zeros((5, 3))
    positions[:, 2] = 20. - 2.5 * np.arange(5)
    assert reconcile_slice_geometry(reader_volume, positions, "CT")
    assert reader_volume.TransformIndexToPhysicalPoint((0, 0, 4)) == (0., 0., 10.)
    irregular = positions.copy()
    irregular[2, 2] -= 1.
    expect_error(lambda: reconcile_slice_geometry(reader_volume, irregular, "CT"), "irregular")
    pet = sitk.GetImageFromArray(np.zeros((12, 14, 16), np.float32))
    pet.SetSpacing((1.5, 2., 3.))
    pet.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
    ct_array = np.arange(12 * 14 * 16, dtype=np.float32).reshape(12, 14, 16)
    ct = sitk.GetImageFromArray(ct_array)
    ct.CopyInformation(pet)
    ct.SetOrigin((80., -4., 5.))
    expect_error(lambda: align_ct_to_pet(ct, pet, refine=False), "verified common DICOM frame")
    expect_error(lambda: align_ct_to_pet(ct, pet, same_frame=True, refine=False), "covers only")
    external = sitk.TranslationTransform(3, ct.GetOrigin())
    registered, audit = align_ct_to_pet(ct, pet, external=external)
    assert registered.IsSameImageGeometryAs(pet)
    assert np.array_equal(sitk.GetArrayFromImage(registered), ct_array)
    assert audit["mode"] == "external_transform"
    # A long LPS-X box runs along the image Y index after the 90-degree rotation.
    point = np.asarray(pet.TransformIndexToPhysicalPoint((7, 7, 5)))
    half = np.array([6., 1.6, 1.6])
    mask = np.zeros((12, 14, 16), np.uint16)
    selected = pixels(pet, mask, point-half, point+half, 1., "box")
    mask.flat[selected] = 1
    assert mask[5, 10, 7] and not mask[5, 7, 10]
    destination = folder / "registered.nii.gz"
    write_registration(registered, audit, destination)
    assert sitk.ReadImage(str(destination)).IsSameImageGeometryAs(pet)
    path = folder / "disjoint.nii.gz"
    sitk.WriteImage(ct, str(path))
    expect_error(lambda: aligned(path, pet, role="ct"), "no sampled physical overlap")
    expect_error(lambda: protect_outputs([path], [path]), "distinct")
    bad = folder / "bad-box.json"
    bad.write_text('[{"low":[2,0,0],"high":[1,2,2],"score":0.5}]', encoding="utf-8")
    expect_error(lambda: boxes(bad), "invalid LPS bounds")


def check_publication(folder):
    output, audit = (folder / name for name in ("mask.dat", "audit.json"))
    first, second = (folder / name for name in ("first.tmp", "second.tmp"))
    output.write_bytes(b"old mask")
    audit.write_bytes(b"old audit")
    first.write_bytes(b"new mask")
    second.write_bytes(b"new audit")
    original_replace = Path.replace

    def deny_second(source, target):
        if source == second:
            raise PermissionError("injected commit failure")
        return original_replace(source, target)

    with patch.object(Path, "replace", deny_second):
        try:
            publish_outputs(output,{output:first,audit:second})
        except PermissionError:
            pass
        else:
            raise AssertionError("Expected commit failure")
    assert output.read_bytes() == b"old mask" and audit.read_bytes() == b"old audit"
    try:
        with output_lock(output), output_lock(output):
            raise AssertionError("Concurrent writer unexpectedly acquired the lock")
    except RuntimeError as error:
        assert "another process" in str(error)
    first.write_bytes(b"new mask")
    store_prediction(output,first,audit,{"input_signature":"first"})
    assert completed(output,audit,"first") and not completed(output,audit,"changed")
    output.write_bytes(b"corrupt")
    assert not completed(output,audit,"first")
    audit.write_text("{",encoding="utf-8")
    assert not completed(output,audit,"first")


def check_batch(folder):
    base = folder / "batch"
    fixture = {"a_bad": "{", "b_fail": '{"case":"b_fail","groups":[{"ct":"ct.nii.gz"}]}',
               "c_ok": '{"case":"c_ok","groups":[{"ct":"ct.nii.gz"}]}'}
    for case, text in fixture.items():
        manifest = base / "images" / case / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(text,encoding="utf-8")
    seen = []

    def process(case, _):
        seen.append(case)
        if case == "b_fail_ct0":
            raise FileNotFoundError("missing checkpoint")
        return "success"

    with patch("cohort_paths.BASE",base), patch.dict(os.environ,{"BENCHMARK_WAIT":""}):
        with patch.dict(os.environ):
            os.environ.pop("BENCHMARK_ONLY",None)
            assert run_batch("ct","mixed",process)==1
            assert seen==["b_fail_ct0","c_ok_ct0"]
        with patch.dict(os.environ,{"BENCHMARK_ONLY":"absent"}):
            assert run_batch("ct","empty",process)==1
        with patch.dict(os.environ,{"BENCHMARK_ONLY":"absent","BENCHMARK_WAIT":"1",
                                    "BENCHMARK_WAIT_TIMEOUT":"0.01"}):
            assert run_batch("ct","timeout",process)==1
    reports = {p.name.split("-")[0]:json.loads(p.read_text()) for p in (base/"inference_reports").glob("*.json")}
    assert {r["status"] for r in reports["mixed"]["cases"]}=={"failed","success","invalid_manifest"}
    assert reports["empty"]["cases"][0]["status"]=="empty_batch"
    assert reports["timeout"]["cases"][0]["status"]=="batch_error"


def main():
    grid=np.zeros((32,32,32),np.uint16)
    grid[3:7,3:7,3:7]=27
    hu=np.full(grid.shape,-430,np.int16)
    lung=np.ones(grid.shape,bool)
    anatomy=np.zeros(grid.shape,np.uint8)
    ref=sitk.GetImageFromArray(grid)
    with tempfile.TemporaryDirectory() as scratch:
        check_geometry(Path(scratch))
        check_publication(Path(scratch))
        check_batch(Path(scratch))
        paths=[Path(scratch)/f'{i}.json' for i in range(3)]
        box=dict(low=[14.,14.,14.], high=[19.,19.,19.])
        for path,s in zip(paths,(.04,.12,.62)):
            path.write_text(json.dumps([box|dict(score=s)]),encoding='utf-8')
        new,audit=apply_nodule(ref,grid,hu,anatomy,lung,*paths)
        assert len(audit)==1 and (new==17000).sum()>0
        assert np.array_equal(new[grid>0],grid[grid>0])
        control,changes=apply_tumor(ref,grid,hu,anatomy)
        assert not changes and np.array_equal(control,grid)
    print('PASS: frozen outputs, geometry, output rollback and locking, corrupt cache and batch failures')


if __name__=='__main__':
    main()

"""Native-grid quantitative ROI variants. Uses only images and upstream masks."""
import argparse
from datetime import datetime
from itertools import product
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from tumor_reading_core import (cli, protect_outputs, publish_outputs, staged_output,
                                validate_geometry)

IDENTITY = sitk.Transform(3, sitk.sitkIdentity)


def suvbw_factor(ds):
    """Supported GML/BW and BQML/START FDG PET paths with explicit timing checks."""
    units = str(ds.Units)
    if units == "GML" and str(getattr(ds,"SUVType","BW")) == "BW":
        return 1.
    if units != "BQML" or str(getattr(ds,"DecayCorrection","")) != "START":
        raise ValueError("PET units or decay reference do not support verified SUVbw")
    if not {"ATTN","DECY"}.issubset(ds.CorrectedImage):
        raise ValueError("PET attenuation and decay corrections are required")
    agent, = ds.RadiopharmaceuticalInformationSequence
    tracer = str(getattr(agent,"Radiopharmaceutical",""))
    if not tracer and getattr(agent,"RadiopharmaceuticalCodeSequence",None):
        tracer = str(agent.RadiopharmaceuticalCodeSequence[0].CodeMeaning)
    if "fdg" not in tracer.lower() and "fluorodeoxyglucose" not in tracer.lower():
        raise ValueError("FDG tracer is unverified")
    offset = str(getattr(ds,"TimezoneOffsetFromUTC",""))

    def parse(value):
        value = str(value)
        explicit = len(value) > 5 and value[-5] in "+-"
        if explicit and offset and value[-5:] != offset:
            raise ValueError("Conflicting PET timing timezone offsets")
        tz = value[-5:] if explicit else offset
        stamp = value[:-5] if explicit else value
        pattern = "%Y%m%d%H%M%S" + (".%f" if "." in stamp else "") + ("%z" if tz else "")
        return datetime.strptime(stamp+tz,pattern)

    series = parse(str(ds.SeriesDate)+str(ds.SeriesTime))
    acquisition = parse(str(ds.AcquisitionDate)+str(ds.AcquisitionTime))
    if series > acquisition:
        raise ValueError("PET series time is later than acquisition time")
    if getattr(agent,"RadiopharmaceuticalStartDateTime",None):
        injected = parse(agent.RadiopharmaceuticalStartDateTime)
    else:
        injected = parse(str(ds.SeriesDate)+str(agent.RadiopharmaceuticalStartTime))
    elapsed = (series-injected).total_seconds()
    mass, dose, half = (float(value) for value in (ds.PatientWeight,agent.RadionuclideTotalDose,
                                                  agent.RadionuclideHalfLife))
    if not np.isfinite([mass,dose,half]).all() or min(mass,dose,half) <= 0 or not 0 <= elapsed <= 14400:
        raise ValueError("PET dose, weight, half-life or injection interval is invalid")
    decayed_dose=dose*2**(-elapsed/half)
    if not np.isfinite(decayed_dose) or decayed_dose<=0:
        raise ValueError("Decay-corrected PET dose is invalid")
    return mass*1000/decayed_dose


def validated_pet_factor(folder, pet=None):
    import pydicom

    ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(folder))
    if len(ids) != 1:
        raise ValueError("SUVbw requires one PET series")
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder),ids[0])
    if not files:
        raise ValueError("PET series contains no images")
    headers = [pydicom.dcmread(files[i],stop_before_pixels=True)
               for i in sorted({0,len(files)//2,len(files)-1})]
    try:
        factors = np.asarray([suvbw_factor(ds) for ds in headers])
    except (AttributeError,TypeError) as error:
        raise ValueError("Incomplete or inconsistent SUVbw metadata") from error
    if len({str(ds.Units) for ds in headers}) != 1 or not np.allclose(factors,factors[0],atol=0,rtol=1e-6):
        raise ValueError("SUVbw metadata differs across the sampled PET slices")
    if pet is not None and len(files) > 1:
        ds = pydicom.dcmread(files[len(files)//2])
        pos = [float(x) for x in ds.ImagePositionPatient]
        z = pet.TransformPhysicalPointToIndex(pos)[2]
        expected = ds.pixel_array.astype(np.float64)*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
        observed = sitk.GetArrayViewFromImage(pet)[z]
        if not np.allclose(expected,observed,atol=1e-4,rtol=1e-5):
            raise ValueError("PET DICOM rescale check did not match the decoded native image")
    return float(factors[0])


def crop_around(mask, reference, padding_mm=0.):
    bounds = product(*[(-.5,n-.5) for n in mask.GetSize()])
    vertices = np.asarray([reference.TransformPhysicalPointToContinuousIndex(
        mask.TransformContinuousIndexToPhysicalPoint(point)) for point in bounds])
    pad = np.ceil(padding_mm / np.asarray(reference.GetSpacing())).astype(int) + 1
    low = np.maximum(np.floor(vertices.min(0)).astype(int)-pad, 0)
    high = np.minimum(np.ceil(vertices.max(0)).astype(int)+pad+1, reference.GetSize())
    if np.any(high <= low):
        return None
    return sitk.RegionOfInterest(reference,(high-low).tolist(),low.tolist())


def project(mask, reference):
    if mask.IsSameImageGeometryAs(reference):
        return mask
    return sitk.Resample(mask,reference,IDENTITY,sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)


def image_of(mask, ref):
    result = sitk.GetImageFromArray(mask.astype(np.uint8))
    result.CopyInformation(ref)
    return result


def hu_candidates(mask, ct, instances=None, ident=None):
    crop = crop_around(mask,ct,4.)
    if crop is None:
        raise ValueError("Instance is outside the CT field of view")
    roi = project(mask,crop)
    seed = sitk.GetArrayFromImage(roi)>0
    if not seed.any():
        raise ValueError("Instance contains no native CT voxels")
    hu = sitk.GetArrayViewFromImage(crop)
    if not np.isfinite(hu).all():
        raise ValueError("CT neighborhood contains invalid intensities")
    spacing = crop.GetSpacing()[::-1]
    d_out = ndi.distance_transform_edt(~seed,sampling=spacing)
    d_in = ndi.distance_transform_edt(seed,sampling=spacing)
    allowed = np.ones_like(seed)
    if instances is not None:
        neighboring = sitk.Resample(instances,crop,IDENTITY,sitk.sitkNearestNeighbor,0,instances.GetPixelID())
        labels = sitk.GetArrayViewFromImage(neighboring)
        allowed = (labels==0) | (labels==ident)
    diameter = np.cbrt(6*seed.sum()*np.prod(spacing)/np.pi)
    shell = (d_out > 0) & (d_out <= 2.5)
    inner = seed & (d_in >= np.quantile(d_in[seed],.55))
    med_inside = float(np.median(hu[inner]))
    med_shell = float(np.median(hu[shell])) if shell.any() else med_inside
    contrast = med_inside - med_shell
    annex = np.zeros_like(seed)
    if contrast >= 80:
        threshold = med_shell + .30 * contrast
        annulus = (d_out > 0) & (d_out <= min(2., max(1., .22*diameter)))
        admissible = annulus & allowed & (hu >= threshold)
        annex = ndi.binary_propagation(seed,mask=seed|admissible,structure=ndi.generate_binary_structure(3,1)) & ~seed
    return crop,hu,{"original":seed, "grow_0p8":seed|((d_out<=.8)&allowed),
                    "grow_1p2":seed|((d_out<=1.2)&allowed),
                    "grow_1p8":seed|((d_out<=1.8)&allowed), "edge":seed|annex,
                    "shrink_0p8":seed & (d_in>.8)}, diameter


def nearest_stats(roi, pet):
    local = crop_around(roi,pet)
    if local is None:
        return None
    projected = project(roi,local)
    selected = sitk.GetArrayViewFromImage(projected)
    values = sitk.GetArrayViewFromImage(local)[selected>0]
    if not len(values):
        return None
    if not np.isfinite(values).all():
        raise ValueError("PET ROI contains invalid intensities")
    return len(values), float(np.mean(values,dtype=np.float64)), float(values.max())


def occupancy_stats(roi, pet):
    """Estimate coverage of native PET voxels from the centers of the finer CT ROI."""
    mask = sitk.GetArrayViewFromImage(roi)
    xyz = np.argwhere(mask)[:,::-1]
    if not len(xyz):
        return None
    rd = np.asarray(roi.GetDirection()).reshape(3,3)
    pd = np.asarray(pet.GetDirection()).reshape(3,3)
    physical = (xyz * roi.GetSpacing()) @ rd.T + roi.GetOrigin()
    coord = (physical-pet.GetOrigin()) @ pd / pet.GetSpacing()
    index = np.floor(coord+.5).astype(np.intp)
    keep = ((index>=0)&(index<pet.GetSize())).all(1)
    if not keep.any():
        return None
    index = index[keep][:,::-1]
    shape=pet.GetSize()[::-1]
    ids, count = np.unique(np.ravel_multi_index(index.T,shape),return_counts=True)
    v = sitk.GetArrayViewFromImage(pet).reshape(-1)[ids]
    if not np.isfinite(v).all():
        raise ValueError("PET ROI contains nonfinite intensity")
    # A peripheral intersection can contribute to the mean. Require overlap
    # support before the voxel can contribute to the maximum.
    representative = count >= max(1, np.ceil(.20*count.max()))
    return len(v),float(np.average(v,weights=count)),float(v[representative].max())


def trim_peripheral_air(seed, hu, spacing):
    distance=ndi.distance_transform_edt(seed,sampling=spacing)
    core=float(np.median(hu[seed & (distance>=np.quantile(distance[seed],.6))]))
    if core <= -240:
        return seed
    remove=seed & (distance<=1.5) & (hu<min(-400.,core-200.))
    if not remove.any() or remove.sum()>.10*seed.sum():
        return seed
    return seed & ~remove


def measure_instance(roi, ct, cohort, *, instances=None, ident=None, pet=None, scale=None):
    crop, hu, variants, diameter = hu_candidates(roi,ct,instances,ident)
    if cohort not in ("nodule","tumor"):
        raise ValueError(f"Unknown ROI profile: {cohort}")
    base = variants["original"]
    if cohort == "nodule":
        hu_rule,opt="edge",variants["edge"]
    else:
        opt=trim_peripheral_air(base,hu,crop.GetSpacing()[::-1])
        hu_rule="trim_peripheral_air" if opt is not base else "original"
        if opt is base and diameter < 5:
            hu_rule,opt="edge",variants["edge"]
        elif opt is base and diameter >= 10 and variants["shrink_0p8"].any():
            hu_rule,opt="shrink_0p8",variants["shrink_0p8"]
    row = dict(diameter_eq_mm=float(diameter),hu_roi=hu_rule,hu_mean_original=float(np.mean(hu[base],dtype=np.float64)),
               hu_mean_optimized=float(np.mean(hu[opt],dtype=np.float64)),hu_voxels_original=int(base.sum()),
               hu_voxels_optimized=int(opt.sum()))
    if pet is None:
        return row
    if scale is None or not np.isfinite(scale) or scale<=0:
        raise ValueError("A verified positive native PET SUVbw factor is required")
    pet_rule = "edge" if cohort=="nodule" else "grow_0p8" if diameter<6 else "original"
    original = nearest_stats(roi,pet)
    corrected_roi = image_of(variants[pet_rule],crop)
    corrected = nearest_stats(corrected_roi,pet)
    weighted = occupancy_stats(corrected_roi,pet) if cohort=="tumor" and pet_rule=="grow_0p8" else None
    if corrected is None and original is not None:
        corrected = original
        pet_rule = "original_fallback"
    original_n, original_mean, original_max = original or (0,None,None)
    optimized_n, optimized_mean, optimized_max = corrected or (0,None,None)
    if weighted:
        optimized_mean = weighted[1]
    row.update(suv_roi=pet_rule, suv_mean_method="coverage_weighted" if weighted else "nearest",
               pet_native_voxels_original=original_n,pet_native_voxels_optimized=optimized_n,
               suv_mean_original=None if original_mean is None else original_mean*scale,
               suv_max_original=None if original_max is None else original_max*scale,
               suv_mean_optimized=None if optimized_mean is None else optimized_mean*scale,
               suv_max_optimized=None if optimized_max is None else optimized_max*scale)
    return row


def main(measure=measure_instance):
    from bamf_registration import dicom_series, read_dicom_pair

    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("ct","instances","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--pet-dicom",type=Path)
    parser.add_argument("--cohort",choices=("nodule","tumor"),required=True)
    args=parser.parse_args()
    if args.out.suffix.lower() != ".json":
        parser.error("--out must end in .json")
    protect_outputs([args.out],[args.ct,args.instances,args.pet_dicom])
    for folder in (args.ct,args.pet_dicom):
        if folder is not None and folder.is_dir() and args.out.resolve().is_relative_to(folder.resolve()):
            parser.error("Quantitative output must be outside source DICOM directories")
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    pet,scale=None,None
    if args.pet_dicom is not None:
        if not args.ct.is_dir() or not args.pet_dicom.is_dir():
            parser.error("--pet-dicom needs paired raw CT and PET DICOM folders")
        ct,pet,same_frame = read_dicom_pair(args.ct,args.pet_dicom)
        if not same_frame:
            raise ValueError("Native PET quantitation requires a verified common DICOM frame")
        scale = validated_pet_factor(args.pet_dicom,pet)
    else:
        ct = dicom_series(args.ct,"CT")[0] if args.ct.is_dir() else sitk.ReadImage(str(args.ct))
    instances=sitk.ReadImage(str(args.instances))
    for image,name in ((ct,"CT"),(instances,"instances")):
        validate_geometry(image,name)
    labels=sitk.GetArrayViewFromImage(instances)
    if not np.issubdtype(labels.dtype,np.integer) or labels.min()<0 or labels.max()>65535:
        raise ValueError("Expected nonnegative uint16-compatible instance labels")
    bounds=ndi.find_objects(labels)
    out=[]
    for ident,box in enumerate(bounds,1):
        if box is None:
            continue
        low=[axis.start for axis in box][::-1]
        size=[axis.stop-axis.start for axis in box][::-1]
        reference=sitk.RegionOfInterest(instances,size,low)
        roi=image_of(labels[box]==ident,reference)
        out.append(dict(instance=ident,**measure(roi,ct,args.cohort,instances=instances,
                                                ident=ident,pet=pet,scale=scale)))
    with staged_output(args.out) as stage:
        stage.write_text(json.dumps({"cohort":args.cohort,"pet_suvbw_factor":scale,"lesions":out},
                                    indent=2,allow_nan=False),encoding="utf-8")
        publish_outputs(args.out,{args.out:stage})


if __name__=="__main__":
    raise SystemExit(cli(main))


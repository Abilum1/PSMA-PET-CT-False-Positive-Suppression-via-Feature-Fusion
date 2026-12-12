"""Boundary-weighted CT and native-PET quantitation candidates."""
from itertools import product

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from quantitative_roi import (crop_around, hu_candidates, image_of, measure_instance,
                              nearest_stats, occupancy_stats, main, IDENTITY)
from tumor_reading_core import cli


def soft_hu(crop, hu, seed, allowed, radius, taper):
    spacing=crop.GetSpacing()[::-1]
    outer=ndi.distance_transform_edt(~seed,sampling=spacing)
    inner=ndi.distance_transform_edt(seed,sampling=spacing)
    background=hu[(outer>radius)&(outer<=radius+1.5)&allowed]
    if not background.size:
        return None
    baseline=float(np.median(background))
    core=float(np.median(hu[seed & (inner>=np.quantile(inner[seed],.55))]))
    if core-baseline<80:
        return None
    shell=(outer>0)&(outer<=radius)&allowed
    fraction=np.clip((hu.astype(np.float64)-baseline)/(core-baseline),0.,1.)
    eligible=shell & (fraction>=.10)
    connected=ndi.binary_propagation(seed,mask=seed|eligible,structure=ndi.generate_binary_structure(3,1)) & ~seed
    weight=(np.maximum(0,1-outer/(radius+.5))**taper)*fraction
    weights=weight[connected]
    # A small detected seed can miss most of a nodule. Cap weighted growth at
    # twice the seed volume to keep the measurement near the same lesion.
    total=weights.sum()
    mass=min(total,2*seed.sum())
    if total<=0:
        return None
    return float((np.sum(hu[seed],dtype=np.float64)+np.dot(hu[connected],weights)*mass/total)/(seed.sum()+mass))


def fractional_pet(roi,pet):
    local=crop_around(roi,pet, max(pet.GetSpacing())/2)
    if local is None:
        return None
    weights=np.zeros(tuple(local.GetSize()[::-1]),np.uint8)
    direction=np.asarray(local.GetDirection()).reshape(3,3)
    spacing=np.asarray(local.GetSpacing())
    for offset in product((-.25,.25),repeat=3):
        shift=direction@(spacing*np.asarray(offset))
        mapping=sitk.TranslationTransform(3,shift.tolist())
        sample=sitk.Resample(roi,local,mapping,sitk.sitkNearestNeighbor,0,sitk.sitkUInt8)
        weights+=sitk.GetArrayViewFromImage(sample)
    valid=weights>0
    if not valid.any():
        return None
    activity=sitk.GetArrayViewFromImage(local)
    raw=activity[valid]
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite native PET samples")
    # Peak uses the unmodified values of PET voxels with spatial support.
    support=weights>=max(2,np.ceil(float(weights.max())/3))
    return (float(np.average(raw,weights=weights[valid])),
            float(activity[support].max()) if support.any() else None)


def nodule_hu_options(roi,ct,instances,ident,settings=None,counts=None):
    crop,hu,variants,diameter=hu_candidates(roi,ct,instances,ident)
    seed=variants["original"]
    result={}
    if diameter>=12:
        return result
    spacing=np.asarray(crop.GetSpacing()[::-1])
    outer=ndi.distance_transform_edt(~seed,sampling=spacing)
    inner=ndi.distance_transform_edt(seed,sampling=spacing)
    adjacent=sitk.Resample(instances,crop,IDENTITY,sitk.sitkNearestNeighbor,0,instances.GetPixelID())
    labels=sitk.GetArrayViewFromImage(adjacent)
    allowed=(labels==0)|(labels==ident)
    background=hu[(outer>=2.4)&(outer<=3.8)&allowed]
    if not background.size:
        return result
    smooth=ndi.gaussian_filter(hu.astype(np.float32),.45/spacing)
    dark=float(np.median(background))
    core=float(np.median(smooth[seed & (inner>=np.quantile(inner[seed],.55))]))
    if core-dark<80:
        return result
    for radius,fraction in settings or product((1.35,1.8,2.25),(.10,.20,.30)):
        nearby=(outer<=radius)&allowed & (smooth>=dark+fraction*(core-dark))
        region=ndi.binary_propagation(seed,mask=seed|nearby,structure=ndi.generate_binary_structure(3,1))
        if region.sum()>6*seed.sum():
            continue
        value=float(np.mean(hu[region],dtype=np.float64))
        name=f"hu_connected_{radius:g}_{fraction:g}"
        result[name]=value
        if counts is not None:
            counts[name]=int(region.sum())
        if diameter<8:
            result[f"hu_under8_{radius:g}_{fraction:g}"]=value
    return result


def candidates(roi,ct,cohort,instances,ident,pet=None,scale=None):
    base=measure_instance(roi,ct,cohort,instances=instances,ident=ident,pet=pet,scale=scale)
    crop,hu,masks,diameter=hu_candidates(roi,ct,instances,ident)
    seed=masks["original"]
    adjacent=sitk.Resample(instances,crop,IDENTITY,sitk.sitkNearestNeighbor,0,instances.GetPixelID())
    labels=sitk.GetArrayViewFromImage(adjacent)
    allowed=(labels==0)|(labels==ident)
    options={"hu_legacy":base["hu_mean_optimized"]}
    for radius in (1.5,2.2,2.8):
        for taper in (.5,1.):
            value=soft_hu(crop,hu,seed,allowed,radius,taper)
            if value is not None:
                options[f"hu_soft_{radius:g}_{taper:g}"]=value
                if diameter<8:
                    options[f"hu_small_{radius:g}_{taper:g}"]=value
    if pet is not None:
        for kind in ("mean","max"):
            options[f"pet_{kind}_legacy"]=base[f"suv_{kind}_optimized"]
            options[f"pet_{kind}_raw"]=base[f"suv_{kind}_original"]
        for name in ("original","edge","grow_0p8"):
            if name!="original" and diameter>20:
                continue
            region=image_of(masks[name],crop)
            for method, fn in (("fractional",fractional_pet),("nearest",nearest_stats),("forward",occupancy_stats)):
                values=fn(region,pet)
                if values is not None:
                    suv_mean,suv_max=values if method=="fractional" else values[1:]
                    options[f"pet_mean_{name}_{method}"]=suv_mean*scale
                    if suv_max is not None:
                        options[f"pet_max_{name}_{method}"]=suv_max*scale
    return base,options


def measure_instance_v2(roi,ct,cohort,*,instances=None,ident=None,pet=None,scale=None):
    row=measure_instance(roi,ct,cohort,instances=instances,ident=ident,pet=pet,scale=scale)
    row["hu_mean_trial"]=row["hu_mean_optimized"]
    row["hu_trial_roi"]="previous"
    row["hu_trial_voxels"]=row["hu_voxels_optimized"]
    if "suv_mean_optimized" in row:
        row["suv_mean_trial"]=row["suv_mean_optimized"]
        row["suv_mean_trial_method"]="previous"
    if cohort=="nodule" and instances is not None and row["diameter_eq_mm"]<8:
        counts={}
        key="hu_connected_1.35_0.2"
        values=nodule_hu_options(roi,ct,instances,ident,settings=((1.35,.20),),counts=counts)
        if key in values:
            row.update(hu_trial_roi="connected_edge_1p35mm",hu_mean_trial=values[key],
                       hu_trial_voxels=counts[key])
    if (cohort=="tumor" and row["diameter_eq_mm"]<6 and row.get("suv_mean_original") is not None
            and row.get("suv_mean_optimized") is not None):
        baseline,adjusted=row["suv_mean_original"],row["suv_mean_optimized"]
        if baseline!=adjusted:
            row["suv_mean_trial"]=(baseline+7*adjusted)/8
            row["suv_mean_trial_method"]="native_and_extended_roi_1_to_7"
    return row


if __name__=="__main__":
    raise SystemExit(cli(lambda: main(measure_instance_v2)))


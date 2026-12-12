"""Extract PET/CT candidate features and evaluate four nested patient-fold strategies."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt, find_objects, label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import core
from train_generator import partitions

PET = ["log1p_volume_ml","bbox_fill","elongation","pet_max","pet_mean","pet_std",
       "pet_p90","pet_ring_mean","pet_local_delta","pet_local_ratio"]
CT = ["ct_mean","ct_std","ct_median","ct_p10","ct_p90","ct_soft_frac",
      "ct_dense_frac","ct_air_frac","ct_local_delta"]
VOLUME_GRID = (0,.025,.05,.075,.1,.15,.2,.3,.5,.75,1,1.5,2,3,5,10)
PROB_GRID = tuple(np.round(np.linspace(0,1,41),3).tolist())
TARGET = .95
METHODS = ("raw","volume","pet","pet_ct")


def read_images(row):
    images=[sitk.ReadImage(row[k]) for k in ("pet_path","ct_path","label_path")]
    pet,ct,ref=images
    def geometry(image):
        return image.GetSpacing(), image.GetOrigin(), image.GetDirection(), image.GetSize()
    for other in (ct,ref):
        assert all(np.allclose(a,b,atol=1e-4,rtol=1e-5) for a,b in zip(geometry(pet),geometry(other)))
    raw_pet=sitk.GetArrayFromImage(pet).astype(np.float32,copy=False)
    raw_ct=sitk.GetArrayFromImage(ct).astype(np.float32,copy=False)
    gt=sitk.GetArrayFromImage(ref)>0
    raw_pet=np.clip(np.nan_to_num(raw_pet,nan=0),0,150)
    raw_ct=np.clip(np.nan_to_num(raw_ct,nan=-1000),-1024,3071)
    return raw_pet,raw_ct,gt,geometry(pet)


def exam_features(pet,ct,components,num,spacing):
    spacing=np.asarray(spacing)
    expanded=np.ceil(10/spacing).astype(int)
    grid=np.asarray(components.shape)
    volume_scale=np.prod(spacing)/1000
    features=[]
    for i,box in enumerate(find_objects(components,max_label=num),1):
        inner=components[box]==i
        pv=pet[box][inner]
        cv=ct[box][inner]
        extent=np.array([s.stop-s.start for s in box])*spacing
        shell_box=tuple(slice(max(0,s.start-d),min(s.stop+d,n)) for s,d,n in zip(box,expanded,grid))
        local=components[shell_box]
        dist=distance_transform_edt(local!=i,sampling=spacing)
        ring=(dist>0)&(dist<=10)&(local==0)
        background_pet=float(np.mean(pet[shell_box][ring])) if ring.any() else 0.0
        background_ct=float(np.mean(ct[shell_box][ring])) if ring.any() else 0.0
        volume=float(len(pv)*volume_scale)
        features.append(dict(candidate=i,volume_ml=volume,log1p_volume_ml=float(np.log1p(volume)),
             bbox_fill=float(inner.mean()),elongation=float(extent.max()/extent.min()),
             pet_max=float(pv.max()),pet_mean=float(pv.mean()),pet_std=float(pv.std()),pet_p90=float(np.quantile(pv,.9)),
             pet_ring_mean=background_pet,pet_local_delta=float(pv.mean()-background_pet),
             pet_local_ratio=float(pv.mean()/(background_pet+.1)),
             ct_mean=float(cv.mean()),ct_std=float(cv.std()),ct_median=float(np.median(cv)),
             ct_p10=float(np.quantile(cv,.1)),ct_p90=float(np.quantile(cv,.9)),
             ct_soft_frac=float(np.mean((cv>=-100)&(cv<=200))),ct_dense_frac=float(np.mean(cv>200)),
             ct_air_frac=float(np.mean(cv<-500)),ct_local_delta=float(cv.mean()-background_ct)))
    return features


def pairs(ref,components):
    refs,n=label(ref,core.STRUCTURE)
    spans=[s[0].stop-s[0].start for s in find_objects(refs,max_label=n)]
    is_overlap=(refs>0)&(components>0)
    stride=int(components.max())+1
    enc=np.unique((refs[is_overlap].astype(np.int64)-1)*stride+components[is_overlap]-1)
    return spans,enc//stride,enc%stride


def candidates(fold,rows,work):
    validation=[r for r in rows if r["split"]=="val"]
    testing=[r for r in rows if r["split"]=="test"]
    path=work/"generator.pt"
    completion=json.loads((work/"train_complete.json").read_text())
    assert completion["checkpoint_sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
    snapshot=torch.load(path,map_location="cpu",weights_only=True)
    training=[r for r in rows if r["split"]=="train"]
    assert set(snapshot["train_patients"])=={r["patient_id"] for r in training}
    assert set(snapshot["train_exams"])=={r["exam_id"] for r in training}
    assert not set(snapshot["train_patients"])&{r["patient_id"] for r in validation+testing}
    net=core.SmallUNet().to("cuda",memory_format=torch.channels_last)
    net.load_state_dict(snapshot["state_dict"])
    net.eval()
    for i,row in enumerate(validation+testing,1):
        exam=row["exam_id"]
        split=row["split"]
        base=work/"candidates"/split
        base.mkdir(exist_ok=True,parents=True)
        cache=base/(exam+".json")
        mask_path=base/(exam+".nii.gz")
        if cache.is_file() and mask_path.is_file():
            continue
        raw_pet,raw_ct,ref,geo=read_images(row)
        pet=np.minimum(raw_pet,20)/20
        ct=(np.clip(raw_ct,-1000,1000)+1000)/2000
        mask=core.predict(net,pet,ct,geo[0][2],"B",16)
        comp,n=label(mask,core.STRUCTURE)
        features=exam_features(raw_pet,raw_ct,comp,n,geo[0][::-1])
        spans,rr,cc=pairs(ref,comp)
        matching=set(cc.tolist())
        for j,ft in enumerate(features):
            ft["label_overlap"]=int(j in matching)
        core.write_mask(mask_path,mask,geo)
        core.write_json(cache,dict(fold=fold,exam_id=exam,patient_id=row["patient_id"],split=split,
                        spacing=round(geo[0][2],2),spans=spans,ref_index=rr.tolist(),
                        candidate_index=cc.tolist(),features=features))
        print(f"Fold {fold} inference {i}/{len(validation+testing)} {split}: {n} candidates",flush=True)


def read_records(rows,work,split):
    return [json.loads((work/"candidates"/split/(r["exam_id"]+".json")).read_text())
            for r in rows if r["split"]==split]


def fit(records, names):
    labels=np.array([f["label_overlap"] for r in records for f in r["features"]])
    values=np.array([[f[n] for n in names] for r in records for f in r["features"]])
    per_patient=Counter(r["patient_id"] for r in records for _ in r["features"])
    weights=np.array([1/per_patient[r["patient_id"]] for r in records for _ in r["features"]])
    if len(np.unique(labels))!=2:
        raise ValueError("Classifier training split requires both candidate classes")
    weights*=len(weights)/weights.sum()
    scaler=StandardScaler().fit(values,sample_weight=weights)
    model=LogisticRegression(C=1,max_iter=2000).fit(scaler.transform(values),labels,sample_weight=weights)
    return scaler,model


def score(records,names,params):
    scaler,model=params
    return [model.predict_proba(scaler.transform([[f[n] for n in names] for f in r["features"]]))[:,1]
            if r["features"] else np.zeros(0) for r in records]


def evaluate(record,keep):
    ref=record["spans"]
    rr=np.asarray(record["ref_index"],dtype=int)
    cc=np.asarray(record["candidate_index"],dtype=int)
    active=keep[cc]
    retained=int(keep.sum())
    hits=np.zeros(len(ref),dtype=bool)
    if active.any():
        graph=csr_matrix((np.ones(int(active.sum()),dtype=np.uint8),(rr[active],cc[active])),
                         shape=(len(ref),len(keep)))
        hits=maximum_bipartite_matching(graph,perm_type="column")>=0
    small=np.asarray(ref,dtype=int)<=2
    tp=int(hits.sum())
    return dict(tp=tp,fn=len(ref)-tp,fp=retained-tp,retained=retained,reference=len(ref),
                ref_small=int(small.sum()),hit_small=int((small&hits).sum()))


def threshold_table(records,scores,grid):
    result=[]
    for t in grid:
        metrics=[evaluate(r,s>=t) for r,s in zip(records,scores)]
        result.append(dict(threshold=t,tp=sum(x["tp"] for x in metrics),fp=sum(x["fp"] for x in metrics)))
    return result


def choose(records,scores,grid):
    comparison=threshold_table(records,scores,grid)
    raw=sum(evaluate(r,np.ones(len(r["features"]),dtype=bool))["tp"] for r in records)
    eligible=[r for r in comparison if r["tp"]>=TARGET*raw]
    if not eligible or raw==0:
        raise ValueError("Operating point calibration has no baseline lesion hits")
    return min(eligible,key=lambda r:(r["fp"],-r["tp"],r["threshold"])),comparison,raw


def fit_fold(fold,rows,work):
    val=read_records(rows,work,"val")
    patients=np.asarray([r["patient_id"] for r in val])
    test=read_records(rows,work,"test")
    assert not set(patients)&{r["patient_id"] for r in test}
    oof={"volume":[np.array([f["volume_ml"] for f in r["features"]]) for r in val]}
    test_scores={"volume":[np.array([f["volume_ml"] for f in r["features"]]) for r in test]}
    calibration=[]
    model_specs={}
    for name,names in (("pet",PET),("pet_ct",PET+CT)):
        split_predictions=[None]*len(val)
        for inner,(train_idx,val_idx) in enumerate(GroupKFold(5).split(val,groups=patients),1):
            assert not set(patients[train_idx])&set(patients[val_idx])
            inner_model=fit([val[i] for i in train_idx],names)
            for index,pred in zip(val_idx,score([val[i] for i in val_idx],names,inner_model)):
                split_predictions[index]=pred
                if name=="pet":
                    calibration.append(dict(fold=fold,inner=inner,exam_id=val[index]["exam_id"],
                        patient_id=val[index]["patient_id"]))
        assert all(v is not None for v in split_predictions)
        oof[name]=split_predictions
        final=fit(val,names)
        test_scores[name]=score(test,names,final)
        scaler,model=final
        model_specs[name]=dict(features=names,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                               coefficients=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))
    core.write_csv(work/"inner_calibration_assignments.csv",calibration)
    core.write_json(work/"logistic_models.json",model_specs)
    selection={}
    calibration_curves=[]
    for name in ("volume","pet","pet_ct"):
        point,table,base=choose(val,oof[name],VOLUME_GRID if name=="volume" else PROB_GRID)
        selection[name]=dict(**point,baseline_tp=base,target_retention=TARGET)
        calibration_curves.extend(dict(method=name,**entry) for entry in table)
    core.write_json(work/"selected_thresholds.json",selection)
    core.write_csv(work/"calibration_curves.csv",calibration_curves)

    curves=[]
    for method,scores in test_scores.items():
        table=threshold_table(test,scores,VOLUME_GRID if method=="volume" else PROB_GRID)
        curves.extend(dict(fold=fold,method=method,**row) for row in table)
    core.write_csv(work/"test_curves_descriptive.csv",curves)

    result=[]
    candidate_results=[]
    for i,record in enumerate(test):
        exam=record["exam_id"]
        original=sitk.ReadImage(str(work/"candidates/test"/(exam+".nii.gz")))
        gt=sitk.ReadImage(next(r["label_path"] for r in rows if r["exam_id"]==exam))
        geo=(original.GetSpacing(),original.GetOrigin(),original.GetDirection(),original.GetSize())
        mask=sitk.GetArrayFromImage(original)>0
        truth=sitk.GetArrayViewFromImage(gt)>0
        comp,n=label(mask,core.STRUCTURE)
        assert n==len(record["features"])
        keeps={}
        for method in METHODS:
            threshold=selection[method]["threshold"] if method!="raw" else None
            keep=np.ones(n,dtype=bool) if method=="raw" else test_scores[method][i]>=threshold
            keeps[method]=keep
            pred=np.concatenate(([False],keep))[comp]
            scores=evaluate(record,keep)
            ind=int((truth&pred).sum())
            denominator=int(truth.sum()+pred.sum())
            target=work/"masks"/method/(exam+".nii.gz")
            target.parent.mkdir(exist_ok=True,parents=True)
            core.write_mask(target,pred,geo)
            result.append(dict(fold=fold,method=method,exam_id=exam,patient_id=record["patient_id"],
                               pet_spacing_mm=record["spacing"],threshold=threshold,
                               dice=2*ind/denominator if denominator else None, **scores))
        for j,ft in enumerate(record["features"]):
            candidate_results.append(dict(fold=fold,exam_id=exam,patient_id=record["patient_id"],
                **ft,**{f"{m}_score":float(test_scores[m][i][j]) for m in test_scores},
                **{f"{m}_keep":int(keeps[m][j]) for m in test_scores}))
    core.write_csv(work/"test_per_exam.csv",result)
    core.write_csv(work/"test_candidates.csv",candidate_results)
    core.write_json(work/"complete.json",dict(test_exams=len(test),masks=len(result),candidate_count=len(candidate_results)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",type=Path,default=Path(__file__).parent/"manifest.csv")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--fold",type=int,choices=range(1,6))
    args=ap.parse_args()
    torch.set_num_threads(2)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    for fold,rows in list(partitions(args.manifest)):
        if args.fold and args.fold!=fold:
            continue
        work=args.out/f"fold_{fold}"
        if (work/"complete.json").exists():
            print(f"Fold {fold} filtering already complete",flush=True)
            continue
        candidates(fold,rows,work)
        fit_fold(fold,rows,work)
        print(f"Fold {fold} filtering complete",flush=True)


if __name__=="__main__":
    main()


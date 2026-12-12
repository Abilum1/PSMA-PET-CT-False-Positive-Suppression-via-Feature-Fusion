"""Independently verify saved masks, summarize out-of-fold outcomes, and create result plots."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import SimpleITK as sitk

sys.path.insert(0,str(Path(__file__).resolve().parent))
import core

METHODS=("raw","volume","pet","pet_ct")
NAMES=dict(raw="Raw",volume="Volume",pet="PET + shape",pet_ct="PET + shape + CT")
TITLES=dict(raw="原始输出",volume="体积阈值",pet="PET＋形态",pet_ct="PET＋形态＋CT")


def csv_in(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def component_image(image):
    filt=sitk.ConnectedComponentImageFilter()
    filt.FullyConnectedOn()
    filt.SetNumberOfThreads(2)
    return sitk.GetArrayFromImage(filt.Execute(image)),filt.GetObjectCount()


def audit_exam(rows,label_path,run):
    folder=run/f"fold_{rows[0]['fold']}"
    exam=rows[0]["exam_id"]
    ref=sitk.ReadImage(label_path)
    truth=sitk.GetArrayFromImage(ref)>0
    ref_parts,n_ref=component_image(sitk.Cast(ref>0,sitk.sitkUInt8))
    raw=None
    for r in sorted(rows,key=lambda x:METHODS.index(x["method"])):
        method=r["method"]
        image=sitk.ReadImage(str(folder/"masks"/method/(exam+".nii.gz")))
        for key in ("GetSpacing","GetSize","GetOrigin","GetDirection"):
            assert np.allclose(getattr(image,key)(),getattr(ref,key)(),atol=1e-4,rtol=1e-5)
        prediction=sitk.GetArrayViewFromImage(image)
        assert int(prediction.max())<=1
        if method=="raw":
            raw=prediction.copy()
        else:
            assert not np.any(prediction>raw)
        pred_parts,n_pred=component_image(image)
        overlap=truth&(prediction==1)
        links=np.unique(np.stack([pred_parts[overlap],ref_parts[overlap]],axis=1),axis=0)
        graph=csr_matrix((np.ones(len(links),dtype=np.uint8),(links[:,0]-1,links[:,1]-1)),
                         shape=(n_pred,n_ref))
        tp=int(np.count_nonzero(maximum_bipartite_matching(graph,perm_type="row")>=0))
        assert (tp,n_pred-tp,n_ref-tp)==(int(r["tp"]),int(r["fp"]),int(r["fn"]))
        denom=int(truth.sum())+int(prediction.sum())
        if denom:
            assert abs(2*int(overlap.sum())/denom-float(r["dice"]))<1e-12
        else:
            assert not r["dice"]
    return dict(fold=rows[0]["fold"],exam_id=exam,masks=len(rows),geometry_and_dice="pass",tp_fp_fn="pass")


def overall(rows):
    n=len(rows)
    tp,fp,fn=(sum(int(x[k]) for x in rows) for k in ("tp","fp","fn"))
    patient_dice=defaultdict(list)
    for r in rows:
        if int(r["reference"]) and r["dice"]:
            patient_dice[r["patient_id"]].append(float(r["dice"]))
    tiny_total=sum(int(x["ref_small"]) for x in rows)
    tiny_hits=sum(int(x["hit_small"]) for x in rows)
    return dict(exams=n,patients=len({r["patient_id"] for r in rows}),tp=tp,fp=fp,fn=fn,
                recall=tp/(tp+fn) if tp+fn else None,fp_per_exam=fp/n,precision=tp/(tp+fp) if tp+fp else None,
                positive_patient_dice=float(np.mean([np.mean(v) for v in patient_dice.values()])) if patient_dice else None,
                recall_1to2_slices=tiny_hits/tiny_total if tiny_total else None,n_1to2_slices=tiny_total)


def bootstrap(rows):
    by_patient=defaultdict(lambda:defaultdict(list))
    folds={}
    for r in rows:
        by_patient[r["patient_id"]][r["method"]].append(r)
        folds[r["patient_id"]]=r["fold"]
    metrics={m:[] for m in METHODS}
    patient_groups=defaultdict(list)
    for i,(p,methods) in enumerate(by_patient.items()):
        patient_groups[folds[p]].append(i)
        for m in METHODS:
            metrics[m].append([sum(int(r[k]) for r in methods[m]) for k in ("tp","fp","reference")]+[len(methods[m])])
    rng=np.random.default_rng(20261124)
    indices=np.concatenate([rng.choice(positions,size=(10000,len(positions)),replace=True)
                            for positions in patient_groups.values()],axis=1)
    point={k:np.asarray(v).sum(axis=0) for k,v in metrics.items()}
    sampled={k:np.asarray(v)[indices].sum(axis=1) for k,v in metrics.items()}
    def columns(a):
        return a[...,0]/a[...,2],a[...,1]/a[...,3]
    deltas=[]
    for method,baseline in (("volume","raw"),("pet","raw"),("pet_ct","raw"),("pet_ct","pet")):
        for i,metric in enumerate(("recall","fp_per_exam")):
            draw=columns(sampled[method])[i]-columns(sampled[baseline])[i]
            lo,hi=np.quantile(draw,[.025,.975])
            deltas.append(dict(method=method,baseline=baseline,metric=metric,
                               delta=float(columns(point[method])[i]-columns(point[baseline])[i]),
                               lower=float(lo),upper=float(hi)))
    return deltas


def charts(run,summary,curves):
    fig,ax=plt.subplots(figsize=(6.6,4.6),layout="constrained")
    for m, marker, color in zip(METHODS,("o","s","^","D"),("#222222","#4275B0","#BB6414","#198254")):
        pts=[p for p in curves if p["method"]==m]
        if pts:
            ax.plot([p["fp_per_exam"] for p in pts],[p["recall"] for p in pts],color=color,alpha=.7,label=NAMES[m])
        s=next(s for s in summary if s["scope"]=="all" and s["method"]==m)
        ax.scatter(s["fp_per_exam"],s["recall"],marker=marker,s=65,color=color,zorder=3,label=NAMES[m]+" locked point")
    ax.set(xlabel="Unmatched detections per examination",ylabel="Lesion recall",
           title="PSMA PET/CT out-of-fold candidate filtering",ylim=(0,1))
    ax.grid(alpha=.2)
    ax.legend(fontsize=7)
    fig.savefig(run/"froc.png",dpi=220)
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",type=Path,default=Path(__file__).parent/"manifest.csv")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    run=args.out
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    manifest=csv_in(args.manifest)
    labels={r["exam_id"]:r["label_path"] for r in manifest}
    rows=[]
    curves_by=defaultdict(lambda:[0,0])
    for f in range(1,6):
        folder=run/f"fold_{f}"
        info=json.loads((folder/"complete.json").read_text())
        fold=csv_in(folder/"test_per_exam.csv")
        test_ids={r["exam_id"] for r in manifest if int(r["fold"])==f and r["split"]=="test"}
        assert len(fold)==info["masks"]==len(test_ids)*4
        assert {(r["exam_id"],r["method"]) for r in fold}=={(e,m) for e in test_ids for m in METHODS}
        assert len(list((folder/"masks").rglob("*.nii.gz")))==len(fold)
        rows.extend(fold)
        for r in csv_in(folder/"test_curves_descriptive.csv"):
            counts=curves_by[r["method"],float(r["threshold"])]
            counts[0]+=int(r["tp"])
            counts[1]+=int(r["fp"])
    by_exam=defaultdict(list)
    for r in rows:
        by_exam[r["exam_id"]].append(r)
    assert len(rows)==320 and len(by_exam)==80
    audits=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for audit in pool.map(lambda t:audit_exam(t[1],labels[t[0]],run),by_exam.items()):
            audits.append(audit)
            if len(audits)%10==0:
                print(f"Independent audit {len(audits)}/80 examinations",flush=True)
    core.write_csv(run/"independent_mask_audit.csv",audits)
    core.write_csv(run/"test_out_of_fold.csv",rows)
    scopes={"all":rows,**{f"fold_{f}":[r for r in rows if int(r["fold"])==f] for f in range(1,6)},
            **{f"spacing_{mm}":[r for r in rows if float(r["pet_spacing_mm"])==mm] for mm in (2.0,3.27,5.0)}}
    summary=[dict(scope=s,method=m,**overall([r for r in group if r["method"]==m]))
             for s,group in scopes.items() for m in METHODS]
    core.write_csv(run/"summary.csv",summary)
    core.write_csv(run/"paired_bootstrap.csv",bootstrap(rows))
    n_ref=next(s["tp"]+s["fn"] for s in summary if s["scope"]=="all")
    curves=[dict(method=m,threshold=t,recall=tp/n_ref,fp_per_exam=fp/80)
            for (m,t),(tp,fp) in sorted(curves_by.items())]
    core.write_csv(run/"froc_descriptive.csv",curves)
    charts(run,summary,curves)
    core.write_json(run/"verified.json",dict(masks=320,exams=80,patients=len({r["patient_id"] for r in rows}),
                    checkpoints=5,methods=list(METHODS),reference_lesions=n_ref,independent_audit="pass"))
    print(json.dumps(summary[:4],ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()


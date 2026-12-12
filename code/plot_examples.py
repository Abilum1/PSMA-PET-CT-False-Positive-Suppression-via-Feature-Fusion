"""Create representative false-positive reduction and true-lesion loss panels."""
import argparse
import csv
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def get(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))

def panel(row,source,run,kind):
    fold=int(row["raw"]["fold"])
    exam=row["raw"]["exam_id"]
    base=run/f"fold_{fold}"/"masks"
    gt=get(source["label_path"])>0
    raw=get(base/"raw"/(exam+".nii.gz"))>0
    fused=get(base/"pet_ct"/(exam+".nii.gz"))>0
    removed=raw&~fused
    focus=removed&~gt if kind=="fp_reduction" else removed & gt
    z=int(np.argmax(focus.sum(axis=(1,2))))
    assert focus[z].any()
    y,x=np.argwhere(focus[z]).mean(axis=0).astype(int)
    ys=slice(max(0,y-62),min(gt.shape[1],y+63))
    xs=slice(max(0,x-62),min(gt.shape[2],x+63))
    index=(z,ys,xs)
    pet=get(source["pet_path"])[index]
    ct=get(source["ct_path"])[index]
    fig,axes=plt.subplots(1,4,figsize=(11,3.5),layout="constrained")
    for ax,data,title,bounds,mask in zip(axes,(pet,ct,pet,pet),
        ("PET SUV","CT HU","Raw generator","PET + shape + CT"),
        ((0,10),(-200,400),(0,10),(0,10)),(None,None,raw,fused)):
        ax.imshow(data,cmap="gray",vmin=bounds[0],vmax=bounds[1])
        if mask is not None:
            for plane,color in ((gt[index],"cyan"),(mask[index],"magenta")):
                if plane.any() and not plane.all(): ax.contour(plane,[.5],colors=[color],linewidths=1.15)
        ax.set_title(title,fontsize=10)
        ax.axis("off")
    prior,after=row["raw"],row["pet_ct"]
    fig.suptitle(f"Fold {fold}, axial slice {z} | entire exam: FP {prior['fp']} → {after['fp']}, "
                 f"matched lesions {prior['tp']} → {after['tp']}",fontsize=11)
    fig.savefig(run/f"case_{kind}.png",dpi=175)
    plt.close(fig)
    return dict(kind=kind,fold=fold,exam=exam,axial_slice=z,raw_fp=prior["fp"],fusion_fp=after["fp"],
                raw_tp=prior["tp"],fusion_tp=after["tp"])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=Path(__file__).parent/"manifest.csv")
    a=p.parse_args()
    sources={r["exam_id"]:r for r in read_csv(a.manifest)}
    exams={}
    for r in read_csv(a.out/"test_out_of_fold.csv"):
        exams.setdefault(r["exam_id"],{})[r["method"]]=r
    def reduced(x,key):
        return int(x["raw"][key])-int(x["pet_ct"][key])
    improvements=[x for x in exams.values() if reduced(x,"tp")==0 and reduced(x,"fp")>0]
    losses=[x for x in exams.values() if reduced(x,"tp")>0]
    selected=[]
    if improvements:
        best=max(improvements,key=lambda x:reduced(x,"fp"))
        selected.append(panel(best,sources[best["raw"]["exam_id"]],a.out,"fp_reduction"))
    if losses:
        worst=max(losses,key=lambda x:reduced(x,"tp"))
        selected.append(panel(worst,sources[worst["raw"]["exam_id"]],a.out,"lesion_loss"))
    if selected:
        with (a.out/"case_selection.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(selected[0]))
            w.writeheader()
            w.writerows(selected)

if __name__=="__main__":
    main()


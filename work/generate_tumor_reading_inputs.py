"""Generate upstream heatmap, MONAI or Dataset117 inputs without reference annotations."""
import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from tumor_reading_core import (aligned, boxes, cli, completed, protect_outputs, publish_outputs,
                                staged_output, store_prediction, validate_geometry)


def crop(image, lungs):
    labels, n = ndi.label(lungs)
    sizes = np.bincount(labels.ravel(),minlength=n+1)
    biggest = [i for i in np.argsort(sizes[1:])[-2:]+1 if sizes[i]>=1000]
    if not biggest:
        return image
    lung_boxes = [b for i,b in enumerate(ndi.find_objects(labels,max_label=n),1) if i in biggest]
    padding = np.ceil(25/np.asarray(image.GetSpacing()[::-1])).astype(int)
    low = np.maximum(np.min([[a.start for a in box] for box in lung_boxes],axis=0)-padding,0)
    high = np.minimum(np.max([[a.stop for a in box] for box in lung_boxes],axis=0)+padding,lungs.shape)
    return sitk.RegionOfInterest(image,(high-low)[::-1].tolist(),low[::-1].tolist())

def infer_heatmap(args):
    import torch
    from torch import nn
    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer=nn.Sequential(nn.Conv2d(3,12,5,padding=2),nn.GroupNorm(3,12),nn.SiLU(),
                nn.Conv2d(12,16,3,padding=2,dilation=2),nn.GroupNorm(4,16),nn.SiLU(),
                nn.Conv2d(16,16,3,padding=3,dilation=3),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,1,1))
        def forward(self,x):return self.layer(x)[:,0]
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    model=Detector()
    model.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True))
    model.eval()
    ref=sitk.ReadImage(str(args.ct))
    validate_geometry(ref, str(args.ct))
    dz,dy,dx=ref.GetSpacing()[::-1]
    stride=np.maximum(1,np.rint(np.array([2.4,1.7,1.7])/np.array([dz,dy,dx]))).astype(int)
    sl=tuple(slice(None,None,int(i)) for i in stride)
    source=sitk.GetArrayViewFromImage(ref)
    if not np.isfinite(source).all():
        raise ValueError("CT contains nonfinite values")
    ct=(source[sl].astype('f').clip(-1000,250)+1000)/1250
    lung=aligned(args.lung,ref,nearest=True,role="lung")[sl]>0
    if not lung.any():
        raise ValueError("Lung mask is empty after heatmap downsampling")
    roi=ndi.distance_transform_edt(~lung,sampling=np.array([dz,dy,dx])*stride)<=10
    dz4=max(1,int(round(4/(dz*stride[0]))))
    axes=np.arange(len(ct))
    xx=np.stack([ct[np.clip(axes+k*dz4,0,len(ct)-1)] for k in (-1,0,1)],axis=1)
    probabilities=[]
    with torch.inference_mode():
        for i in range(0,len(xx),8):
            probabilities.append(model(torch.from_numpy(xx[i:i+8])).sigmoid().numpy())
    y=np.concatenate(probabilities)
    hits=np.argwhere(roi&(ndi.maximum_filter(y,size=(3,7,7))==y)&(y>.01))
    scores=y[tuple(hits.T)]
    output=[]
    for i in np.argsort(scores)[-350:][::-1]:
        point=np.array(ref.TransformIndexToPhysicalPoint(tuple(int(v) for v in (hits[i]*stride)[::-1])))
        for r in (3.,5.,7.):
            rad=np.array([r,r,max(r,ref.GetSpacing()[2]/1.7)])
            output.append(dict(low=(point-rad).tolist(),high=(point+rad).tolist(),score=float(scores[i])))
    with staged_output(args.out) as stage:
        stage.write_text(json.dumps(output,allow_nan=False),encoding='utf-8')
        publish_outputs(args.out, {args.out:stage})


def infer_monai(a):
    import torch
    from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
    from monai.apps.detection.networks.retinanet_network import RetinaNet, resnet_fpn_feature_extractor
    from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
    from monai.networks.nets.resnet import resnet50
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone=resnet50(spatial_dims=3,n_input_channels=1,conv1_t_stride=[2,2,1],conv1_t_size=[7,7,7])
    extractor=resnet_fpn_feature_extractor(backbone,3,False,[1,2],None)
    net=RetinaNet(3,1,3,extractor,[16,16,8],use_list_output=False).to(device)
    net.load_state_dict(torch.load(a.weights, map_location='cpu',weights_only=True))
    anchor=AnchorGeneratorWithAnchorShape(feature_map_scales=[1,2,4],base_anchor_shapes=[[6,8,4],[8,6,5],[10,10,6]])
    det=RetinaNetDetector(network=net,anchor_generator=anchor,spatial_dims=3,num_classes=1,size_divisible=[16,16,8])
    det.set_target_keys(box_key='box',label_key='label')
    det.set_box_selector_parameters(score_thresh=.008,topk_candidates_per_level=1000,nms_thresh=.22,detections_per_img=500)
    det.set_sliding_window_inferer(roi_size=[192,192,72],overlap=.30,sw_batch_size=1,mode='constant',sw_device=device,device='cpu')
    det.eval()
    files = sorted((a.root/'images').glob('*/ct_lung_input.nii.gz'))
    files = [f for f in files if a.case is None or f.parent.name == a.case]
    if not files or not np.isfinite(a.spacing).all() or min(a.spacing) <= 0:
        raise ValueError("MONAI needs matching CT inputs and finite, positive spacing")
    for f in files:
        case=f.parent.name
        output=a.out/f'{case}.json'
        receipt = output.with_name(output.name + ".complete.json")
        protect_outputs([output,receipt],[f,a.weights])
        def signature():
            evidence = [(str(path.resolve()),path.stat().st_size,path.stat().st_mtime_ns)
                        for path in (f,a.weights)]
            return hashlib.sha256(repr(("monai-lps-v2",evidence,tuple(a.spacing),a.flip_lr,device.type)).encode()).hexdigest()
        key = signature()
        if completed(output,receipt,key):
            try:
                boxes(output)
            except (OSError, ValueError):
                print(f"{case}: invalid cached candidates, recomputing", flush=True)
            else:
                continue
        print(case,'started',flush=True)
        src=sitk.DICOMOrient(sitk.ReadImage(str(f)),'RAS')
        validate_geometry(src, str(f))
        if not np.isfinite(sitk.GetArrayViewFromImage(src)).all():
            raise ValueError(f"{f}: CT contains nonfinite values")
        if a.flip_lr:
            src=sitk.Flip(src,[True,False,False],False)
        spacing=list(a.spacing)
        size=[int(round((n-1)*h/k))+1 for n,h,k in zip(src.GetSize(),src.GetSpacing(),spacing)]
        image=sitk.Resample(src,size,sitk.Transform(),sitk.sitkLinear,src.GetOrigin(),spacing,src.GetDirection(),-1024,sitk.sitkFloat32)
        input=torch.from_numpy((np.clip(sitk.GetArrayFromImage(image).transpose(2,1,0),-1024,300)+1024)/1324).unsqueeze(0).contiguous()
        with torch.inference_mode(),torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            pred=det([input],use_inferer=True)[0]
        rows=[]
        for box,score in zip(pred['box'].cpu().numpy(),pred['label_scores'].cpu().numpy()):
            if not np.isfinite(box).all() or np.any(box[3:] <= box[:3]) or not 0 <= score <= 1:
                raise ValueError(f"{case}: invalid MONAI box or score")
            corners = product(*(map(float, pair) for pair in zip(box[:3], box[3:])))
            points = np.asarray([image.TransformContinuousIndexToPhysicalPoint(point) for point in corners])
            rows.append(dict(low=points.min(axis=0).tolist(),high=points.max(axis=0).tolist(),score=float(score)))
        with staged_output(output) as stage:
            stage.write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")
            if signature() != key:
                raise RuntimeError(f"{case}: CT or model weights changed during MONAI inference")
            store_prediction(output,stage,receipt,{"input_signature":key})
        print(case,len(rows),flush=True)


def infer_anatomy(args):
    import torch
    import totalsegmentator.nnunet  # Registers the checkpoint trainer.
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    args.out.parent.mkdir(exist_ok=True, parents=True)
    os.environ.setdefault("nnUNet_results", str(args.out.parent.resolve()))
    torch.set_num_threads(5)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    predictor = nnUNetPredictor(tile_step_size=.75, use_mirroring=False,
                                perform_everything_on_device=False,
                                device=torch.device("cuda"), allow_tqdm=False, verbose=False)
    folders = sorted(f for f in args.model.glob("fold_*") if (f/"checkpoint_final.pth").is_file())
    if len(folders) != 1:
        raise ValueError(f"Expected one inference fold in {args.model}, got {folders}")
    fold = folders[0].name.split("_", 1)[1]
    predictor.initialize_from_trained_model_folder(
        str(args.model), use_folds=(fold if fold == "all" else int(fold),))
    if set(predictor.dataset_json["labels"].values()) != {0, 1, 2, 3, 4}:
        raise ValueError("Expected the five Dataset117 labels")
    ct = sitk.ReadImage(str(args.ct))
    validate_geometry(ct, str(args.ct))
    if not np.isfinite(sitk.GetArrayViewFromImage(ct)).all():
        raise ValueError("CT contains nonfinite values")
    roi = crop(ct, aligned(args.lung, ct, nearest=True, role="lung") > 0)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp)/"ct.nii.gz"
        sitk.WriteImage(roi, str(local), True)
        data, properties = predictor.plans_manager.image_reader_writer_class().read_images([str(local)])
        prediction = Path(tmp)/"prediction"
        predictor.predict_single_npy_array(data, properties, None, str(prediction), False)
        mask = sitk.ReadImage(str(prediction.with_suffix(".nii.gz")))
    if not roi.IsSameImageGeometryAs(mask, 1e-4, 1e-5):
        raise ValueError("Dataset117 output geometry differs from the input crop")
    observed = set(np.unique(sitk.GetArrayViewFromImage(mask)).tolist())
    if 0 not in observed or len(observed) < 3 or not observed.issubset({0, 1, 2, 3, 4}):
        raise RuntimeError(f"Unexpected anatomy labels: {observed}")
    with staged_output(args.out) as stage:
        sitk.WriteImage(mask, str(stage), True)
        publish_outputs(args.out, {args.out:stage})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    for name, entry, paths in (
        ("heatmap", infer_heatmap, ("ct", "lung", "weights", "out")),
        ("monai", infer_monai, ("root", "weights", "out")),
        ("anatomy", infer_anatomy, ("ct", "lung", "model", "out")),
    ):
        sub = command.add_parser(name)
        for path in paths:
            sub.add_argument("--"+path, type=Path, required=True)
        if name == "monai":
            sub.add_argument("--case")
            sub.add_argument("--spacing", nargs=3, type=float, default=(.703125, .703125, 1.25))
            sub.add_argument("--flip-lr", action="store_true")
        sub.set_defaults(entry=entry)
    args = parser.parse_args(argv)
    if args.command != "monai":
        protect_outputs([args.out], [args.ct, args.lung, getattr(args, "weights", None)])
    if args.command == "anatomy" and not args.out.name.endswith((".nii", ".nii.gz")):
        parser.error("anatomy --out must end in .nii or .nii.gz")
    args.entry(args)


if __name__ == "__main__":
    raise SystemExit(cli(main))

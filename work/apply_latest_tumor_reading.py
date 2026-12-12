"""Apply the frozen latest postprocessing to an upstream instance mask without labels."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from tumor_reading_core import (aligned, apply_nodule, apply_tumor, cli, file_sha256, protect_outputs,
                                publish_outputs, staged_output, validate_geometry)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort',choices=('nodule','tumor'),required=True)
    for x in ('ct','instances','anatomy','out'):
        p.add_argument('--'+x,type=Path,required=True)
    for x in ('lung','standard','alternate','heatmap'):
        p.add_argument('--'+x,type=Path)
    p.add_argument('--geometry-report',type=Path)
    args=p.parse_args()
    if args.cohort=='nodule' and not all((args.lung,args.standard,args.alternate,args.heatmap)):
        p.error('nodule requires --lung, --standard, --alternate and --heatmap')
    if not args.out.name.endswith(('.nii', '.nii.gz')):
        p.error('--out must end in .nii or .nii.gz')
    audit_path = args.out.with_name(args.out.name + '.audit.json')
    receipt = args.out.with_name(args.out.name + '.complete.json')
    protect_outputs([p for p in (args.out, audit_path, args.geometry_report, receipt) if p is not None],
                    [args.ct, args.instances, args.anatomy, args.lung, args.standard, args.alternate, args.heatmap])
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    ref=sitk.ReadImage(str(args.instances))
    validate_geometry(ref, str(args.instances))
    grid=sitk.GetArrayViewFromImage(ref)
    if grid.ndim!=3 or not np.issubdtype(grid.dtype,np.integer) or grid.min()<0 or grid.max()>65535:
        p.error('nonnegative three-dimensional uint16-compatible instance mask required')
    grid=grid.astype(np.uint16,copy=False)
    geometry = {}
    ct=aligned(args.ct,ref,role="ct",active=grid,audit=geometry)
    anatomy=aligned(args.anatomy,ref,nearest=True,role="anatomy",active=grid,audit=geometry)
    if args.cohort=='nodule':
        output,audit=apply_nodule(ref,grid,ct,anatomy,aligned(args.lung,ref,nearest=True,role="lung",audit=geometry)>0,
                                args.standard,args.alternate,args.heatmap)
    else:
        output,audit=apply_tumor(ref,grid,ct,anatomy)
    image=sitk.GetImageFromArray(output)
    image.CopyInformation(ref)
    with ExitStack() as stack:
        staged = {p: stack.enter_context(staged_output(p)) for p in (args.out, audit_path)}
        sitk.WriteImage(image,str(staged[args.out]),True)
        staged[audit_path].write_text(json.dumps(audit,indent=2,allow_nan=False),encoding='utf-8')
        if args.geometry_report:
            report_stage = stack.enter_context(staged_output(args.geometry_report))
            report_stage.write_text(json.dumps(geometry,indent=2),encoding='utf-8')
            staged[args.geometry_report] = report_stage
        receipt_stage = stack.enter_context(staged_output(receipt))
        files = [{"path":str(p.resolve()),"sha256":file_sha256(stage)} for p,stage in staged.items()]
        receipt_stage.write_text(json.dumps({"files":files},indent=2),encoding='utf-8')
        staged[receipt] = receipt_stage
        publish_outputs(args.out, staged)


if __name__=='__main__':
    raise SystemExit(cli(main))

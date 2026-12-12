"""Frozen candidate geometry and anatomy rules. This module never loads reference annotations."""


import hashlib
import json
from contextlib import contextmanager, ExitStack
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


CONNECT = np.ones((3, 3, 3), dtype=bool)
STRUCTURES = {1: "airway_lumen", 2: "airway_wall", 3: "artery", 4: "vein"}


def pixels(ref,grid,low,high,scale,shape):
    center = np.asarray(ref.TransformPhysicalPointToContinuousIndex(tuple((low+high)/2)))[::-1]
    spacing = np.asarray(ref.GetSpacing()[::-1])
    direction = np.asarray(ref.GetDirection()).reshape(3, 3)[:, ::-1]
    radii_lps = np.maximum(.5 * scale * (high-low), .55 * (np.abs(direction) @ spacing))
    radius_index = np.abs(direction).T @ radii_lps / spacing
    a = np.clip(np.floor(center-radius_index), 0, grid.shape).astype(int)
    b = np.clip(np.ceil(center+radius_index)+1, 0, grid.shape).astype(int)
    if np.any(a>=b):
        return np.array([],dtype=int)
    box=tuple(slice(l,h) for l,h in zip(a,b))
    coords=np.ogrid[tuple(slice(l,h) for l,h in zip(a,b))]
    mm = [(q-p)*s for q,p,s in zip(coords,center,spacing)]
    dist = [(sum(c*q for c,q in zip(row,mm) if abs(c)>1e-12)/r)**2
            for row,r in zip(direction,radii_lps)]
    mask=sum(dist)<=1 if shape=='ellipsoid' else np.maximum(np.maximum(*dist[:2]),dist[2])<=1
    p=np.argwhere(mask&(grid[box]==0))+a
    return np.ravel_multi_index(p.T,grid.shape)


def local_bounds(points,spacing,shape,radius):
    margin=np.ceil(radius/spacing).astype(int)
    low=np.maximum(points.min(0)-margin,0)
    high=np.minimum(points.max(0)+margin+1,shape)
    return low,tuple(slice(a,b) for a,b in zip(low,high))


def axis_stats(path,seed):
    if len(path)<8 or len(seed)<1:
        return 0.,0.
    eigen,vectors=np.linalg.eigh(np.cov(path,rowvar=False))
    elongation=float(np.sqrt(eigen[-1]/max(eigen[-2],.05)))
    main=vectors[:,-1]
    full=path@main; core=seed@main
    bilateral=float(min(core.min()-full.min(),full.max()-core.max()))
    return elongation,max(bilateral,0.)


def plane_evidence(component,core,hu,spacing,anatomy_id):
    anchor=np.argwhere(component&core)
    if not len(anchor):return [0.,0.,0.]
    center=anchor[np.argmin(np.linalg.norm((anchor-anchor.mean(0))*spacing,axis=1))]
    eligible=hu < -500 if anatomy_id==1 else hu > -400
    evidence=[]
    for axis in range(3):
        remain=[d for d in range(3) if d!=axis]
        cut=[slice(None)]*3;cut[axis]=int(center[axis]);cut=tuple(cut)
        on_plane=component[cut]; core_plane=core[cut]; seed=on_plane&core_plane
        if not seed.any():
            evidence.append(0.);continue
        binary=eligible[cut]
        regions,_=ndi.label(binary,np.ones((3,3),bool))
        codes,counts=np.unique(regions[seed & binary],return_counts=True)
        if not len(codes):
            evidence.append(0.);continue
        support=on_plane & (regions==codes[counts.argmax()]); pix=np.asarray(spacing)[remain]
        elongation,extension=axis_stats(np.argwhere(support)*pix,np.argwhere(core_plane)*pix)
        evidence.append(extension if elongation>=1.4 else 0.)
    return evidence


def anatomical_evidence(hu,seg,core,spacing):
    structure=[]
    for code,name in STRUCTURES.items():
        foreground=(seg==code) if code not in (1,2) else np.isin(seg,[1,2])
        direct=float(np.mean(seg[core]==code))
        cc,n=ndi.label(foreground,CONNECT)
        hist=np.bincount(cc[core],minlength=n+1);hist[0]=0
        if not hist.any():
            structure.append(dict(name=name,overlap=direct,touch=0.,extension=0.,elongation=0.,views=[0.,0.,0.]));continue
        connected=cc==hist.argmax()
        anchor=connected&core
        axis=axis_stats(np.argwhere(connected)*spacing,np.argwhere(core)*spacing)
        views=plane_evidence(connected,core,hu,spacing,code)
        structure.append(dict(name=name,overlap=direct,touch=float(anchor.sum()/core.sum()),
                              extension=axis[1],elongation=axis[0],views=views))
    return structure


def neighbors(grid, hu, core, points, spacing, sizes, ident):
    all_ids = np.unique(grid)
    observations = []
    md = float(np.median(hu[core]))
    for other in all_ids:
        if not other or other == ident:
            continue
        target = grid == other
        distance = ndi.distance_transform_edt(~target,sampling=spacing)
        dist = distance[tuple(points.T)]
        if dist.min() > 6:
            continue
        measurements = dict(id=int(other),distance=float(dist.min()),near2=float((dist<=2).mean()),
                            near3=float((dist<=3).mean()),ratio=float(core.sum()/sizes[other]),
                            hu_delta=abs(md-float(np.median(hu[target]))))
        observations.append(measurements)
    return sorted(observations,key=lambda x:(x['distance'],-x['near2'],x['id']))


def extract(ref,grid,hu,anatomy):
    spacing = np.asarray(ref.GetSpacing()[::-1])
    sizes = np.bincount(grid.ravel())
    output = {}
    for ident,box in enumerate(ndi.find_objects(grid),1):
        if box is None:
            continue
        pts = np.argwhere(grid[box]==ident)+np.array([s.start for s in box])
        low,sl = local_bounds(pts,spacing,grid.shape,12)
        core = grid[sl]==ident
        related = neighbors(grid[sl],hu[sl],core,pts-low,spacing,sizes,ident)
        evidence = anatomical_evidence(hu[sl],anatomy[sl],core,spacing)
        main = max(evidence,key=lambda a:(a['touch'],a['extension']))
        center = pts[np.argmin(np.linalg.norm((pts-np.median(pts,axis=0))*spacing,axis=1))]
        output[ident] = dict(core_voxels=len(pts),volume_mm3=float(len(pts)*spacing.prod()),
            components=ndi.label(grid[box]==ident,np.ones((3,3,3),bool))[1],
            center=center.tolist(),hu=[float(x) for x in np.quantile(hu[sl][core],[.1,.5,.9])],
            structure=main,anatomy=evidence,neighbors=related)
    return output


def anatomical_gate(r,config):
    touch,extension,multiplane = config
    return any(a['touch']>=touch and a['extension']>=extension and a['elongation']>=1.6
               and sum(x>=2.0 for x in a['views'])>=multiplane for a in r['anatomy'])


def strong_vessel_gate(r):
    return any(a['name'] in ('artery','vein') and a['touch']>=.70 and a['extension']>=12
               and max(a['views'])>=3 and a['elongation']>=1.25 for a in r['anatomy'])


def anatomy_exclusions(rows, rule, include_strong_vessels):
    return {
        ident: 0 for ident, record in rows.items()
        if anatomical_gate(record, rule)
        or (include_strong_vessels and strong_vessel_gate(record))
    }


def fragment_assignments(rows, excluded, rule):
    gap, contact, ratio, hu = rule
    proposed = {}
    for ident, record in rows.items():
        if ident in excluded:
            continue
        owners = [
            other for other in record['neighbors']
            if other['id'] not in excluded and other['distance'] <= gap
            and other['near3'] >= contact and other['ratio'] <= ratio and other['hu_delta'] <= hu
        ]
        if len(owners) == 1:
            proposed[ident] = owners[0]['id']
    return {child: owner for child, owner in proposed.items() if owner not in proposed}


def enclosure_fraction(grid,child,owner):
    points = np.argwhere(grid==child)
    box = tuple(slice(max(0,int(lo)-18),min(n,int(hi)+19))
                for lo,hi,n in zip(points.min(0),points.max(0),grid.shape))
    local = grid[box]
    parent = local==owner
    seed = local==child
    sides = np.zeros(len(points),dtype=np.uint8)
    for axis in range(3):
        left = np.maximum.accumulate(parent,axis=axis)
        right = np.flip(np.maximum.accumulate(np.flip(parent,axis=axis),axis=axis),axis=axis)
        sides += (left & right)[seed]
    return float(np.mean(sides>=2))


def protected_actions(grid,features):
    proposals = anatomy_exclusions(features, (.55, 4., 2), include_strong_vessels=True)
    proposals.update(fragment_assignments(features, proposals, (2., .40, .30, 180.)))
    allowed, audit = {}, []
    for child, owner in proposals.items():
        components = features[child]['components']
        enclosure = enclosure_fraction(grid,child,owner) if owner else None
        keep = components==1 and (not owner or enclosure>=.60)
        if keep:
            allowed[child] = owner
        audit.append(dict(instance=child,owner=owner,components=components,enclosure_fraction=enclosure,
                          approved=keep))
    return allowed,audit


def eligible(r,min_score,min_partner,min_lung,anatomy,short_rank,allow_heat,gate):
    if r['family']!='alternate' or r['contour']!='box' or r['rank']>short_rank:
        return False
    x=r['x']
    evidence=r['support'][0]
    if allow_heat and r['support'][2]>=.40:
        evidence=max(evidence,r['support'][2]/18)
    if gate=='weak_stable' or gate.startswith('reopen_'):
        if r['raw']<2.5*r['support'][0] or r['support'][0]>.15 or x[7]>-.50:
            return False
    if gate.startswith('reopen_') and r['raw']>float(gate.split('_')[1]):
        return False
    if gate=='tiny_heatmap':
        if not (max(np.expm1(x[2:5]))<=5.5 and r['support'][2]>=.45 and x[7]<=-.50):
            return False
    return (r['raw']>=min_score and evidence>=min_partner and x[9]>=min_lung
            and x[10]>=.8 and max(x[11],x[12])<anatomy and x[8]<.58)


NODULE_RULE = (.02, .025, .75, .35, 20, True, 'reopen_0.18')


def validate_geometry(image, name):
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"{name}: expected a scalar 3D image")
    spacing = np.asarray(image.GetSpacing())
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    if (min(image.GetSize()) < 1 or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or not np.isfinite(image.GetOrigin()).all()
            or not np.allclose(direction.T @ direction, np.eye(3), atol=1e-4)):
        raise ValueError(f"{name}: invalid physical image geometry")


def physical_coverage(source, reference, transform=None, indices=None):
    """Fraction of sampled reference voxel centers inside the oriented source grid."""
    if indices is None:
        axes = [np.linspace(0, n - 1, min(n, 21)) for n in reference.GetSize()]
        indices = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    points = (indices * reference.GetSpacing()) @ np.asarray(reference.GetDirection()).reshape(3, 3).T
    points += reference.GetOrigin()
    if transform is not None:
        points = np.asarray([transform.TransformPoint(p.tolist()) for p in points])
    coordinates = ((points - source.GetOrigin()) @ np.asarray(source.GetDirection()).reshape(3, 3))
    coordinates /= source.GetSpacing()
    return float(np.mean(np.all((coordinates >= -.5) & (coordinates < np.asarray(source.GetSize()) - .5), axis=1)))


def aligned(path, reference, nearest=False, *, role=None, active=None, audit=None):
    image = sitk.ReadImage(str(path))
    validate_geometry(image, str(path))
    validate_geometry(reference, "reference")
    source = sitk.GetArrayViewFromImage(image)
    if nearest and (not np.issubdtype(source.dtype, np.integer) or source.min() < 0):
        raise ValueError(f"{path}: expected nonnegative integer mask values")
    if role == "anatomy" and source.max() > 4:
        raise ValueError(f"{path}: anatomy labels must be in 0..4")
    if not nearest and (not np.issubdtype(source.dtype, np.number)
                        or np.iscomplexobj(source) or not np.isfinite(source).all()):
        raise ValueError(f"{path}: expected finite real-valued intensities")
    same = image.IsSameImageGeometryAs(reference)
    coverage = 1.0 if same else physical_coverage(image, reference)
    if coverage <= 0:
        raise ValueError(f"{path}: no sampled physical overlap with the reference")
    foreground_coverage = None
    if role in ("ct", "anatomy") and not same and active is not None:
        locations = np.flatnonzero(active)
        if locations.size:
            sampled = locations[::max(1, (locations.size + 19999) // 20000)]
            xyz = np.column_stack(np.unravel_index(sampled, active.shape))[:, ::-1]
            foreground_coverage = physical_coverage(image, reference, indices=xyz)
            if role == "ct" and foreground_coverage < .98:
                raise ValueError(f"{path}: CT covers only {foreground_coverage:.1%} of sampled instance voxels")
    if not same:
        image = sitk.Resample(image, reference, sitk.Transform(3, sitk.sitkIdentity),
                              sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear,
                              -1024 if role == "ct" else 0,
                              image.GetPixelID() if nearest else sitk.sitkFloat32)
    output = sitk.GetArrayFromImage(image)
    if role == "lung" and not output.any():
        raise ValueError(f"{path}: lung mask is empty on the reference grid")
    if audit is not None:
        audit[role or str(path)] = dict(same_grid=same, sampled_reference_coverage=coverage,
                                       sampled_instance_coverage=foreground_coverage,
                                       interpolation="nearest" if nearest else "linear")
    return output


def protect_outputs(outputs, inputs):
    resolved = [path.resolve() for path in outputs]
    if len(set(resolved)) != len(resolved) or set(resolved) & {p.resolve() for p in inputs if p is not None}:
        raise ValueError("Output paths must be distinct from each other and from input files")
    if any(a != b and a in b.parents for a in resolved for b in resolved):
        raise ValueError("An output file path cannot be the parent of another output")
    for path in outputs:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Output path is not a regular file: {path}")


@contextmanager
def staged_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".tumor-reading-", suffix="".join(path.suffixes), dir=path.parent)
    os.close(fd)
    stage = Path(temporary)
    try:
        yield stage
    finally:
        stage.unlink(missing_ok=True)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def completed(output, receipt, signature):
    if not output.is_file() or not receipt.is_file():
        return False
    try:
        record = json.loads(receipt.read_text(encoding="utf-8"))
        return (record["input_signature"] == signature
                and record["mask_sha256"] == file_sha256(output))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def store_prediction(output, candidate, receipt, record):
    with staged_output(receipt) as receipt_stage:
        receipt_stage.write_text(json.dumps(dict(record,mask_sha256=file_sha256(candidate)),
                                           indent=2,allow_nan=False),encoding="utf-8")
        publish_outputs(output,{output:candidate,receipt:receipt_stage})


@contextmanager
def output_lock(path):
    """Use the OS lock so termination releases it even if the lock file remains."""
    path.parent.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(os.path.normcase(path.name).encode()).hexdigest()[:20]
    lock = path.parent / f".tumor-reading-{key}.lock"
    with lock.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Output is being written by another process: {path}") from error
        yield


def publish_outputs(primary, staged):
    """Publish staged files in order, restoring previous files on a handled failure."""
    targets = list(staged)
    if primary not in staged:
        raise ValueError("Primary output is missing from the commit")
    protect_outputs(targets, list(staged.values()))
    with ExitStack() as stack:
        for target in sorted(targets, key=lambda p: os.path.normcase(str(p.resolve()))):
            stack.enter_context(output_lock(target.resolve()))
        protect_outputs(targets, list(staged.values()))
        saved, replaced = {}, []
        for target in targets:
            if target.exists():
                backup = stack.enter_context(staged_output(target))
                shutil.copy2(target, backup)
                saved[target] = backup
        try:
            for target, source in staged.items():
                source.replace(target)
                replaced.append(target)
        except BaseException as error:
            rollback_errors = []
            for target in reversed(replaced):
                try:
                    if target in saved:
                        saved[target].replace(target)
                    else:
                        target.unlink(missing_ok=True)
                except OSError as rollback_error:
                    rollback_errors.append(str(rollback_error))
            if rollback_errors:
                raise RuntimeError(f"Output commit and rollback failed: {rollback_errors}") from error
            raise


def cli(main):
    try:
        return main()
    except KeyboardInterrupt:
        print("ERROR: interrupted", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
        if os.environ.get("TUMOR_READING_DEBUG") == "1":
            raise
        print(f"ERROR [{type(error).__name__}]: {error}", file=sys.stderr)
        return 1


def boxes(path,radius5=False):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a list of LPS candidate boxes")
    valid = []
    for index, row in enumerate(rows, 1):
        try:
            low, high = (np.asarray(row[key], dtype=float) for key in ("low", "high"))
            score = float(row["score"])
            if (low.shape != (3,) or high.shape != (3,) or not np.isfinite([low, high]).all()
                    or np.any(high <= low) or not 0 <= score <= 1):
                raise ValueError
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            raise ValueError(f"{path}: invalid LPS bounds or score in candidate {index}") from error
        valid.append((low, high, score))
    if radius5:
        valid = [(low, high, score) for low, high, score in valid if abs((high[0]-low[0])/2-5)<.01][:230]
    return valid


def support_at(center,size,data,tree):
    if tree is None:
        return 0.
    ids=tree.query_ball_point(center,max(4.,min(12.,size*.35)))
    return max((data[i][2] for i in ids),default=0.)


def apply_nodule(ref,grid,hu,anatomy,lung,standard,alternate,heatmap):
    regular=boxes(standard)
    thermal=boxes(heatmap,radius5=True)
    branch_trees=[cKDTree([(a+b)/2 for a,b,_ in src]) if src else None for src in (regular,thermal)]
    wider=ndi.binary_dilation(lung,iterations=6).ravel()
    candidates=[]
    for rank,(lo,hi,raw) in enumerate(boxes(alternate)[:20],1):
        center=(lo+hi)/2
        size=float(max(hi-lo))
        old,heat=[support_at(center,size,src,tree) for src,tree in zip((regular,thermal),branch_trees)]
        ids=pixels(ref,grid,lo,hi,1.2,'ellipsoid')
        if len(ids)<4 or wider[ids].mean()<.45:
            continue
        q=np.quantile(hu.ravel()[ids].clip(-1000,450),(.1,.5,.9))/500
        x=[0]*13
        x[6:9]=q
        x[9:13]=[lung.ravel()[ids].mean(),wider[ids].mean(),
                  np.isin(anatomy.ravel()[ids],(1,2)).mean(),np.isin(anatomy.ravel()[ids],(3,4)).mean()]
        record=dict(family='alternate',contour='box',rank=rank,raw=raw,support=(old,0.,heat,0.),x=x)
        if eligible(record,*NODULE_RULE):
            candidates.append((raw*.7+old*.3,rank,center,ids))
    result=grid.copy()
    taken=[]
    log=[]
    label=max(17000,int(grid.max())+1)
    for _,rank,center,ids in sorted(candidates,key=lambda c:-c[0]):
        if len(taken)==2:
            break
        if result.ravel()[ids].any() or any(np.linalg.norm(center-c)<5 for c in taken):
            continue
        if label>np.iinfo(grid.dtype).max:
            raise ValueError('Instance label type has insufficient capacity')
        result.ravel()[ids]=label
        log.append(dict(instance=label,alternate_rank=rank,voxels=len(ids),center_lps=center.tolist()))
        label+=1
        taken.append(center)
    return result,log


def apply_tumor(ref,grid,hu,anatomy):
    features=extract(ref,grid,hu,anatomy)
    changes,audit=protected_actions(grid,features)
    lookup=np.arange(int(grid.max())+1,dtype=grid.dtype)
    for child,owner in changes.items():
        lookup[child]=owner
    return lookup[grid],audit

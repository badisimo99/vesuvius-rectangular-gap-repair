"""Matched headless official flatboi 50-iteration inpainting and flattening replay."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

B = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(B/'vesuvius_ct_section_20261130'))
from repair_tifxyz import load, repair, write

SOURCE = B/'vesuvius_paris4_stripe_replay'
SPLIT = json.loads((SOURCE/'refine_result.json').read_text())
BASE = json.loads((SOURCE/'sheet_result.json').read_text())['source']
FLAGS = {'OMP_NUM_THREADS':'1','PASTIX_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','MKL_NUM_THREADS':'1','WANDB_MODE':'disabled'}
MODES = ['native_inpaint','coons','intact_control']


def distances(grid, queries):
    """Point-to-triangle (all faces); faces use VC3D's c10-c01 diagonal."""
    a,b,c,d = grid[:-1,:-1],grid[:-1,1:],grid[1:,:-1],grid[1:,1:]
    valid = np.array([np.isfinite(v).all(-1)&(v[...,0]!=-1) for v in (a,b,c,d)]).all(0)
    tri = np.concatenate([np.stack([c[valid],a[valid],b[valid]],1),
                          np.stack([c[valid],b[valid],d[valid]],1)]).astype(float)
    if not len(tri):raise ValueError('No valid mesh triangles')
    a,b,c = tri[:,0],tri[:,1],tri[:,2]
    ab,ac = b-a,c-a
    normals = np.cross(ab,ac)
    sq = np.einsum('ij,ij->i',normals,normals)
    out=[]
    for q in np.asarray(queries,dtype=float).reshape(-1,3):
        aq = q-a
        s = np.einsum('ij,ij->i',np.cross(aq,ac),normals)
        t = np.einsum('ij,ij->i',np.cross(ab,aq),normals)
        ins=(s>=0)&(t>=0)&(s+t<=sq)&(sq>1e-18)
        ds=np.divide(np.einsum('ij,ij->i',aq,normals)**2,sq,
                     out=np.full(len(sq),np.inf),where=ins)
        for v,w in [(a,b),(a,c),(b,c)]:
            edge=w-v
            l2=np.einsum('ij,ij->i',edge,edge)
            alpha=np.divide(np.einsum('ij,ij->i',q-v,edge),l2,out=np.zeros_like(l2),where=l2>0)
            residual=q-v-alpha.clip(0,1)[:,None]*edge
            ds=np.minimum(ds,np.einsum('ij,ij->i',residual,residual))
        out.append(float(np.sqrt(ds.min())))
    return len(tri),out


def summary(error):
    e=np.array(error)
    return dict(points=len(e),rmse=float(np.mean(e**2)**.5),p95=float(np.quantile(e,.95)),
                maximum=float(e.max()),within3=float(np.mean(e<=3)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary',type=Path)
    parser.add_argument('result',type=Path)
    parser.add_argument('--limit-per-size',type=int,default=8)
    args=parser.parse_args()
    binary=args.binary.resolve()
    test_grid=np.array([[[0,0,0],[1,0,0]],[[0,1,0],[1,1,0]]],dtype=float)
    assert np.allclose(distances(test_grid,[[.3,.2,2],[2,2,1]])[1],[2,np.sqrt(3)])
    with TemporaryDirectory(prefix='vc-native-ab-') as t:
        scratch=Path(t)
        input_dir=scratch/'source'
        input_dir.mkdir()
        for name in ['x.tif','y.tif','z.tif','meta.json']:
            with urlopen(BASE+name,timeout=10) as response: raw=response.read(500001)
            if len(raw)>500000:raise ValueError('fixture cap')
            if name!='meta.json':
                assert hashlib.sha256(raw).hexdigest()==SPLIT['mesh_sha256_xyz']['xyz'.index(name[0])]
            (input_dir/name).write_bytes(raw)
        meta,mesh=load(input_dir)
        rows=[]
        for i in range(min(8,args.limit_per_size)):
            for n in (3,7):
                r,c=SPLIT[str(n)]['rows'][i]['rc']
                crop=mesh[r-2:r+n+2,c-2:c+n+2].copy()
                assert (crop>=0).all() and np.isfinite(crop).all()
                truth=crop[2:-2,2:-2].copy()
                masked=crop.copy()
                masked[2:-2,2:-2]=-1
                candidate,changes=repair(masked)
                assert changes==[dict(row=2,column=2,height=n,width=n)]
                row={'size':n,'row':r,'col':c}
                for mode,points in zip(MODES,[masked,candidate,crop]):
                    job=scratch/f'{n}-{r}-{c}-{mode}'
                    job.mkdir()
                    inp,out=job/'input',job/'output'
                    write(inp,meta,points)
                    flags=['--inpaint'] if mode=='native_inpaint' else []
                    cmd=[str(binary),str(inp),'--output='+str(out),'--keep=100',*flags,'50','symmetric_dirichlet','--tol=0']
                    proc=subprocess.run(cmd,cwd=job,env={**os.environ,**FLAGS},stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
                    if proc.returncode:raise RuntimeError(proc.stdout[-1800:])
                    match=re.findall(r'inpainted (\d+) invalid surface cell',proc.stdout)
                    assert match==([str(n*n)] if mode=='native_inpaint' else []),proc.stdout[-400:]
                    _,g=load(out)
                    faces,err=distances(g,truth)
                    row[mode]={'triangles':faces,'output_shape':list(g.shape[:2]),'native_fill_log':match,'distance_voxels':err}
                rows.append(row)
                info={'native_release':'https://github.com/ScrollPrize/villa/releases/download/latest/VC3D-8e24544-2026-11-30-macos-arm64.zip','native_binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'input_source':BASE,
                      'source_hashes':SPLIT['mesh_sha256_xyz'],'repair_source_sha256':hashlib.sha256((B/'vesuvius_ct_section_20261130'/'repair_tifxyz.py').read_bytes()).hexdigest(),
                      'frozen_split_sha256':hashlib.sha256((SOURCE/'refine_result.json').read_bytes()).hexdigest(),'thread_env':FLAGS,
                      'common_flags':['--keep=100','50','symmetric_dirichlet','--tol=0'],'scope':'Intact known 2-voxel halos. Arbitrary grid UV reparameterization after SLIM. Distances are exact Euclidean distance in CT voxel coordinates to the union of all valid output triangles. Intact control measures rerasterization error. Crops from one project mesh; landmark proximity cannot prove same sheet.','rows':rows,'aggregate':{}}
                for size in (3,7):
                    group=[v for v in rows if v['size']==size]
                    if group:info['aggregate'][str(size)]={k:summary([e for v in group for e in v[k]['distance_voxels']]) for k in MODES}
                args.result.write_text(json.dumps(info,indent=2)+'\n')
                print(n,r,c,{k:round(summary(row[k]['distance_voxels'])['rmse'],5) for k in MODES},flush=True)


if __name__=='__main__':main()

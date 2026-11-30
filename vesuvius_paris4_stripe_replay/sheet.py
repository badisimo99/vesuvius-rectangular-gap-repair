"""Boundary-only reconstruction of a rectangular hole on a published 2D sheet."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from urllib.request import urlopen

import numpy as np
from PIL import Image
from functools import lru_cache

BASE = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
        "PHerc0139/segments/20260317000000-w035_2026031718/mesh/"
        "20260317000000-on-20250728140407-9.362um.tifxyz/")


@lru_cache(maxsize=2)
def inverse_laplacian(n):
    """Exact discrete Dirichlet solver for the two tested square hole sizes."""
    line = np.diag(np.full(n,2.0))+np.diag(np.full(n-1,-1.0),1)+np.diag(np.full(n-1,-1.0),-1)
    return np.linalg.inv(np.kron(np.eye(n),line)+np.kron(line,np.eye(n)))


def fill(boundary):
    """Input only the four observed rims; return predictions of interior XYZ."""
    top, bottom, left, right = boundary
    count = len(top)-2
    t = np.arange(1, count+1) / (count+1)
    u, v = t[None,:,None], t[:,None,None]
    h = left[1:-1,None,:]*(1-u) + right[1:-1,None,:]*u
    vert = top[None,1:-1,:]*(1-v) + bottom[None,1:-1,:]*v
    corners = (top[0]*(1-u)+top[-1]*u)*(1-v)+(bottom[0]*(1-u)+bottom[-1]*u)*v
    rhs = np.zeros_like(h+vert)
    rhs[0] += top[1:-1]
    rhs[-1] += bottom[1:-1]
    rhs[:,0] += left[1:-1]
    rhs[:,-1] += right[1:-1]
    harmonic = (inverse_laplacian(count)@rhs.reshape(-1,3)).reshape(count,count,3)
    return {"horizontal":h, "vertical":vert, "average":(h+vert)/2,
            "harmonic":harmonic, "coons":h+vert-corners}


def main():
    def fetch(name):
        with urlopen(BASE+name, timeout=15) as response:
            b = response.read()
        return hashlib.sha256(b).hexdigest(), np.asarray(Image.open(io.BytesIO(b)))
    with ThreadPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(fetch, ["x.tif","y.tif","z.tif"]))
    s = np.stack([a for _,a in parts],axis=-1).astype(float)
    valid = np.isfinite(s).all(-1) & (s>=0).all(-1)
    result = {"source":BASE, "input_sha256":{a+".tif":v[0] for a,v in zip("xyz",parts)},
              "shape":list(s.shape), "coverage_scope":"Only intact, finite, nonnegative original rings and interiors. Non-overlapping even/odd disjoint tiles for small vs large holes. Nearest grid neighbors of hidden targets define normals for retrospective scoring only."}
    for n, parity in [(3,0),(7,1)]:
        errors = {}
        blocks = 0
        for r in range(2,s.shape[0]-n-2,16):
            for c in range(2,s.shape[1]-n-2,16):
                if ((r//16+c//16)%2)!=parity:
                    continue
                a = s[r-1:r+n+1,c-1:c+n+1]
                if not valid[r-1:r+n+1,c-1:c+n+1].all():
                    continue
                targets = a[1:-1,1:-1]
                normal = np.cross(a[1:-1,2:]-a[1:-1,:-2],a[2:,1:-1]-a[:-2,1:-1])
                length = np.linalg.norm(normal, axis=-1)
                if (length < 1e-8).any():
                    continue
                normal /= length[...,None]
                for name,p in fill((a[0],a[-1],a[:,0],a[:,-1])).items():
                    d = p-targets
                    pair = errors.setdefault(name, ([],[]))
                    pair[0].extend(np.linalg.norm(d,axis=-1).ravel())
                    pair[1].extend(np.abs(np.sum(normal*d,axis=-1)).ravel())
                blocks += 1
        result[str(n)] = {"holes":blocks,"points":blocks*n*n,
            "methods":{k:{"rmse_vox":float(np.mean(np.square(e))**.5),
                          "p95_normal_vox":float(np.quantile(ne,.95)),
                          "max_normal_vox":float(np.max(ne)),
                          "fraction_within_3_euclidean":float(np.mean(np.array(e)<=3))}
                       for k,(e,ne) in errors.items()}}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

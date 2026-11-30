"""Show two retrospective geometry comparisons on the corresponding raw CT sections."""
from functools import lru_cache
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vesuvius_paris4_stripe_replay"))
from sheet import BASE, fill

VOLUME = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/"
          "20250728140407-9.362um-1.2m-113keV-masked.zarr/")
CHUNK = 128
DEPTH_RANGE = 26
mesh_identity = {}
chunk_identity = {}


def fetch(url, limit):
    with urlopen(url, timeout=15) as body:
        result = body.read(limit + 1)
    if len(result) > limit:
        raise ValueError(f"response exceeded expected size: {url}")
    return result


@lru_cache(maxsize=16)
def load_chunk(index):
    if len(chunk_identity) >= 20:
        raise ValueError("raw CT review exceeded its fixed chunk budget")
    key = "0/" + "/".join(map(str, index))
    content = fetch(VOLUME + key, CHUNK ** 3)
    assert len(content) == CHUNK ** 3
    chunk_identity[key] = sha256(content).hexdigest()
    return np.frombuffer(content, dtype=np.uint8).reshape((CHUNK,) * 3)


def trilinear(xyz):
    points = xyz[..., ::-1].reshape(-1, 3)
    low = np.floor(points).astype(int)
    fraction = points - low
    values = np.zeros(len(points))
    for corner in product((0, 1), repeat=3):
        corner = np.array(corner)
        voxels = low + corner
        keys = voxels // CHUNK
        local = voxels % CHUNK
        weight = np.prod(np.where(corner == 1, fraction, 1 - fraction), axis=1)
        for key in np.unique(keys, axis=0):
            keep = (keys == key).all(axis=1)
            volume = load_chunk(tuple(key))
            values[keep] += volume[tuple(local[keep].T)] * weight[keep]
    return values.reshape(xyz.shape[:-1])


def case_comparisons(mesh):
    for row in range(2, len(mesh) - 9, 16):
        for col in range(2, mesh.shape[1] - 9, 16):
            if (row // 16 + col // 16) % 2 != 1:
                continue
            region = mesh[row-1:row+8, col-1:col+8]
            if not np.isfinite(region).all() or (region < 0).any():
                continue
            estimates = fill((region[0], region[-1], region[:, 0], region[:, -1]))
            reference = region[4]
            along = reference[-1] - reference[0]
            across = ((region[-1] - region[0])[[0, -1]]).mean(axis=0)
            normal = np.cross(along, across)
            assert np.linalg.norm(normal) > 0
            normal /= np.linalg.norm(normal)
            displacements = {
                name: (estimates[name][3] - reference[1:-1]) @ normal
                for name in ("harmonic", "coons")
            }
            yield (row, col, reference, normal, displacements)


def render(label, case, output):
    row, col, reference, normal, offsets = case
    samples = np.linspace(0, 8, 321)
    depth = np.linspace(DEPTH_RANGE, -DEPTH_RANGE, 161)
    center = np.stack([np.interp(samples, np.arange(9), axis) for axis in reference.T], axis=-1)
    points = center[None, :, :] + depth[:, None, None] * normal
    cross = trilinear(points)
    lo, hi = np.percentile(cross, [3, 97])
    assert hi > lo
    panel = np.uint8(np.round(np.clip((cross - lo) / (hi - lo), 0, 1) * 255))
    img = Image.fromarray(panel).convert("RGB").resize((642, 322))
    img_all = Image.new("RGB", (642, 367), (20, 20, 20))
    img_all.paste(img, (0, 0))
    draw = ImageDraw.Draw(img_all)
    for x in range(0, 642, 12):
        draw.line((x, 161, x + 6, 161), fill="#63dcf6", width=2)
    for name, color in [("harmonic", "#ffa84e"), ("coons", "#f08ae5")]:
        for col_number, value in enumerate(offsets[name], 1):
            x = col_number * 80
            y = round((DEPTH_RANGE - float(value)) * 321 / (2 * DEPTH_RANGE))
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    draw.text((8, 329), f"PHerc0139 raw CT   mesh row {row}, column {col}   |   section through hole center",
              fill="white")
    for x, value, color in [(8, "Published reference", "#63dcf6"), (160, "Harmonic", "#ffa84e"),
                            (253, "Coons", "#f08ae5"), (340, "Vertical range +/-26 native voxels", "white")]:
        draw.text((x, 348), value, fill=color)
    name = label + ".png"
    img_all.save(output / name)
    return {"file": name, "row": row, "column": col, "display_percentiles": [float(lo), float(hi)],
            "central_row_normal_error_voxels": {key: values.tolist() for key, values in offsets.items()},
            "sha256": sha256((output / name).read_bytes()).hexdigest()}


def main():
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads(fetch(VOLUME + "0/.zarray", 4096))
    assert meta["chunks"] == [128] * 3 and meta["dtype"] == "|u1" and meta["compressor"] is None
    parts = []
    for axis in "xyz":
        name = axis + ".tif"
        b = fetch(BASE + name, 400_000)
        mesh_identity[name] = sha256(b).hexdigest()
        parts.append(np.asarray(Image.open(io.BytesIO(b))))
    mesh = np.stack(parts, axis=-1).astype(float)
    cases = list(case_comparisons(mesh))
    improvement = max(cases, key=lambda c: np.mean(abs(c[-1]["harmonic"])) - np.mean(abs(c[-1]["coons"])))
    remaining = max(cases, key=lambda c: max(abs(c[-1]["coons"])))
    illustrations = [render("larger-improvement", improvement, output),
                     render("larger-residual", remaining, output)]
    report = {"selection": "Retrospective illustrations selected from central rows of 7x7 test holes.",
              "scope": "Sampled a curved section centered on the published mesh row. Overlays show projected normal displacement. They do not prove sheet identity or visible fibers across the hole.",
              "mesh_source": BASE, "mesh_sha256": mesh_identity, "native_ct": VOLUME,
              "chunk_sha256": chunk_identity, "illustrations": illustrations}
    (output / "ct_sections.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Rendered {len(illustrations)} sections from {len(chunk_identity)} verified raw chunks.")


if __name__ == "__main__":
    main()

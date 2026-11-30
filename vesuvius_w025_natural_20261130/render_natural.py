"""Render a committed, naturally missing patch against its original CT volume."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

SIBLINGS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SIBLINGS / "vesuvius_ct_section_20261130"))
from ct_sections import VOLUME, chunk_identity, trilinear
from repair_tifxyz import load
from sheet import fill


def contrast(values, limits):
    low, high = limits
    return Image.fromarray(np.uint8(np.clip((values-low)/(high-low), 0, 1) * 255)).convert("RGB")


def texture(region):
    row, col = np.meshgrid(np.linspace(0, 4, 129), np.linspace(0, 4, 129), indexing="ij")
    lower_r = np.minimum(row.astype(int), 3)
    lower_c = np.minimum(col.astype(int), 3)
    dr, dc = (row-lower_r)[..., None], (col-lower_c)[..., None]
    points = ((1-dr)*(1-dc)*region[lower_r, lower_c] + dr*(1-dc)*region[lower_r+1, lower_c]
              + (1-dr)*dc*region[lower_r, lower_c+1] + dr*dc*region[lower_r+1, lower_c+1])
    return trilinear(points)


def render(row, col, original, candidate, output_folder):
    previous = original[row-1:row+4, col-1:col+4]
    fixed = candidate[row-1:row+4, col-1:col+4]
    assert (previous[1:-1, 1:-1] < 0).any(axis=-1).all()
    estimated = fill((previous[0], previous[-1], previous[:, 0], previous[:, -1]))
    harmonic = fixed.copy()
    harmonic[1:-1, 1:-1] = estimated["harmonic"]
    assert np.max(np.abs(fixed[1:-1, 1:-1] - estimated["coons"])) < 0.002
    assert np.array_equal(fixed[0], previous[0]) and np.array_equal(fixed[-1], previous[-1])
    assert np.array_equal(fixed[:, 0], previous[:, 0]) and np.array_equal(fixed[:, -1], previous[:, -1])

    centerline = fixed[2]
    direction = centerline[-1] - centerline[0]
    side = (fixed[-1] - fixed[0])[[0, -1]].mean(axis=0)
    normal = np.cross(direction, side)
    normal /= np.linalg.norm(normal)
    difference = (harmonic[2] - centerline) @ normal
    tangents = np.linalg.norm(harmonic[2] - centerline - difference[:, None] * normal, axis=-1)
    across = np.linspace(0, 4, 321)
    vertical = np.linspace(24, -24, 193)
    path = np.stack([np.interp(across, np.arange(5), values) for values in centerline.T], axis=-1)
    intensity = trilinear(path[None, :, :] + vertical[:, None, None] * normal)
    candidate_texture = texture(fixed)
    baseline_texture = texture(harmonic)
    bounds = np.percentile(np.stack([candidate_texture, baseline_texture]), [2, 98])
    image = Image.new("RGB", (642, 718), (20, 20, 20))
    image.paste(contrast(intensity, np.percentile(intensity, [2, 98])).resize((642, 386)), (0, 0))
    image.paste(contrast(candidate_texture, bounds).resize((310, 310)), (0, 405))
    image.paste(contrast(baseline_texture, bounds).resize((310, 310)), (331, 405))
    mark = ImageDraw.Draw(image)
    mark.text((6, 392), f"Raw CT section   (row {row}, col {col})   |   cyan Coons   |   orange harmonic",
              fill="white")
    for horizontal in range(3, 642, 12):
        mark.line((horizontal, 193, min(horizontal + 6, 641), 193), fill="#62dcf4", width=2)
    for i, error in enumerate(difference):
        x = 3 + i * 159
        y = round((24 - float(error)) / 48 * 385)
        mark.ellipse((x-3,y-3,x+3,y+3), fill="#ffad54")
    for x, label in [(0, "Coons texture"), (331, "Harmonic texture")]:
        mark.rectangle((x+79, 483, x+232, 637), outline="#eafb63", width=1)
        mark.text((x+3, 410), label, fill="white", stroke_width=2, stroke_fill="#202020")
    asset = output_folder / f"w025-hole-{row}-{col}.png"
    image.save(asset)
    return {
        "row":row, "column":col, "applied_points":9,
        "normal_difference_voxels": difference.tolist(),
        "max_in_plane_difference_voxels":float(tangents.max()),
        "cross_section_raw_intensity_bounds":[float(intensity.min()),float(intensity.max())],
        "asset":asset.name, "sha256":sha256(asset.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("preview", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _, observed = load(args.source)
    _, candidate = load(args.preview)
    valid = np.isfinite(observed).all(axis=-1) & (observed>=0).all(axis=-1)
    assert np.array_equal(candidate[valid], observed[valid])
    changes = (~valid) & np.isfinite(candidate).all(axis=-1) & (candidate>=0).all(axis=-1)
    assert int(changes.sum()) == 18
    rows = [render(r,c,observed,candidate,args.output) for r,c in [(134,72),(270,245)]]
    report = {"raw_base": VOLUME, "source":args.source.name,
              "input_sha256":{name:sha256((args.source / name).read_bytes()).hexdigest()
                              for name in ["x.tif","y.tif","z.tif","meta.json"]},
              "filled_vertices":int(changes.sum()), "valid_retained":int(valid.sum()),
              "results":rows, "chunk_sha256":chunk_identity}
    (args.output / "natural_ct.json").write_text(json.dumps(report, indent=2)+"\n")
    print(f"Rendered {len(rows)} natural gaps against {len(chunk_identity)} raw native chunks.")


if __name__ == "__main__":
    main()

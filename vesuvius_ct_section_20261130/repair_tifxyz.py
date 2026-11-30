"""Write a preview tifxyz with small enclosed rectangular holes filled by Coons interpolation."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label


def repair(points, max_side=7):
    valid = np.isfinite(points).all(axis=-1) & (points >= 0).all(axis=-1)
    components, count = label(~valid, structure=np.ones((3, 3), dtype=int))
    result = points.copy()
    repairs = []
    for bounds in find_objects(components, max_label=count):
        rows, cols = bounds
        r0, r1, c0, c1 = rows.start, rows.stop, cols.start, cols.stop
        height, width = r1-r0, c1-c0
        if max(height, width) > max_side or min(r0, c0) == 0 or (
            r1 == points.shape[0] or c1 == points.shape[1]
        ):
            continue
        if valid[rows, cols].any():
            continue
        rim = valid[r0-1:r1+1, c0-1:c1+1]
        if not (rim[0].all() and rim[-1].all() and rim[:, 0].all() and rim[:, -1].all()):
            continue
        patch = points[r0-1:r1+1, c0-1:c1+1].astype(np.float64)
        u = np.arange(1, width+1)[None, :, None] / (width+1)
        v = np.arange(1, height+1)[:, None, None] / (height+1)
        horizontal = (1-u)*patch[1:-1, :1] + u*patch[1:-1, -1:]
        vertical = (1-v)*patch[:1, 1:-1] + v*patch[-1:, 1:-1]
        corners = (1-v)*((1-u)*patch[0, 0]+u*patch[0, -1]) + v*((1-u)*patch[-1, 0]+u*patch[-1, -1])
        fill = (horizontal + vertical - corners).astype(points.dtype)
        if not np.isfinite(fill).all() or (fill < 0).any():
            continue
        result[rows, cols] = fill
        repairs.append({"row": r0, "column": c0, "height": height, "width": width})
    assert np.array_equal(result[valid], points[valid])
    return result, repairs


def load(folder):
    with (folder / "meta.json").open() as f:
        meta = json.load(f)
    if meta["format"] != "tifxyz":
        raise ValueError("expected tifxyz metadata")
    parts = []
    for channel in "xyz":
        with Image.open(folder / (channel + ".tif")) as image:
            if image.mode != "F":
                raise ValueError("coordinate TIFFs must be float32")
            parts.append(np.asarray(image))
    return meta, np.stack(parts, axis=-1)


def write(folder, meta, points):
    valid = points[np.isfinite(points).all(axis=-1) & (points >= 0).all(axis=-1)]
    metadata = {key: value for key, value in meta.items() if key not in {"area_vx2", "bbox", "uuid"}}
    metadata.update(uuid=folder.name, bbox=[valid.min(axis=0).tolist(), valid.max(axis=0).tolist()])
    with TemporaryDirectory(prefix="tifxyz-preview-", dir=folder.parent) as temporary:
        staging = Path(temporary) / folder.name
        staging.mkdir()
        for index, channel in enumerate("xyz"):
            Image.fromarray(points[:, :, index]).save(staging / (channel + ".tif"))
        (staging / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")
        readback_meta, readback = load(staging)
        assert readback_meta == metadata and np.array_equal(readback, points, equal_nan=True)
        folder.mkdir()
        for item in staging.iterdir():
            item.rename(folder / item.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("preview", nargs="?", type=Path)
    args = parser.parse_args()
    meta, surface = load(args.source)
    repaired, changes = repair(surface)
    if changes and args.preview is not None:
        write(args.preview, meta, repaired)
    print(json.dumps({"rectangles": changes, "preview_written": bool(changes and args.preview)}, indent=2))


if __name__ == "__main__":
    main()

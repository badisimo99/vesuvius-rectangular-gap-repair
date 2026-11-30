"""Check the real CLI round trip and conservative repair boundary on exact test geometry."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from repair_tifxyz import load, write

with TemporaryDirectory(prefix="test-tifxyz-") as directory:
    root = Path(directory)
    y, x = np.indices((32, 35), dtype=np.float32)
    exact = np.stack([x + 100, y + 200, x**2 + 3*y**2 + x*y + 300], axis=-1)
    corrupted = exact.copy()
    corrupted[4:7, 8:15] = -1
    corrupted[8:16, 25:29] = -1
    corrupted[0:3, 4:8] = -1
    corrupted[18:22, 6:10] = -1
    corrupted[18, 6] = exact[18, 6]
    source = root / "source"
    preview = root / "preview"
    write(source, {"format": "tifxyz", "type": "seg", "scale": [1, 1]}, corrupted)
    before = {asset.name: asset.read_bytes() for asset in source.iterdir()}
    cli = Path(__file__).with_name("repair_tifxyz.py")
    cmd = [sys.executable, str(cli), str(source)]
    report = json.loads(subprocess.run(cmd, check=True, capture_output=True).stdout)
    assert not report["preview_written"]
    report = json.loads(subprocess.run([*cmd, str(preview)], check=True, capture_output=True).stdout)
    assert report == {"rectangles": [{"row": 4, "column": 8, "height": 3, "width": 7}], "preview_written": True}
    expected = corrupted.copy()
    expected[4:7, 8:15] = exact[4:7, 8:15]
    meta, actual = load(preview)
    assert np.array_equal(actual, expected)
    assert meta["scale"] == [1, 1] and meta["uuid"] == "preview"
    assert before == {asset.name: asset.read_bytes() for asset in source.iterdir()}
    repeat = subprocess.run([*cmd, str(preview)], capture_output=True)
    assert repeat.returncode != 0
    _, actual = load(preview)
    assert np.array_equal(actual, expected)
print("PASS exact 3x7 rectangular reconstruction, edge/oversize/L-shape exclusions, immutable input and no overwrite")

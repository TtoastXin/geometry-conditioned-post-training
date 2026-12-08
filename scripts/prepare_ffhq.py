"""Build the FFHQ 256 x 256 array from the official images1024x1024.zip.

  python scripts/prepare_ffhq.py --zip images1024x1024.zip --json ffhq-dataset-v2.json --out data/ffhq256

Writes <out>/ffhq256_uint8.npy with 70000 images, row = FFHQ image number. Images are downscaled with the
guided-diffusion center_crop_arr. Images 00000 to 59999 are used for training.
"""
import argparse
import io
import json
import os
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcpt.data import center_crop_arr  # noqa: E402

SIZE = 256
_ZIP = None


def _init(zip_path):
    global _ZIP
    _ZIP = zipfile.ZipFile(zip_path)


def _work(job):
    idx, member = job
    img = Image.open(io.BytesIO(_ZIP.read(member))).convert("RGB")
    assert img.size == (1024, 1024), (member, img.size)
    return idx, center_crop_arr(img, SIZE)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--zip", required=True, help="official images1024x1024.zip")
    ap.add_argument("--json", required=True, help="official ffhq-dataset-v2.json")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int, default=None, help="only the first N images")
    a = ap.parse_args()
    meta = json.loads(Path(a.json).read_text())
    with zipfile.ZipFile(a.zip) as zf:
        members = {os.path.basename(n): n for n in zf.namelist() if n.endswith(".png")}
    n = len(meta) if a.limit is None else a.limit
    jobs = [(i, members[os.path.basename(meta[str(i)]["image"]["file_path"])]) for i in range(n)]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "ffhq256_uint8.npy")
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(n, SIZE, SIZE, 3))
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.zip,)) as pool:
        for k, (idx, arr) in enumerate(pool.imap_unordered(_work, jobs, chunksize=16)):
            out[idx] = arr
            if (k + 1) % 5000 == 0:
                print(f"{k + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    out.flush()
    print(f"wrote {path} ({n} images)")


if __name__ == "__main__":
    main()

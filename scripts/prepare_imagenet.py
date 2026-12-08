"""Build the ImageNet 256 x 256 arrays from an ILSVRC2012 copy.

  python scripts/prepare_imagenet.py benchmark --val-dir ILSVRC2012/val --spec configs/benchmark/imagenet.json \
      --out data/imagenet256/imagenet256_benchmark_uint8.npy
  python scripts/prepare_imagenet.py train --root ILSVRC2012 --out data/imagenet256/imagenet256_train_uint8.npy

Images are converted to RGB and cropped with the guided-diffusion center_crop_arr. The training array holds all
1,281,167 training images, ordered by synset directory and then by file name.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcpt.data import center_crop_arr  # noqa: E402

N_TRAIN = 1281167
BLOCK = 2048


def benchmark(a):
    files = json.loads(Path(a.spec).read_text())["images"]["files"]
    rows = []
    for name in files:
        with Image.open(Path(a.val_dir) / name) as im:
            rows.append(center_crop_arr(im.convert("RGB")))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.stack(rows))
    print(f"wrote {out} ({len(rows)} images)")


def _work(job):
    path, root, start, names = job
    arr = np.load(path, mmap_mode="r+")
    for k, rel in enumerate(names):
        with Image.open(Path(root) / rel) as im:
            arr[start + k] = center_crop_arr(im.convert("RGB"))
    arr.flush()
    return len(names)


def train(a):
    root, out = Path(a.root), Path(a.out)
    if out.exists():
        print(f"{out} exists")
        return
    t0 = time.time()
    files = []
    for w in sorted(d.name for d in (root / "train").iterdir() if d.is_dir()):
        files += sorted(f"train/{w}/{f.name}" for f in (root / "train" / w).iterdir()
                        if f.is_file() and f.suffix == ".JPEG")
    assert len(files) == N_TRAIN, len(files)
    files = files[:a.limit]
    n = len(files)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npy")
    np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, 256, 256, 3))
    jobs = [(str(tmp), str(root), s, files[s:s + BLOCK]) for s in range(0, n, BLOCK)]
    done = 0
    with Pool(a.workers) as pool:
        for k in pool.imap_unordered(_work, jobs):
            done += k
            if done % (BLOCK * 50) < BLOCK:
                print(f"{done}/{n} {time.time() - t0:.0f}s", flush=True)
    os.replace(tmp, out)
    print(f"wrote {out} ({n} images)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark", help="the 64 evaluation images of a specification (validation split)")
    b.add_argument("--val-dir", required=True, help="directory of the ILSVRC2012_val_*.JPEG files")
    b.add_argument("--spec", required=True, help="configs/{benchmark,independent_test}/imagenet.json")
    b.add_argument("--out", required=True, help="output .npy")
    t = sub.add_parser("train", help="the training array")
    t.add_argument("--root", required=True, help="ILSVRC2012 directory with train/<WNID>/*.JPEG")
    t.add_argument("--out", required=True, help="output .npy")
    t.add_argument("--workers", type=int, default=os.cpu_count())
    t.add_argument("--limit", type=int, default=None, help="only the first N images")
    a = ap.parse_args()
    benchmark(a) if a.cmd == "benchmark" else train(a)


if __name__ == "__main__":
    main()

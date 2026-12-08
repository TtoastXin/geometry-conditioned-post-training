"""Build the measurement manifests of an evaluation set.

  python scripts/build_benchmark.py --spec configs/benchmark/ffhq.json --images data/ffhq256/ffhq256_uint8.npy \
      --out benchmark/ffhq

Writes <out>/<config>.pt for every configuration of the specification. Existing manifests are skipped.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcpt.benchmark import build_manifest, domain_images, load_spec  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--spec", required=True, help="configs/{benchmark,independent_test,stress}/<domain>.json")
    ap.add_argument("--images", required=True, help="prepared uint8 image array of the domain")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--configs", nargs="*", default=None, help="subset of the configurations (default: all)")
    a = ap.parse_args()
    spec = load_spec(a.spec)
    unknown = sorted(set(a.configs or []) - {c["name"] for c in spec["configs"]})
    if unknown:
        sys.exit(f"configurations not in {a.spec}: {unknown}")
    ds = domain_images(spec["images"], a.images, device="cuda")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for c in spec["configs"]:
        dst = out / f"{c['name']}.pt"
        if (a.configs and c["name"] not in a.configs) or dst.exists():
            continue
        man = build_manifest(c["cfg"], ds, int(spec["meas_seed"]), batch=int(spec["batch"]))
        man.update(family=c["family"], domain=spec["domain"])
        torch.save(man, dst.with_suffix(".tmp"))
        dst.with_suffix(".tmp").replace(dst)
        print(dst, flush=True)


if __name__ == "__main__":
    main()

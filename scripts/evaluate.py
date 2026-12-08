"""Restore the measurements of an evaluation set with a released checkpoint and write per-image metrics.

  python scripts/evaluate.py --checkpoint checkpoints/ours_ffhq_3m.pt --spec configs/benchmark/ffhq.json \
      --images data/ffhq256/ffhq256_uint8.npy --manifests benchmark/ffhq --nfe 5 20 --seed 9201 --out results/ours_ffhq

Writes <out>/<config>_nfe<K>_seed<S>.json for every configuration and NFE. Existing outputs are skipped.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcpt.benchmark import domain_images, load_spec  # noqa: E402
from gcpt.checkpoint import load_checkpoint  # noqa: E402
from gcpt.data import stream_generator  # noqa: E402
from gcpt.geometry import Geometry, family_of_cfg  # noqa: E402
from gcpt.metrics import Evaluator, summarize  # noqa: E402
from gcpt.operators import Frontend, MaskFrontend, load_task  # noqa: E402
from gcpt.sample import Method, ddpm  # noqa: E402
from gcpt.schedule import VPSchedule  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="released checkpoint")
    ap.add_argument("--spec", required=True, help="configs/{benchmark,independent_test,stress}/<domain>.json")
    ap.add_argument("--images", required=True, help="prepared uint8 image array of the domain")
    ap.add_argument("--manifests", required=True, help="directory of the manifests from scripts/build_benchmark.py")
    ap.add_argument("--configs", nargs="*", default=None, help="subset of the configurations (default: all)")
    ap.add_argument("--nfe", type=int, nargs="+", default=[5, 20], help="numbers of network evaluations")
    ap.add_argument("--seed", type=int, default=9201, help="sampler seed")
    ap.add_argument("--batch", type=int, default=16, help="images per sampling batch")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args()
    spec = load_spec(a.spec)
    names = [c["name"] for c in spec["configs"]]
    unknown = sorted(set(a.configs or []) - set(names))
    if unknown:
        sys.exit(f"configurations not in {a.spec}: {unknown}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, meta = load_checkpoint(a.checkpoint, "cuda")
    assert spec["domain"] == meta["domain"], f"{a.spec} is a {spec['domain']} set, the checkpoint is {meta['domain']}"
    sched = VPSchedule()
    ds = domain_images(spec["images"], a.images, device="cuda")
    method = Method(model)
    ev = Evaluator()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in a.configs or names:
        man = torch.load(Path(a.manifests) / f"{name}.pt", map_location="cpu", weights_only=True)
        assert man["image_ids"] == [int(i) for i in ds.ids], f"manifest {name} was built for other images"
        cfg = man["task"]
        is_mask = cfg["kind"] == "noisy_mask_iid"
        family = family_of_cfg(cfg)
        if is_mask:
            fe_all = MaskFrontend(man["mask"], float(cfg["sigma_y"]), cfg["name"]).to("cuda")
        else:
            fe_all = Frontend(load_task(cfg).to("cuda"))
        n = len(ds)
        for nfe in a.nfe:
            dst = out / f"{name}_nfe{nfe:03d}_seed{a.seed}.json"
            if dst.exists():
                continue
            recs, times = [], []
            method.calls = 0
            for i in range(0, n, a.batch):
                idx = np.arange(i, min(n, i + a.batch))
                x0 = ds.get(idx)
                y = man["y"][idx].cuda()
                method.fe = fe_all.rows(slice(i, i + len(idx))) if is_mask else fe_all
                method.geo = Geometry(method.fe, family)
                gen = stream_generator(a.seed, i, 1, "cuda")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                xs = ddpm(method, y, sched, nfe, gen, x0.shape)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0, len(idx)))
                m = ev(xs, x0)
                for j in range(len(idx)):
                    recs.append(dict(image_id=int(ds.ids[idx[j]]), **{k: float(v[j]) for k, v in m.items()}))
            rec = dict(config=name, family=family, task=cfg, nfe=nfe, seed=a.seed, batch=a.batch,
                       calls_per_batch=method.calls / math.ceil(n / a.batch),
                       sec_per_image=sum(t for t, _ in times) / sum(b for _, b in times),
                       checkpoint={k: meta[k] for k in ("method", "domain", "exposure_kimg")},
                       summary=summarize(recs), per_image=recs)
            dst.with_suffix(".tmp").write_text(json.dumps(rec, indent=1))
            dst.with_suffix(".tmp").replace(dst)
            print(json.dumps(dict(config=name, nfe=nfe, **{k: round(v, 4) for k, v in rec["summary"].items()})),
                  flush=True)


if __name__ == "__main__":
    main()

"""Convert a training checkpoint of scripts/train.py to the release format (EMA weights and model metadata).

  python scripts/export_checkpoint.py --checkpoint runs/ours_ffhq/eval_n0003000000.pt \
      --reference runs/ffhq_reference.pt --out checkpoints/ours_ffhq_3m.pt

--reference is the centred reference of the run, needed for --method ours checkpoints.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcpt.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, help="eval_n<images>.pt of a scripts/train.py run")
    ap.add_argument("--reference", default=None, help="centred reference of the run (method ours)")
    ap.add_argument("--out", required=True, help="release checkpoint to write")
    a = ap.parse_args()
    st = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    method, args = st["method"], st["args"]
    domain = {"ffhq": "ffhq", "in": "imagenet"}[args["source"]]
    ema = st["ema"]
    key = "base.unet.input_blocks.0.0.weight" if method == "ours" else "unet.input_blocks.0.0.weight"
    ref = None
    if method == "ours":
        assert a.reference, "--reference is required for method 'ours'"
        ref = torch.load(a.reference, map_location="cpu", weights_only=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(a.out, method, domain, int(ema[key].shape[0]), ema, reference=ref,
                    init_seed=int(args.get("init_seed", 0)), head_seed=int(args.get("head_seed", 0)),
                    exposure_kimg=int(st["nimg"]) / 1000)
    model, _ = load_checkpoint(a.out, "cpu")
    sd = model.state_dict()
    assert set(sd) == set(ema) and all(torch.equal(sd[k], ema[k].cpu()) for k in ema), "weights differ after export"
    print(f"wrote {a.out} ({method}, {domain}, {int(st['nimg'])} training images)")


if __name__ == "__main__":
    main()

"""Post-train a pretrained diffusion prior: the method (--method ours) or the EPS fine-tuning baseline (--method eps_ft).

  python scripts/train.py --method ours --source ffhq --prior models/ffhq_10m.pt --data data/ffhq256/ffhq256_uint8.npy \
      --reference runs/ffhq_reference.pt --kimg 3000 --out runs/ours_ffhq
  python scripts/train.py --method eps_ft --source ffhq --prior models/ffhq_10m.pt --data data/ffhq256/ffhq256_uint8.npy \
      --kimg 3000 --out runs/eps_ft_ffhq

The remaining arguments go to gcpt.train_ours / gcpt.train_eps_ft (see `--method ours --help`). Rerunning the same command
resumes from <out>/resume.pt. Convert a training checkpoint to the release format with scripts/export_checkpoint.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    argv = sys.argv[1:]
    if "--method" not in argv or argv.index("--method") + 1 >= len(argv):
        sys.exit("usage: scripts/train.py --method ours|eps_ft [training arguments]")
    i = argv.index("--method")
    method = argv[i + 1]
    rest = argv[:i] + argv[i + 2:]
    if method == "ours":
        from gcpt.train_ours import main as run
    elif method == "eps_ft":
        from gcpt.train_eps_ft import main as run
    else:
        sys.exit(f"unknown --method {method} (ours | eps_ft)")
    return run(rest)


if __name__ == "__main__":
    sys.exit(main())

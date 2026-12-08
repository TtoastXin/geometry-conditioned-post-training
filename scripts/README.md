# Scripts

All commands run from the repository root. The paths `data/`, `models/`, `checkpoints/`, `benchmark/`, `results/` and `runs/` are examples.

## Data

FFHQ. Download `images1024x1024.zip` and `ffhq-dataset-v2.json` from the [FFHQ repository](https://github.com/NVlabs/ffhq-dataset) (CC BY-NC-SA 4.0), then

```bash
python scripts/prepare_ffhq.py --zip images1024x1024.zip --json ffhq-dataset-v2.json --out data/ffhq256
```

This writes `data/ffhq256/ffhq256_uint8.npy` with the 70000 images at 256 x 256, one row per FFHQ image number. Images 00000 to 59999 are used for training.

ImageNet. With an ILSVRC2012 copy,

```bash
python scripts/prepare_imagenet.py benchmark --val-dir ILSVRC2012/val --spec configs/benchmark/imagenet.json \
    --out data/imagenet256/imagenet256_benchmark_uint8.npy
python scripts/prepare_imagenet.py benchmark --val-dir ILSVRC2012/val --spec configs/independent_test/imagenet.json \
    --out data/imagenet256/imagenet256_test_uint8.npy
python scripts/prepare_imagenet.py train --root ILSVRC2012 --out data/imagenet256/imagenet256_train_uint8.npy
```

The first two commands write the 64 validation images of the common benchmark and of the independent test set. The stress tests use the images of the independent test set. The third command writes the 1,281,167 training images (about 250 GB).

## Common benchmark

```bash
python scripts/build_benchmark.py --spec configs/benchmark/ffhq.json --images data/ffhq256/ffhq256_uint8.npy \
    --out benchmark/ffhq
for s in 9201 9202 9203
do
  python scripts/evaluate.py --checkpoint checkpoints/ours_ffhq_3m.pt --spec configs/benchmark/ffhq.json \
      --images data/ffhq256/ffhq256_uint8.npy --manifests benchmark/ffhq --nfe 5 20 --seed $s --out results/ours_ffhq
done
python scripts/summarize.py --runs results/ours_ffhq --spec configs/benchmark/ffhq.json --nfe 5 20 --seeds 9201 9202 9203
```

Each domain has 70 operator configurations, 14 per family, on 64 images. `build_benchmark.py` writes one measurement file per configuration. `evaluate.py` writes the metrics of every image for each configuration, number of network evaluations and sampler seed (fields in [`configs/README.md`](../configs/README.md)). `summarize.py` averages over the seeds, the 14 configurations of each family and the five families. For ImageNet use `configs/benchmark/imagenet.json`, the ImageNet benchmark array and the ImageNet checkpoints.

Both `build_benchmark.py` and `evaluate.py` skip outputs that already exist, so an interrupted run can be restarted with the same command. Use a new output directory after changing a setting. The measurement noise is drawn on the GPU, so on other GPUs or library versions results may differ slightly from the paper.

LPIPS downloads the torchvision AlexNet weights on first use. On a machine without internet access, create the model once with `lpips.LPIPS(net='alex')` in Python where a connection is available.

## Independent test set and stress tests

The supplementary material evaluates the released checkpoints on the 70 configurations of the independent test set and the 23 configurations of the stress tests, with 5 network evaluations and the sampler seeds 11401 and 11402.

```bash
python scripts/build_benchmark.py --spec configs/independent_test/ffhq.json --images data/ffhq256/ffhq256_uint8.npy \
    --out benchmark/ffhq_test
python scripts/build_benchmark.py --spec configs/stress/ffhq.json --images data/ffhq256/ffhq256_uint8.npy \
    --out benchmark/ffhq_stress
for s in 11401 11402
do
  python scripts/evaluate.py --checkpoint checkpoints/ours_ffhq_3m.pt --spec configs/independent_test/ffhq.json \
      --images data/ffhq256/ffhq256_uint8.npy --manifests benchmark/ffhq_test --nfe 5 --seed $s --out results/ours_ffhq_test
  python scripts/evaluate.py --checkpoint checkpoints/ours_ffhq_3m.pt --spec configs/stress/ffhq.json \
      --images data/ffhq256/ffhq256_uint8.npy --manifests benchmark/ffhq_stress --nfe 5 --seed $s --out results/ours_ffhq_stress
done
python scripts/summarize.py --runs results/ours_ffhq_test --spec configs/independent_test/ffhq.json --nfe 5 --seeds 11401 11402
python scripts/summarize.py --runs results/ours_ffhq_stress --spec configs/stress/ffhq.json --nfe 5 --seeds 11401 11402
```

The first summary gives the per-family results of the independent test set, the second the mean of each stress group.

## Training

```bash
python scripts/train.py --method ours --source ffhq --prior models/ffhq_10m.pt \
    --data data/ffhq256/ffhq256_uint8.npy --reference runs/ffhq_reference.pt --kimg 3000 --out runs/ours_ffhq
python scripts/train.py --method eps_ft --source ffhq --prior models/ffhq_10m.pt \
    --data data/ffhq256/ffhq256_uint8.npy --kimg 3000 --out runs/eps_ft_ffhq
```

For ImageNet use `--source in`, the guided-diffusion prior and the ImageNet training array. The defaults are the settings of the paper: global batch 64, Adam with learning rate 1e-4 (1e-3 for the mode head) after a warm-up of 200k images, an EMA with a half-life of 500k images, and mixed precision. `--reference` is the centred reference spectrum used to select the modes. It is computed from 2048 training images on first use and then read from the file.

A run writes `eval_n<images>.pt` at the milestones, `resume.pt` every 30 minutes, `log.jsonl` and `operators.jsonl`. Rerunning the same command resumes the run, and `--time-limit-min` stops it cleanly before a scheduler limit. Training on GPUs is not bitwise repeatable, so two runs with the same seed differ slightly.

Convert a training checkpoint to the release format with

```bash
python scripts/export_checkpoint.py --checkpoint runs/ours_ffhq/eval_n0003000000.pt \
    --reference runs/ffhq_reference.pt --out checkpoints/ours_ffhq_3m.pt
```

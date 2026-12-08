# Geometry-Conditioned Post-Training

Code and trained models for *Geometry-Conditioned Post-Training: Teaching Diffusion Priors to Use Exact Measurement Geometry in Inverse Problems* by Xin Zhao, Nico Scherf, Robert Trampel, Kerrin J. Pine and Nikolaus Weiskopf.

For linear inverse problems with Gaussian measurement noise, the Exact Posterior Score (EPS) turns restoration into a denoising task with an exact training target. Geometry-conditioned post-training trains a pretrained diffusion prior on this target and lets the network use the known measurement geometry. A lightweight residual branch applies the normalized EPS covariance to backbone features, and a mode head predicts the image along a few operator-chosen directions under direct supervision. One model per domain (FFHQ, ImageNet) serves motion deblurring, Gaussian deblurring, super-resolution, and random and box inpainting with 5 to 20 network evaluations. The repository also contains the EPS fine-tuning baseline of the paper.

## Installation

With Python 3.12, install PyTorch 2.10 for your platform from [pytorch.org](https://pytorch.org), then

```sh
git clone https://github.com/TtoastXin/geometry-conditioned-post-training
cd geometry-conditioned-post-training
pip install -r requirements.txt
python scripts/fetch_motionblur.py
```

`fetch_motionblur.py` downloads the motion-blur kernel generator of [LeviBorodenko/motionblur](https://github.com/LeviBorodenko/motionblur), which is not included here because its repository has no license file. `python -m pytest -q tests` runs the tests. We ran the code on AMD MI300A (ROCm 7.2) and NVIDIA A100 (CUDA 13.0) GPUs.

## Quickstart

Download the two FFHQ checkpoints into `checkpoints/`:

```sh
pip install huggingface_hub
hf download TtoastXin/geometry-conditioned-post-training ours_ffhq_3m.pt eps_ft_ffhq_3m.pt --local-dir checkpoints
```

[`examples/quickstart.ipynb`](examples/quickstart.ipynb) restores an FFHQ image from a random-mask and a box-mask measurement with 5 network evaluations and shows both models next to the measurement. Open it with Jupyter.

## Checkpoints

The checkpoints are on [Hugging Face](https://huggingface.co/TtoastXin/geometry-conditioned-post-training).

| File | Model | Domain |
|---|---|---|
| `ours_ffhq_3m.pt` | geometry-conditioned post-training | FFHQ |
| `ours_imagenet_3m.pt` | geometry-conditioned post-training | ImageNet |
| `eps_ft_ffhq_3m.pt` | EPS fine-tuning | FFHQ |
| `eps_ft_imagenet_3m.pt` | EPS fine-tuning | ImageNet |

All four were post-trained on 3 million images. Training starts from `ffhq_10m.pt` of [DPS](https://github.com/DPS2022/diffusion-posterior-sampling) for FFHQ and `256x256_diffusion_uncond.pt` of [guided-diffusion](https://github.com/openai/guided-diffusion) for ImageNet. These pretrained priors are not needed to use the checkpoints.

## Running the experiments

[`scripts/README.md`](scripts/README.md) describes how to prepare the data, build the measurements, evaluate the checkpoints and train both models, for the common benchmark of the paper and for the independent test set and the stress tests of the supplementary material. [`configs/README.md`](configs/README.md) describes the evaluation sets and lists the settings of the training-free baselines, which are not part of this repository.

## License

MIT License (`LICENSE`). The checkpoints are released under CC BY-NC-SA 4.0, since they were trained on FFHQ (CC BY-NC-SA 4.0) and ImageNet (non-commercial research use). The pretrained FFHQ prior has no explicit license for its weights, and the DPS paper attributes it to Choi et al. (2021). `gcpt/third_party/adm` is from openai/guided-diffusion (MIT, see its `LICENSE` and `NOTICE`). The example image `examples/ffhq_62915.png` is an FFHQ image published under the Public Domain Mark (`examples/NOTICE.md`).

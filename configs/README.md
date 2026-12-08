# Configurations

## Evaluation sets

Each evaluation set is specified by one file per domain (`ffhq.json`, `imagenet.json`).

| Directory | Evaluation set | Configurations | Images per domain |
|---|---|---|---|
| `benchmark/` | common benchmark of the main paper | 70, 14 per family within the training ranges | 64 |
| `independent_test/` | independent test set of the supplementary material | 70, 14 per family, drawn by the rule of the development set | 64 new images |
| `stress/` | stress tests of the supplementary material | 23 in six groups | the images of the independent test set |

The images of the independent test set were not used for post-training, development or the common benchmark. Its motion kernels come from new generator seeds and were checked not to coincide with kernels of the training stream.

| Field | Meaning |
|---|---|
| `domain` | `ffhq` or `imagenet` |
| `meas_seed` | seed of the measurement noise stream (common benchmark 4201 FFHQ and 4202 ImageNet, independent test set and stress tests 11301 FFHQ and 11302 ImageNet) |
| `batch` | images per noise batch when the measurements are built (25 for the common benchmark, 16 for the independent test set and the stress tests) |
| `images.ids` | image identifiers (FFHQ image numbers, ILSVRC2012 validation numbers) |
| `images.rows` | rows of the prepared image array |
| `images.files` | ImageNet only: validation file names |
| `configs[].name`, `configs[].family` | configuration name and operator family |
| `configs[].group` | stress tests only: group of the configuration (table below) |
| `configs[].cfg` | operator configuration (input of `gcpt.operators.load_task` or `gcpt.benchmark.build_manifest`) |

Operator configurations. `kind: linear` with `operator.type: gaussian` (`size`, `std`) or `motion` (`size`, `intensity`, `seed` of the kernel generator). `kind: sr` with the bicubic Resizer at `operator.scale`. `kind: noisy_mask_iid` with `family: inpaint_random` (`missing_frac` range) or `inpaint_box` (`side` range), drawn per image from `mask_seed`. Every configuration has its own `sigma_y`.

Configuration names encode the parameters, for example `motion_m31i035_s870000010_sy0.0523` is a 31 x 31 motion kernel with intensity 0.35 from generator seed 870000010 at sigma_y = 0.0523, and `random_m30-34_sy0.0586` draws the missing fraction of each image from [0.30, 0.34].

Stress groups, in the order of the paper's stress table:

| Group | Row of the stress table | Configurations |
|---|---|---|
| `weak_freq_motion` | Weak-freq. motion | 14 new motion kernels with weakly measured low frequencies, selected from 1000 candidates by their measurement response only |
| `motion_s353` | Motion s353 | the motion kernel s353 of the main paper's ablation table at sigma_y 0.02 and 0.15 |
| `random95` | Random 95% | random masks with 95% missing pixels, sigma_y 0.05 |
| `box192` | Box 192 | 192 x 192 box masks, sigma_y 0.05 |
| `gauss91` | Gauss. 91 | 91 x 91 Gaussian blur with standard deviation 7, 8 and 10, sigma_y 0.05 |
| `sr16` | SR x16 | x16 super-resolution at sigma_y 0.01 and 0.05 |

## Output fields

Per-image records of `scripts/evaluate.py` (`per_image`):

| Field | Meaning |
|---|---|
| `image_id` | image identifier from the specification |
| `psnr` | PSNR in dB on [0, 1] |
| `ssim` | SSIM (scikit-image, Gaussian window, sigma 1.5) on [0, 1] |
| `lpips` | LPIPS (AlexNet, lpips 0.1.4) on [-1, 1] |
| `finite` | 1 if the restoration has only finite values |

Each output file also holds `config`, `family`, `task`, `nfe`, `seed`, `batch`, `calls_per_batch`, `sec_per_image`, the checkpoint metadata (`method`, `domain`, `exposure_kimg`) and `summary` (means over the images).

Training records. `operators.jsonl` has one record per optimizer step with `step`, `family`, `sigma_y` and the family parameters (`kseed`, `size`, `intensity` for motion, `std` for Gaussian blur, `scale` for super-resolution, mask statistics for inpainting). `log.jsonl` has periodic `train` records with the regression loss (`main`, `main/<family>`), for the method also the mode NLL (`e_nll/<family>`) and mode errors (`e_res2/<family>` for the head, `e_Fres2/<family>` for the backbone), gradient norms, learning-rate factor, EMA beta and loss scale.

## Training-free baselines

The baselines of the paper's main table were run with the official code at the commits below through wrappers that are not part of this repository, with the same operators and pretrained priors as the post-trained models. Settings were fixed before the benchmark evaluation.

| Method | NFE | Setting | Code |
|---|---|---|---|
| DDRM | 20 | exact operator SVD, eta = 0.85, eta_b = 1 | [bahjat-kawar/ddrm](https://github.com/bahjat-kawar/ddrm) `32b6b3c` |
| DiffPIR | 20 | zeta = 1, lambda = (7, 7, 6, 0.1, 50) on FFHQ and (7, 20, 7, 7, 50) on ImageNet for motion, Gaussian, super-resolution, random and box | [yuanzhi-zhu/DiffPIR](https://github.com/yuanzhi-zhu/DiffPIR) `2a98981` |
| FAST-DIPS | 50 or 75 | blur (T, K, S) = (50, 3, 2), super-resolution and masks (75, 3, 1), rho = 200, epsilon = 0.05 | [ququlza/FAST-DIPS](https://github.com/ququlza/FAST-DIPS) `a9758b3` |
| DAPS | 100 | 50 annealing levels with 2 ODE steps each, the released task-specific MCMC settings | [DAPS](https://github.com/zhangbingliang2019/DAPS) `1e31958` |
| PiGDM | 100 | noisy-measurement guidance, exact operator SVD, eta = 1 | own implementation of Song et al. (2023), noiseless limit checked against [NVlabs/RED-diff](https://github.com/NVlabs/RED-diff) `algos/pgdm.py` at `66482f2` |
| DPS | 1000 | DDPM with guidance scale zeta = 0.3 for blur and super-resolution and 0.5 for masks | [DPS2022/diffusion-posterior-sampling](https://github.com/DPS2022/diffusion-posterior-sampling) `effbde7` |

DiffPIR, DDRM and PiGDM use the exact thin SVD of the Resizer for super-resolution.

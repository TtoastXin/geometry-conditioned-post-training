"""EPS fine-tuning (the baseline) on a single GPU.

The model is the pretrained prior with the scalar EPS interface and the covariance-diagonal input, trained with the
EPS regression loss sigma_t^-2 ||x0_hat - x0||^2 / d on the five-family operator stream. Global batch 64 in --accum
micro-batches, Adam with lr 1e-4 and linear warm-up, EMA with half-life --ema-kimg, fp16 autocast with float32 linear
layers and output head.

A run writes eval_n<images>.pt at the milestones, resume.pt, log.jsonl, operators.jsonl and run_meta.json to --out.
Rerunning the same command resumes the run.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from .geometry import Geometry
from .models.backbone import autocast, build_backbone, fp32_linears, set_attention_checkpoint, set_fp32_head
from .models.geometry_branch import GeometryDenoiser
from .operators import FAMILIES_M2, OperatorSampler
from .schedule import VPSchedule
from .training import Prefetcher, ema_beta, environment, step_noise, to_float, training_images, write_json

N_BINS = 12
EXTENDABLE = ("time_limit_min", "kimg", "milestones_kimg", "out", "log_every")


def parse(argv=None):
    ap = argparse.ArgumentParser(description="EPS fine-tuning (baseline)")
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--source", choices=["ffhq", "in"], required=True, help="training images: FFHQ or ImageNet")
    ap.add_argument("--prior", required=True, help="pretrained prior (ffhq_10m.pt / 256x256_diffusion_uncond.pt)")
    ap.add_argument("--data", required=True, help="uint8 training image array of the source")
    ap.add_argument("--init-seed", type=int, default=0, help="seed of the new parameters' initialisation")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--accum", type=int, default=None, help="micro-batches per step (default 2 FFHQ, 4 ImageNet)")
    ap.add_argument("--kimg", type=float, required=True, help="training images (thousands) at which the run stops")
    ap.add_argument("--seed", type=int, default=0, help="seed of the tuple and operator streams")
    ap.add_argument("--warmup-kimg", type=float, default=200.0)
    ap.add_argument("--ema-kimg", type=float, default=500.0)
    ap.add_argument("--ema-rampup", type=float, default=0.05)
    ap.add_argument("--milestones-kimg", default="100,250,500,1000,1500,2000,3000")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--resume-every-min", type=float, default=30.0)
    ap.add_argument("--time-limit-min", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="stop (no checkpoint) after this many steps (tests)")
    ap.add_argument("--kernel-workers", type=int, default=1)
    ap.add_argument("--kernel-depth", type=int, default=4)
    a = ap.parse_args(argv)
    if a.accum is None:
        a.accum = 2 if a.source == "ffhq" else 4
    return a


def build(a, dev):
    sched = VPSchedule()

    def make():
        return GeometryDenoiser(build_backbone(a.prior, sched), with_branch=False, init_seed=a.init_seed)
    model, ema = make().to(dev), make().to(dev)
    ema.load_state_dict(model.state_dict())
    ema.eval().requires_grad_(False)
    return model, ema, sched


def main(argv=None):
    a = parse(argv)
    assert "WORLD_SIZE" not in os.environ or int(os.environ["WORLD_SIZE"]) == 1, "single GPU only"
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.preferred_blas_library("cublas")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "PREEMPTED").unlink(missing_ok=True)
    assert a.batch % a.accum == 0
    mb = a.batch // a.accum
    sampler = OperatorSampler("m2", a.seed, a.batch, dev, depth=a.kernel_depth, workers=a.kernel_workers)
    fams = list(FAMILIES_M2)
    model, ema, sched = build(a, dev)
    set_attention_checkpoint(model, False)
    set_fp32_head(model.unet)
    fp32_linears(model)
    params = [p for p in model.parameters() if p.requires_grad]
    branch_ids = {id(p) for n, p in model.named_parameters() if not n.startswith("unet.")}
    groups = [dict(params=[p for p in params if id(p) not in branch_ids], base_lr=a.lr)]
    if branch_ids:
        groups.append(dict(params=[p for p in params if id(p) in branch_ids], base_lr=a.lr))
    opt = torch.optim.Adam(groups, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    train = training_images(a.source, a.data)
    total_steps = int(math.ceil(a.kimg * 1000 / a.batch))
    milestones = sorted({int(round(float(m) * 1000)) for m in a.milestones_kimg.split(",") if m.strip()})
    fam_idx = {f: i for i, f in enumerate(fams)}
    step, gpu_seconds = 0, 0.0
    fam_images = {f: 0 for f in fams}
    resume = out / "resume.pt"
    if resume.exists():
        st = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        for pg, g0 in zip(opt.param_groups, groups):
            pg["base_lr"] = g0["base_lr"]
        scaler.load_state_dict(st["scaler"])
        step, gpu_seconds, fam_images = st["step"], st["gpu_seconds"], dict(st["fam_images"])
        torch.set_rng_state(st["rng_cpu"].cpu())
        torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        cur = {k: v for k, v in vars(a).items() if k not in EXTENDABLE}
        assert all(st["args"].get(k) == v for k, v in cur.items()), "resume with different args"
    else:
        write_json(out / "run_meta.json", dict(
            method="eps_ft", args=vars(a), operator=sampler.describe(), model=model.describe(),
            n_params=sum(p.numel() for p in params), total_steps=total_steps, env=environment()))
    log = open(out / "log.jsonl", "a")
    oplog = open(out / "operators.jsonl", "a")

    def emit(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    if step > 0:
        emit(dict(type="resume", step=step, nimg=step * a.batch, slurm_job_id=os.environ.get("SLURM_JOB_ID")))

    def save_resume(final_step):
        oplog.flush()
        tmp = out / "resume.pt.tmp"
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                        scaler=scaler.state_dict(), step=final_step, gpu_seconds=gpu_seconds,
                        fam_images=dict(fam_images), rng_cpu=torch.get_rng_state(),
                        rng_cuda=torch.cuda.get_rng_state(),
                        args={k: v for k, v in vars(a).items() if k != "time_limit_min"}), tmp)
        os.replace(tmp, resume)

    def save_eval(final_step):
        nimg = final_step * a.batch
        path = out / f"eval_n{nimg:010d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(raw=model.state_dict(), ema=ema.state_dict(), step=final_step, nimg=nimg, method="eps_ft",
                        model=model.describe(), operator="m2", fam_images=dict(fam_images), args=vars(a),
                        gpu_seconds=gpu_seconds, kind="milestone"), tmp)
        os.replace(tmp, path)

    pre = Prefetcher(train, a.seed, a.batch, slice(0, a.batch))
    model.train()
    wall0 = last_resume = time.time()
    acc = {k: torch.zeros(len(fams), dtype=torch.float64, device=dev) for k in ("main", "n")}
    bins = {k: torch.zeros(N_BINS, dtype=torch.float64, device=dev) for k in ("main", "n")}
    gn = dict(trunk=0.0, n=0)
    steps_proc, exit_code, bad_run = 0, 0, 0
    lsmin, lsmax = math.log(sched.sigma_min), math.log(sched.sigma_max)
    while step < total_steps:
        torch.cuda.synchronize()
        t_step = time.time()
        gstep = step
        ind, u8 = pre.get(gstep)
        op = sampler.get(gstep)
        fe_all = op.fe.rows(slice(0, a.batch))
        msh = op.fe.meas_shape((1, 3, 256, 256))[1:]
        x0_all = to_float(u8, dev)
        flip = ind.flip.to(dev).view(-1, 1, 1, 1)
        x0_all = torch.where(flip, x0_all.flip(-1), x0_all)
        eps_all, eta_all = step_noise(a.seed, gstep, a.batch, msh, dev)
        t_all = ind.t.to(dev)
        sig_all = sched.sigma_of_t(t_all).double()
        nimg_after = (step + 1) * a.batch
        lr = a.lr * min(1.0, nimg_after / max(a.warmup_kimg * 1000, 1e-8))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr / a.lr
        opt.zero_grad(set_to_none=True)
        parts = []
        for k in range(a.accum):
            ms = slice(k * mb, (k + 1) * mb)
            x0, sig = x0_all[ms], sig_all[ms]
            fe = fe_all.rows(ms)
            geo = Geometry(fe, op.family)
            z = x0 + sig.view(-1, 1, 1, 1).float() * eps_all[ms]
            y = fe.simulate(x0, eta_all[ms])
            q, side = fe.inputs(z, y, sig)
            with autocast("fp16"):
                xh = model(q.float(), sig, side.float(), geo=geo)
            e = xh.float() - x0
            main_k = sig.float() ** -2 * e.pow(2).mean(dim=(1, 2, 3))
            scaler.scale(main_k.mean() / a.accum).backward()
            parts.append((main_k.detach(), sig))
        scaler.unscale_(opt)
        g_trunk = torch.nn.utils.clip_grad_norm_(groups[0]["params"], float("inf"))
        main = torch.cat([p[0] for p in parts])
        loss = main.mean()
        bad_run = bad_run + 1 if not torch.isfinite(loss).item() else 0
        if bad_run >= 100:
            emit(dict(type="error", step=step, msg="non-finite loss", consecutive=bad_run))
            exit_code = 4
            break
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            beta_ema = ema_beta(a.batch, nimg_after, a.ema_kimg, a.ema_rampup)
            for pe, pn in zip(ema.parameters(), model.parameters()):
                pe.copy_(pn.detach().lerp(pe, beta_ema))
            for be, bn in zip(ema.buffers(), model.buffers()):
                be.copy_(bn)
        torch.cuda.synchronize()
        dt = time.time() - t_step
        gpu_seconds += dt
        oplog.write(json.dumps(dict(op.record, local_step=step)) + "\n")
        fam_images[op.family] += a.batch
        step += 1
        steps_proc += 1
        fi = fam_idx[op.family]
        acc["main"][fi] += main.double().sum()
        acc["n"][fi] += main.numel()
        sig = torch.cat([p[1] for p in parts])
        lb = ((torch.log(sig) - lsmin) / (lsmax - lsmin) * N_BINS).long().clamp(0, N_BINS - 1)
        bins["main"].index_add_(0, lb, main.double())
        bins["n"].index_add_(0, lb, torch.ones_like(main.double()))
        gn["trunk"] += float(g_trunk)
        gn["n"] += 1
        if step % a.log_every == 0:
            n = acc["n"].clamp_min(1)
            bn = bins["n"].clamp_min(1)
            emit(dict(type="train", step=step, nimg=step * a.batch, gstep=gstep,
                      loss=float(acc["main"].sum() / acc["n"].sum()), main=float(acc["main"].sum() / acc["n"].sum()),
                      fam_main={f: float(acc["main"][i] / n[i]) if acc["n"][i] > 0 else None for f, i in fam_idx.items()},
                      bin_main=(bins["main"] / bn).tolist(), bin_n=bins["n"].tolist(), grad_trunk=gn["trunk"] / gn["n"],
                      lr=lr, ema_beta=beta_ema, gpu_seconds=gpu_seconds, sec_per_step=dt,
                      loss_scale=scaler.get_scale(), max_mem_gb=torch.cuda.max_memory_allocated(dev) / 2 ** 30,
                      fam_images=dict(fam_images)))
            for d in (acc, bins):
                for v in d.values():
                    v.zero_()
            gn = dict(trunk=0.0, n=0)
        nimg = step * a.batch
        if any((step - 1) * a.batch < m <= nimg for m in milestones):
            save_eval(step)
        now = time.time()
        stop = a.time_limit_min is not None and (now - wall0) / 60 > a.time_limit_min
        if a.max_steps is not None and steps_proc >= a.max_steps:
            break
        if step < total_steps and (stop or (now - last_resume) / 60 > a.resume_every_min):
            save_resume(step)
            last_resume = time.time()
        if stop and step < total_steps:
            emit(dict(type="preempt", step=step, nimg=step * a.batch))
            (out / "PREEMPTED").write_text(f"{step}\n")
            exit_code = 3
            break
    if exit_code == 0 and step >= total_steps:
        save_eval(step)
        save_resume(step)
        emit(dict(type="done", step=step, nimg=step * a.batch, gpu_seconds=gpu_seconds))
        (out / "DONE").write_text(f"{step * a.batch}\n")
    oplog.flush()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())

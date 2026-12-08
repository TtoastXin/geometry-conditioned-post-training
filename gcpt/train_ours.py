"""Geometry-conditioned post-training on a single GPU.

The model is the pretrained prior with the covariance-diagonal input, the geometry branch and the mode head
(gcpt.models.fused). The loss is the EPS regression sigma_t^-2 ||F_E - x0||^2 / d plus, for the families with modes,
the NLL of the mode head. The head has its own Adam group (--head-lr) and its gradient norm is clipped at HEAD_CLIP.
Everything else follows EPS fine-tuning (gcpt.train_eps_ft).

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

from .geometry import Geometry, centered_reference
from .models.backbone import autocast, build_backbone, fp32_linears, set_attention_checkpoint, set_fp32_head
from .models.fused import ModeFusedModel, feat_channels
from .models.geometry_branch import GAMMA_DIAG_CH, GeometryDenoiser
from .models.mode_head import nll
from .operators import OperatorSampler
from .schedule import VPSchedule
from .training import (Prefetcher, Stats, ema_beta, environment, gnorm, step_noise, to_float, training_images,
                       write_json)

HEAD_CLIP = 5.0                       # gradient-norm clip of the mode head (NLL outliers diverge without it)
EXTENDABLE = ("time_limit_min", "kimg", "milestones_kimg", "out", "log_every")


def parse(argv=None):
    ap = argparse.ArgumentParser(description="geometry-conditioned post-training")
    ap.add_argument("--out", required=True, help="run directory")
    ap.add_argument("--source", choices=["ffhq", "in"], required=True, help="training images: FFHQ or ImageNet")
    ap.add_argument("--prior", required=True, help="pretrained prior (ffhq_10m.pt / 256x256_diffusion_uncond.pt)")
    ap.add_argument("--data", required=True, help="uint8 training image array of the source")
    ap.add_argument("--reference", required=True,
                    help="centred reference cache (.pt); computed from --data when the file does not exist")
    ap.add_argument("--init-seed", type=int, default=0, help="seed of the geometry branch initialisation")
    ap.add_argument("--head-seed", type=int, default=0, help="seed of the mode head initialisation")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--accum", type=int, default=None, help="micro-batches per step (default 2 FFHQ, 4 ImageNet)")
    ap.add_argument("--kimg", type=float, required=True, help="training images (thousands) at which the run stops")
    ap.add_argument("--seed", type=int, default=0, help="seed of the tuple and operator streams")
    ap.add_argument("--warmup-kimg", type=float, default=200.0)
    ap.add_argument("--head-warmup-kimg", type=float, default=None, help="warm-up of the head group (default --warmup-kimg)")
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
        return GeometryDenoiser(build_backbone(a.prior, sched), with_branch=True, init_seed=a.init_seed)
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
    model, ema, sched = build(a, dev)
    set_attention_checkpoint(model, False)
    set_fp32_head(model.unet)
    fp32_linears(model)
    fch = feat_channels(model)
    params = [p for p in model.parameters() if p.requires_grad]
    branch_ids = {id(p) for n, p in model.named_parameters() if not n.startswith("unet.")}
    groups = [dict(params=[p for p in params if id(p) not in branch_ids], base_lr=a.lr)]
    if branch_ids:
        groups.append(dict(params=[p for p in params if id(p) in branch_ids], base_lr=a.lr))
    opt = torch.optim.Adam(groups, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    conv0 = model.unet.input_blocks[0][0]
    n_in0 = conv0.in_channels - GAMMA_DIAG_CH            # image + side channels; the last columns are diag(Gamma)
    ref = centered_reference(dev, path=a.reference, data=a.data, source=a.source)
    P = ref["P"].double()
    train = training_images(a.source, a.data)
    total_steps = int(math.ceil(a.kimg * 1000 / a.batch))
    milestones = sorted({int(round(float(m) * 1000)) for m in a.milestones_kimg.split(",") if m.strip()})
    head_warm = (a.head_warmup_kimg if a.head_warmup_kimg is not None else a.warmup_kimg) * 1000
    resume = out / "resume.pt"
    if resume.exists():
        st = torch.load(resume, map_location=dev, weights_only=False)
        cur = {k: v for k, v in vars(a).items() if k not in EXTENDABLE}
        assert all(st["args"].get(k) == v for k, v in cur.items()), "resume with different args"
        scaler.load_state_dict(st["scaler"])
        step, gpu_seconds, fam_images = st["step"], st["gpu_seconds"], dict(st["fam_images"])
        torch.set_rng_state(st["rng_cpu"].cpu())
        torch.cuda.set_rng_state(st["rng_cuda"].cpu())
    else:
        step, gpu_seconds, fam_images = 0, 0.0, {}
        write_json(out / "run_meta.json", dict(method="ours", args=vars(a), feat_ch=fch, operator=sampler.describe(),
                                               env=environment()))
    model, ema = ModeFusedModel(model, P, head_seed=a.head_seed).to(dev), ModeFusedModel(ema, P, head_seed=a.head_seed).to(dev)
    ema.head.load_state_dict(model.head.state_dict())
    ema.requires_grad_(False)
    opt.add_param_group(dict(params=list(model.head.parameters()), lr=a.head_lr, base_lr=a.head_lr, head=True))
    if resume.exists():
        st = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"])
        ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"])
        del st
    model.train()
    log = open(out / "log.jsonl", "a")
    oplog = open(out / "operators.jsonl", "a")

    def emit(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    if step > 0:
        emit(dict(type="resume", step=step, slurm_job_id=os.environ.get("SLURM_JOB_ID")))

    def save_resume(s):
        oplog.flush()
        tmp = out / "resume.pt.tmp"
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                        step=s, gpu_seconds=gpu_seconds, fam_images=dict(fam_images),
                        rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(),
                        args={k: v for k, v in vars(a).items() if k != "time_limit_min"}), tmp)
        os.replace(tmp, resume)

    def save_eval(s):
        nimg = s * a.batch
        path = out / f"eval_n{nimg:010d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(dict(raw=model.state_dict(), ema=ema.state_dict(), step=s, nimg=nimg, method="ours",
                        model=model.describe(), operator="m2", fam_images=dict(fam_images), args=vars(a), feat_ch=fch,
                        gpu_seconds=gpu_seconds, kind="milestone"), tmp)
        os.replace(tmp, path)

    pre = Prefetcher(train, a.seed, a.batch, slice(0, a.batch))
    wall0 = last_resume = time.time()
    stats = Stats()
    steps_proc, exit_code, bad_run = 0, 0, 0
    trunk = groups[0]["params"]
    branch_params = groups[1]["params"] if len(groups) > 1 else []
    while step < total_steps:
        torch.cuda.synchronize()
        t_step = time.time()
        gstep = step
        ind, u8 = pre.get(gstep)
        op = sampler.get(gstep)
        fam = op.family
        fe_all = op.fe.rows(slice(0, a.batch))
        msh = op.fe.meas_shape((1, 3, 256, 256))[1:]
        x0_all = to_float(u8, dev)
        flip = ind.flip.to(dev).view(-1, 1, 1, 1)
        x0_all = torch.where(flip, x0_all.flip(-1), x0_all)
        eps_all, eta_all = step_noise(a.seed, gstep, a.batch, msh, dev)
        t_all = ind.t.to(dev)
        sig_all = sched.sigma_of_t(t_all).double()
        nimg_after = (step + 1) * a.batch
        lr_fac = min(1.0, nimg_after / max(a.warmup_kimg * 1000, 1e-8))
        for pg in opt.param_groups:
            f = min(1.0, nimg_after / max(head_warm, 1e-8)) if pg.get("head") else lr_fac
            pg["lr"] = pg["base_lr"] * f
        opt.zero_grad(set_to_none=True)
        main_parts = []
        for k in range(a.accum):
            ms = slice(k * mb, (k + 1) * mb)
            x0, sig = x0_all[ms], sig_all[ms]
            fe = fe_all.rows(ms)
            geo = Geometry(fe, fam)
            z = x0 + sig.view(-1, 1, 1, 1).float() * eps_all[ms]
            y = fe.simulate(x0, eta_all[ms])
            q, side = fe.inputs(z, y, sig)
            with autocast("fp16"):
                xh = model(q.float(), sig, side.float(), geo=geo)
            e_nll = None
            if model.last is not None:
                md_e, m_e = model.last
                with torch.no_grad():
                    tgt_e = md_e.proj_img(x0)
                    stats.addv(f"e_res2/{fam}", (tgt_e - m_e).pow(2))
                    stats.addv(f"e_Fres2/{fam}", (tgt_e - model.last_uF).pow(2))
                e_nll = nll(model.last_m, model.last_lv, tgt_e).mean()
                stats.addv(f"e_nll/{fam}", e_nll.detach().view(1))
            e = xh.float() - x0
            main_k = sig.float() ** -2 * e.pow(2).mean(dim=(1, 2, 3))
            loss = main_k.mean()
            if e_nll is not None:
                loss = loss + e_nll.float()
            stats.addv("main", main_k.detach())
            stats.addv(f"main/{fam}", main_k.detach())
            main_parts.append(main_k.detach())
            if loss.requires_grad:
                scaler.scale(loss / a.accum).backward()
            del e, main_k, loss, xh
        main_all = torch.cat(main_parts)
        bad_run = bad_run + 1 if not torch.isfinite(main_all).all().item() else 0
        if bad_run >= 100:
            emit(dict(type="error", step=step, msg="non-finite loss", consecutive=bad_run))
            exit_code = 4
            break
        scaler.unscale_(opt)
        gw = conv0.weight.grad
        for kname, val in (("grad_trunk", gnorm([p.grad for p in trunk])),
                           ("grad_branch", gnorm([p.grad for p in branch_params])),
                           ("grad_gamma_diag", gnorm([gw[:, n_in0:]]) if gw is not None else 0.0),
                           ("grad_conv0_img", gnorm([gw[:, :n_in0]]) if gw is not None else 0.0)):
            if math.isfinite(val):                       # skipped (overflow) steps are not averaged in
                stats.add(kname, val)
        gh = float(torch.nn.utils.clip_grad_norm_(model.head.parameters(), HEAD_CLIP))
        if math.isfinite(gh):
            stats.add("grad_head", gh)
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
        fam_images[fam] = fam_images.get(fam, 0) + a.batch
        step += 1
        steps_proc += 1
        if step % a.log_every == 0:
            rec = stats.out()
            emit(dict(type="train", step=step, nimg=step * a.batch, gstep=gstep, gpu_seconds=gpu_seconds,
                      sec_per_step=dt, lr_fac=lr_fac, ema_beta=beta_ema, loss_scale=scaler.get_scale(),
                      max_mem_gb=torch.cuda.max_memory_allocated(dev) / 2 ** 30, fam_images=dict(fam_images), **rec))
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
            emit(dict(type="preempt", step=step))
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

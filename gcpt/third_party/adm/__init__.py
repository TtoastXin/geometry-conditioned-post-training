"""ADM UNet (openai/guided-diffusion) construction for the FFHQ-256 and ImageNet-256 unconditional checkpoints
(the architecture is recognised from the weights)."""
import torch

from .unet import UNetModel

# Architecture of `ffhq_10m.pt` (FFHQ-256 model distributed with DPS), as in the DPS / DAPS configs.
FFHQ256_UNET = dict(
    image_size=256,
    model_channels=128,
    num_res_blocks=1,
    channel_mult=(1, 1, 2, 2, 4, 4),
    attention_resolutions=(256 // 16,),
    num_heads=4,
    num_head_channels=64,
    num_heads_upsample=-1,
    use_scale_shift_norm=True,
    dropout=0.0,
    resblock_updown=True,
    use_fp16=False,
    use_new_attention_order=False,
)


# Architecture of guided-diffusion `256x256_diffusion_uncond.pt` (ImageNet-256, unconditional; DAPS / DiffPIR /
# FAST-DIPS `imagenet256ddpm`): num_channels 256, num_res_blocks 2, attention at 32,16,8, learn_sigma, no classes.
IMAGENET256_UNET = dict(
    image_size=256,
    model_channels=256,
    num_res_blocks=2,
    channel_mult=(1, 1, 2, 2, 4, 4),
    attention_resolutions=(256 // 32, 256 // 16, 256 // 8),
    num_heads=4,
    num_head_channels=64,
    num_heads_upsample=-1,
    use_scale_shift_norm=True,
    dropout=0.0,
    resblock_updown=True,
    use_fp16=False,
    use_new_attention_order=False,
)
ARCHS = {128: FFHQ256_UNET, 256: IMAGENET256_UNET}     # keyed by the first conv's output channels


def load_adm_unet(ckpt_path, map_location="cpu"):
    """Build the 3-channel pretrained UNet matching the checkpoint (FFHQ-256 or ImageNet-256) and load it strictly."""
    state = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    arch = ARCHS[int(state["input_blocks.0.0.weight"].shape[0])]
    model = UNetModel(in_channels=3, out_channels=6, **arch)
    model.load_state_dict(state, strict=True)
    return model

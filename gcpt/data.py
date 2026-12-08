"""Image splits and deterministic random streams (training tuples, operators, noise) keyed by (seed, step, stream)."""
import numpy as np
import torch

SPLITS = {
    "adaptation": (0, 60000),        # FFHQ images used for post-training (official FFHQ image numbers)
}


def split_ids(name):
    a, b = SPLITS[name]
    return np.arange(a, b)


def stream_generator(seed, step, stream, device="cpu"):
    """Deterministic generator for (seed, step, stream)."""
    g = torch.Generator(device=device)
    g.manual_seed((int(seed) * 1_000_003 + int(step)) * 16 + int(stream))
    return g


def center_crop_arr(pil_image, image_size=256):
    """guided-diffusion center_crop_arr: PIL BOX halving while the short side >= 2 image_size, BICUBIC resize of the
    short side to image_size, centre crop (uint8 HWC)."""
    from PIL import Image
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    cy = (arr.shape[0] - image_size) // 2
    cx = (arr.shape[1] - image_size) // 2
    return arr[cy:cy + image_size, cx:cx + image_size]

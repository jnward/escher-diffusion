"""Escher-style tileable image generator using diffusion models."""

import sys
import os
from dataclasses import dataclass
from typing import Callable

import math
import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm

# Load HF token from .env if present
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
    for line in open(_env_path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v)


# ============================================================
# Arrangement system
# ============================================================

@dataclass
class Arrangement:
    name: str
    prompt: str
    forward: Callable[[torch.Tensor], torch.Tensor]
    inverse: Callable[[torch.Tensor], torch.Tensor]


def identity(x: torch.Tensor) -> torch.Tensor:
    return x


def roll_half(x: torch.Tensor) -> torch.Tensor:
    H, W = x.shape[-2:]
    return torch.roll(x, shifts=(H // 2, W // 2), dims=(-2, -1))


def build_arrangements(pattern: str, prompt: str, prompt2: str | None) -> list[Arrangement]:
    p2 = prompt2 or prompt
    if pattern == "square":
        return [
            Arrangement("identity", prompt, identity, identity),
            Arrangement("roll_half", p2, roll_half, roll_half),
        ]
    elif pattern == "square_rot":
        # Build the actual 2x2 pinwheel tiling and crop the center.
        # This shows what the junction of 4 rotated tiles looks like.
        # [  0°  ][ 90° ]
        # [ 270° ][ 180°]
        # Crop center (H×W) from this (2H×2W) composite.
        _inv_cache = {}

        def fwd(x):
            r0 = x
            r1 = torch.rot90(x, k=1, dims=(-2, -1))
            r2 = torch.rot90(x, k=2, dims=(-2, -1))
            r3 = torch.rot90(x, k=3, dims=(-2, -1))
            top = torch.cat([r0, r1], dim=-1)
            bot = torch.cat([r3, r2], dim=-1)
            pw = torch.cat([top, bot], dim=-2)
            H, W = x.shape[-2:]
            return pw[..., H // 2 : H // 2 + H, W // 2 : W // 2 + W]

        def inv(x):
            H, W = x.shape[-2:]
            key = (H, W, x.device)
            if key not in _inv_cache:
                dummy = torch.arange(H * W, device=x.device).reshape(1, 1, H, W).float()
                fwd_map = fwd(dummy).reshape(-1).long()
                _inv_cache[key] = torch.argsort(fwd_map)
            inv_map = _inv_cache[key]
            B, C = x.shape[:2]
            return x.reshape(B, C, -1)[:, :, inv_map].reshape(B, C, H, W)

        return [
            Arrangement("identity", prompt, identity, identity),
            Arrangement("pinwheel", p2, fwd, inv),
        ]
    elif pattern == "hex":
        # Hex composite: build actual hex tiling, crop at a vertex where 3 hexes meet.
        # Uses pointy-top hexagons inscribed in the image rectangle.
        _hex_cache = {}

        def _get_hex_maps(H, W, device):
            key = (H, W, device)
            if key in _hex_cache:
                return _hex_cache[key]

            s = H / 2.0  # hex size (center to vertex)
            hex_w = math.sqrt(3) * s
            row_dy = 1.5 * s

            # Shifted crop: centered on the top vertex of the center hex
            # Top vertex at (W/2, 0) in image coords → crop covers y ∈ [-H/2, H/2]
            wy = torch.arange(H, device=device).float().unsqueeze(1).expand(H, W) - H / 2.0
            wx = torch.arange(W, device=device).float().unsqueeze(0).expand(H, W)

            # Generate hex centers (3 rings around center hex)
            cxs, cys = [], []
            for row in range(-3, 4):
                for col in range(-3, 4):
                    offset = hex_w / 2 if row % 2 != 0 else 0
                    cxs.append(W / 2.0 + col * hex_w + offset)
                    cys.append(H / 2.0 + row * row_dy)
            cx = torch.tensor(cxs, device=device)
            cy = torch.tensor(cys, device=device)

            # Find nearest hex center for each pixel
            dx = wx.unsqueeze(0) - cx[:, None, None]
            dy = wy.unsqueeze(0) - cy[:, None, None]
            dist = dx ** 2 + dy ** 2
            nearest_idx = dist.argmin(dim=0)
            nearest_cx = cx[nearest_idx]
            nearest_cy = cy[nearest_idx]

            # Source pixel in original image (wrap around)
            fwd_r = ((wy - nearest_cy + H / 2.0).round().long()) % H
            fwd_c = ((wx - nearest_cx + W / 2.0).round().long()) % W

            # Precompute inverse: scatter count for averaging
            flat_fwd = (fwd_r * W + fwd_c).reshape(-1)
            count = torch.zeros(H * W, device=device)
            count.scatter_add_(0, flat_fwd, torch.ones(H * W, device=device))
            count = count.reshape(H, W).clamp(min=1)

            _hex_cache[key] = (fwd_r, fwd_c, flat_fwd, count)
            return _hex_cache[key]

        def hex_fwd(x):
            H, W = x.shape[-2:]
            fwd_r, fwd_c, _, _ = _get_hex_maps(H, W, x.device)
            return x[..., fwd_r, fwd_c]

        def hex_inv(x):
            B, C, H, W = x.shape
            _, _, flat_fwd, count = _get_hex_maps(H, W, x.device)
            flat_x = x.reshape(B, C, -1)
            flat_result = torch.zeros_like(flat_x)
            flat_idx = flat_fwd.reshape(1, 1, -1).expand(B, C, -1)
            flat_result.scatter_add_(2, flat_idx, flat_x)
            return flat_result.reshape(B, C, H, W) / count[None, None, :, :]

        return [
            Arrangement("identity", prompt, identity, identity),
            Arrangement("hex_composite", p2, hex_fwd, hex_inv),
        ]
    elif pattern == "none":
        return [Arrangement("identity", prompt, identity, identity)]
    else:
        raise ValueError(f"Unknown pattern: {pattern}")


# ============================================================
# Model detection
# ============================================================

def is_flux(pipe) -> bool:
    return "Flux" in type(pipe).__name__


# ============================================================
# Prompt encoding (model-specific)
# ============================================================

def encode_prompt_sd3(pipe, prompt: str, negative_prompt: str, device: torch.device) -> dict:
    pe, npe, ppe, nppe = pipe.encode_prompt(
        prompt=prompt, prompt_2=prompt, prompt_3=prompt,
        negative_prompt=negative_prompt, device=device, num_images_per_prompt=1,
    )
    return {"cond": pe, "uncond": npe, "pooled_cond": ppe, "pooled_uncond": nppe}


def encode_prompt_flux(pipe, prompt: str, negative_prompt: str, device: torch.device) -> dict:
    pe, ppe, tid = pipe.encode_prompt(
        prompt=prompt, prompt_2=prompt, device=device, num_images_per_prompt=1,
    )
    result = {"cond": pe, "pooled_cond": ppe, "text_ids": tid}
    if negative_prompt:
        npe, nppe, ntid = pipe.encode_prompt(
            prompt=negative_prompt, prompt_2=negative_prompt,
            device=device, num_images_per_prompt=1,
        )
        result["uncond"] = npe
        result["pooled_uncond"] = nppe
    return result


# ============================================================
# Escher denoising loop
# ============================================================

@torch.inference_mode()
def escher_generate(pipe, arrangements: list[Arrangement], gen_config: dict) -> list[Image.Image]:
    device = pipe._execution_device
    dtype = next(pipe.transformer.parameters()).dtype
    flux = is_flux(pipe)

    height = gen_config["height"]
    width = gen_config["width"]
    num_steps = gen_config["steps"]
    guidance_scale = gen_config["guidance_scale"]

    seeds = gen_config.get("seeds")
    if seeds is None:
        seeds = [gen_config.get("seed", 42)]
    B = len(seeds)
    N = len(arrangements)

    # Encode prompts
    print("Encoding prompts...")
    negative_prompt = gen_config.get("negative_prompt", "")
    encode_fn = encode_prompt_flux if flux else encode_prompt_sd3
    prompt_data = [encode_fn(pipe, arr.prompt, negative_prompt, device) for arr in arrangements]
    use_cfg = not flux or bool(negative_prompt)  # Flux uses guidance embed unless negative prompt

    # Initialize latents
    # Flux packs 2x2 patches: transformer.in_channels is post-pack (64), latent is //4 (16)
    num_channels = pipe.transformer.config.in_channels // 4 if flux else pipe.transformer.config.in_channels
    vae_scale = pipe.vae_scale_factor
    latent_h, latent_w = height // vae_scale, width // vae_scale
    latents = torch.cat([
        torch.randn((1, num_channels, latent_h, latent_w),
                     generator=torch.Generator(device=device).manual_seed(s),
                     device=device, dtype=dtype)
        for s in seeds
    ], dim=0)  # (B, C, H, W)

    # Set up scheduler
    if flux:
        # Flux: custom sigma schedule with dynamic shift
        sigmas = np.linspace(1.0, 1.0 / num_steps, num_steps)
        image_seq_len = (latent_h // 2) * (latent_w // 2)
        sc = pipe.scheduler.config
        m = (sc.max_shift - sc.base_shift) / (sc.max_image_seq_len - sc.base_image_seq_len)
        mu = image_seq_len * m + (sc.base_shift - m * sc.base_image_seq_len)
        pipe.scheduler.set_timesteps(sigmas=sigmas, mu=mu, device=device)
    else:
        pipe.scheduler.set_timesteps(num_steps, device=device)
    timesteps = pipe.scheduler.timesteps

    # Pre-build embedding batches (constant across timesteps)
    if flux:
        text_ids = prompt_data[0]["text_ids"]
        if text_ids.ndim == 3:
            text_ids = text_ids[0]
        img_ids = pipe._prepare_latent_image_ids(
            1, latent_h // 2, latent_w // 2, device, dtype)

        if use_cfg:
            # Flux with true CFG (negative prompt) → batch = 2*N*B
            embed_batch = torch.cat(
                [pd["uncond"].expand(B, -1, -1) for pd in prompt_data] +
                [pd["cond"].expand(B, -1, -1) for pd in prompt_data], dim=0)
            pooled_batch = torch.cat(
                [pd["pooled_uncond"].expand(B, -1) for pd in prompt_data] +
                [pd["pooled_cond"].expand(B, -1) for pd in prompt_data], dim=0)
            guidance_vec = torch.full([2 * N * B], guidance_scale, device=device, dtype=dtype)
            total_batch = 2 * N * B
        else:
            # Flux with guidance embedding only → batch = N*B
            embed_batch = torch.cat(
                [pd["cond"].expand(B, -1, -1) for pd in prompt_data], dim=0)
            pooled_batch = torch.cat(
                [pd["pooled_cond"].expand(B, -1) for pd in prompt_data], dim=0)
            guidance_vec = torch.full([N * B], guidance_scale, device=device, dtype=dtype)
            total_batch = N * B
    else:
        # SD3: standard CFG → batch = 2*N*B
        embed_batch = torch.cat(
            [pd["uncond"].expand(B, -1, -1) for pd in prompt_data] +
            [pd["cond"].expand(B, -1, -1) for pd in prompt_data], dim=0)
        pooled_batch = torch.cat(
            [pd["pooled_uncond"].expand(B, -1) for pd in prompt_data] +
            [pd["pooled_cond"].expand(B, -1) for pd in prompt_data], dim=0)
        total_batch = 2 * N * B

    print(f"Denoising {B} images with {N} arrangements, {num_steps} steps "
          f"(transformer batch = {total_batch})")

    for t in tqdm(timesteps, desc="Denoising"):
        if flux:
            rearranged = [arr.forward(latents) for arr in arrangements]
            if use_cfg:
                latent_batch = torch.cat(rearranged + rearranged, dim=0)  # (2*N*B, C, H, W)
                batch_size = 2 * N * B
            else:
                latent_batch = torch.cat(rearranged, dim=0)  # (N*B, C, H, W)
                batch_size = N * B

            packed = pipe._pack_latents(latent_batch, batch_size, num_channels, latent_h, latent_w)
            t_batch = (t / 1000).expand(batch_size).to(dtype)

            pred_packed = pipe.transformer(
                hidden_states=packed,
                timestep=t_batch,
                guidance=guidance_vec,
                encoder_hidden_states=embed_batch,
                pooled_projections=pooled_batch,
                txt_ids=text_ids,
                img_ids=img_ids,
                return_dict=False,
            )[0]

            pred_2d = pipe._unpack_latents(pred_packed, height, width, vae_scale)

            if use_cfg:
                pred_uncond, pred_cond = pred_2d.chunk(2)
                pred_guided = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                pred_guided = pred_2d

            pred_avg = torch.zeros_like(latents)
            for i, arr in enumerate(arrangements):
                pred_avg += arr.inverse(pred_guided[i * B : (i + 1) * B])
            pred_avg /= N

            pred_avg_pk = pipe._pack_latents(pred_avg, B, num_channels, latent_h, latent_w)
            latents_pk = pipe._pack_latents(latents, B, num_channels, latent_h, latent_w)
            latents_pk = pipe.scheduler.step(pred_avg_pk, t, latents_pk, return_dict=False)[0]
            latents = pipe._unpack_latents(latents_pk, height, width, vae_scale)
        else:
            rearranged = [arr.forward(latents) for arr in arrangements]
            latent_batch = torch.cat(rearranged + rearranged, dim=0)  # (2*N*B, C, H, W)
            t_batch = t.expand(2 * N * B)

            pred_batch = pipe.transformer(
                hidden_states=latent_batch,
                timestep=t_batch,
                encoder_hidden_states=embed_batch,
                pooled_projections=pooled_batch,
                return_dict=False,
            )[0]

            pred_uncond, pred_cond = pred_batch.chunk(2)
            pred_guided = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

            pred_avg = torch.zeros_like(latents)
            for i, arr in enumerate(arrangements):
                pred_avg += arr.inverse(pred_guided[i * B : (i + 1) * B])
            pred_avg /= N

            latents = pipe.scheduler.step(pred_avg, t, latents, return_dict=False)[0]

    # VAE decode
    print("Decoding...")
    latents_scaled = (latents / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    images_tensor = pipe.vae.decode(latents_scaled, return_dict=False)[0]
    return pipe.image_processor.postprocess(images_tensor, output_type="pil")


# ============================================================
# Visualization
# ============================================================

def _hex_mask_pil(w, h):
    """Create a pointy-top hex mask for a (w, h) image."""
    from PIL import ImageDraw
    s = h / 2.0
    cx, cy = w / 2.0, h / 2.0
    verts = []
    for i in range(6):
        angle = math.radians(60 * i - 90)
        verts.append((cx + s * math.cos(angle), cy + s * math.sin(angle)))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(verts, fill=255)
    return mask


def create_tiled_visualization(tile: Image.Image, repeats: int = 3,
                               pattern: str = "square") -> Image.Image:
    w, h = tile.size

    if pattern == "square_rot":
        canvas = Image.new("RGB", (w * repeats, h * repeats))
        rot_table = [[0, 90], [270, 180]]
        for iy in range(repeats):
            for ix in range(repeats):
                angle = rot_table[iy % 2][ix % 2]
                t = tile.rotate(angle, expand=False) if angle else tile
                canvas.paste(t, (ix * w, iy * h))
    elif pattern == "hex":
        # Hex-masked tiles in offset rows
        s = h / 2.0
        hex_w = math.sqrt(3) * s
        row_dy = 1.5 * s
        mask = _hex_mask_pil(w, h)

        n_rows = int(repeats * 2 + 2)
        n_cols = int(repeats + 2)
        canvas_w = int(hex_w * n_cols + hex_w / 2 + 40)
        canvas_h = int(row_dy * n_rows + h + 40)
        canvas = Image.new("RGB", (canvas_w, canvas_h), (40, 40, 40))

        for row in range(n_rows):
            for col in range(n_cols):
                cx = int(col * hex_w + (hex_w / 2 if row % 2 else 0) + 20)
                cy = int(row * row_dy + 20)
                canvas.paste(tile, (cx - w // 2, cy), mask)
    else:
        canvas = Image.new("RGB", (w * repeats, h * repeats))
        for iy in range(repeats):
            for ix in range(repeats):
                canvas.paste(tile, (ix * w, iy * h))

    return canvas


# ============================================================
# Main
# ============================================================

def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    model_cfg = config["model"]
    gen_cfg = config["generation"]
    out_cfg = config["output"]

    model_id = model_cfg["id"]
    dtype_str = model_cfg.get("dtype", "bfloat16")
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    print(f"Loading {model_id} ({dtype_str})...")

    if "flux" in model_id.lower():
        from diffusers import FluxPipeline
        pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=dtype_map[dtype_str])
    else:
        from diffusers import StableDiffusion3Pipeline
        pipe = StableDiffusion3Pipeline.from_pretrained(model_id, torch_dtype=dtype_map[dtype_str])
    pipe.to("cuda")

    arrangements = build_arrangements(
        gen_cfg["pattern"], gen_cfg["prompt"], gen_cfg.get("prompt2"))
    print(f"Arrangements: {[a.name + ' -> ' + repr(a.prompt) for a in arrangements]}")

    tiles = escher_generate(pipe, arrangements, gen_cfg)

    out_dir = out_cfg["dir"]
    os.makedirs(out_dir, exist_ok=True)
    repeats = out_cfg.get("tile_repeats", 3)

    pattern = gen_cfg["pattern"]
    for i, tile in enumerate(tiles):
        tile.save(os.path.join(out_dir, f"tile_{i}.png"))
        tiled = create_tiled_visualization(tile, repeats, pattern)
        tiled.save(os.path.join(out_dir, f"tiled_{i}.png"))

    print(f"Saved {len(tiles)} tiles to {out_dir}/")


if __name__ == "__main__":
    main()

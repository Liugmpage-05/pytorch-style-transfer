from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torchvision import transforms

from adain import AdaINModel, gram_matrix, total_variation
from config import CHECKPOINT_DIR, DEVICE
from dino_features import DINOFeatureExtractor


def pil_to_tensor(image: Image.Image, device=DEVICE):
    tensor = transforms.functional.pil_to_tensor(image.convert("RGB")).float().div(255).unsqueeze(0)
    return tensor.to(device)


def tensor_to_pil(tensor: torch.Tensor):
    tensor = tensor.detach().float().cpu().clamp(0, 1)
    if tensor.ndim == 4:
        tensor = tensor[0]
    return transforms.functional.to_pil_image(tensor)


def resize_max(image: Image.Image, size: int):
    image = image.convert("RGB")
    if max(image.size) > size:
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
    return image


def prepare_style(image: Image.Image, size: int):
    return ImageOps.fit(image.convert("RGB"), (size, size), method=Image.Resampling.LANCZOS)


def match_color(source: Image.Image, target: Image.Image):
    source_tensor = pil_to_tensor(source, "cpu")
    target_tensor = pil_to_tensor(target, "cpu")
    source_mean = source_tensor.mean(dim=(2, 3), keepdim=True)
    source_std = source_tensor.std(dim=(2, 3), keepdim=True)
    target_mean = target_tensor.mean(dim=(2, 3), keepdim=True)
    target_std = target_tensor.std(dim=(2, 3), keepdim=True)
    matched = (source_tensor - source_mean) / (source_std + 1e-5) * (target_std + 1e-5) + target_mean
    return tensor_to_pil(matched)


class StyleTransferPipeline:
    def __init__(self, device=DEVICE, load_dino=True):
        self.device = torch.device(device)
        self.vgg_path = CHECKPOINT_DIR / "vgg_normalised.pth"
        self.decoder_path = CHECKPOINT_DIR / "decoder.pth"
        self.finetuned_path = CHECKPOINT_DIR / "adain_dino.pth"
        if not self.vgg_path.exists() or not self.decoder_path.exists():
            raise FileNotFoundError(
                "Missing AdaIN weights. Expected checkpoints/vgg_normalised.pth and checkpoints/decoder.pth"
            )

        self.model = AdaINModel(self.vgg_path, self.decoder_path)
        self.checkpoint_name = self.decoder_path.name
        if self.finetuned_path.exists():
            self.model.load_decoder(self.finetuned_path)
            self.checkpoint_name = self.finetuned_path.name
        self.model.to(self.device)
        self.model.eval()

        self.dino = DINOFeatureExtractor(self.device) if load_dino else None
        self._lpips_model = None

    def _get_lpips(self):
        if self._lpips_model is None:
            import lpips

            self._lpips_model = lpips.LPIPS(net="vgg").to(self.device).eval()
        return self._lpips_model

    @torch.no_grad()
    def stylize(self, content: Image.Image, style: Image.Image, alpha=1.0, preserve_color=False, size=512):
        content = resize_max(content, size)
        style = prepare_style(style, size)
        if preserve_color:
            style = match_color(style, content)
        content_tensor = pil_to_tensor(content, self.device)
        style_tensor = pil_to_tensor(style, self.device)
        output = self.model(content_tensor, style_tensor, alpha=alpha).clamp(0, 1)
        return tensor_to_pil(output)

    def refine(
        self,
        content: Image.Image,
        style: Image.Image,
        initial: Image.Image,
        dino_weight=1.0,
        steps=60,
        lr=0.02,
        size=384,
        content_weight=1.0,
        style_weight=0.1,
        tv_weight=1e-6,
    ):
        if self.dino is None:
            raise RuntimeError("DINOv2 is not loaded; restart the pipeline with load_dino=True")

        content = resize_max(content, size)
        initial = initial.convert("RGB").resize(content.size, Image.Resampling.LANCZOS)
        style = prepare_style(style, size)
        content_tensor = pil_to_tensor(content, self.device)
        style_tensor = pil_to_tensor(style, self.device)

        with torch.no_grad():
            target_content_feat = self.model.encoder.encode(content_tensor)
            style_feats = self.model.encoder.encode_with_intermediate(style_tensor)

        optimized = pil_to_tensor(initial, self.device).requires_grad_(True)
        optimizer = torch.optim.Adam([optimized], lr=lr)
        history = []

        for _ in range(steps):
            generated = optimized.clamp(0, 1)
            generated_feats = self.model.encoder.encode_with_intermediate(generated)
            loss_content = self.model.content_loss(generated_feats, target_content_feat)
            loss_style = self.model.style_loss(generated_feats, style_feats)
            loss_dino, _ = self.dino.structure_loss(
                content_tensor,
                generated,
                size=max(224, (size // 14) * 14),
            )
            loss_tv = total_variation(generated)
            loss = (
                content_weight * loss_content
                + style_weight * loss_style
                + dino_weight * loss_dino
                + tv_weight * loss_tv
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            optimized.data.clamp_(0, 1)
            history.append(
                {
                    "total": float(loss.detach().cpu()),
                    "content": float(loss_content.detach().cpu()),
                    "style": float(loss_style.detach().cpu()),
                    "dino": float(loss_dino.detach().cpu()),
                    "tv": float(loss_tv.detach().cpu()),
                }
            )

        return tensor_to_pil(optimized), history

    @torch.no_grad()
    def compute_metrics(self, content: Image.Image, style: Image.Image, output: Image.Image):
        content = resize_max(content, 512)
        output = output.convert("RGB").resize(content.size, Image.Resampling.LANCZOS)
        style = prepare_style(style, 512)

        content_tensor = pil_to_tensor(content, self.device)
        output_tensor = pil_to_tensor(output, self.device)
        style_tensor = pil_to_tensor(style, self.device)

        lpips_input = F.interpolate(content_tensor, size=(256, 256), mode="bilinear", align_corners=False) * 2 - 1
        lpips_output = F.interpolate(output_tensor, size=(256, 256), mode="bilinear", align_corners=False) * 2 - 1
        lpips_value = self._get_lpips()(lpips_input, lpips_output).mean()

        output_feats = self.model.encoder.encode_with_intermediate(output_tensor)
        style_feats = self.model.encoder.encode_with_intermediate(style_tensor)
        gram_distance = output_tensor.new_zeros(())
        for output_feat, style_feat in zip(output_feats, style_feats):
            gram_distance = gram_distance + F.mse_loss(gram_matrix(output_feat), gram_matrix(style_feat))

        metrics = {
            "lpips_content": float(lpips_value.cpu()),
            "vgg_gram_style": float(gram_distance.cpu()),
        }
        if self.dino is not None:
            metrics.update({key: float(value.cpu()) for key, value in self.dino.similarity(content_tensor, output_tensor).items()})
        return metrics

    def stylize_with_metrics(self, content, style, alpha=1.0, preserve_color=False, size=512):
        start = time.perf_counter()
        output = self.stylize(content, style, alpha=alpha, preserve_color=preserve_color, size=size)
        elapsed = time.perf_counter() - start
        metrics = self.compute_metrics(content, style, output)
        metrics["runtime_seconds"] = elapsed
        return output, metrics

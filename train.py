from __future__ import annotations

import argparse
import random
from itertools import cycle
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from adain import AdaINModel, total_variation
from config import CHECKPOINT_DIR, DEVICE, IMAGE_EXTENSIONS, OUTPUT_DIR
from dino_features import DINOFeatureExtractor
from pipeline import tensor_to_pil


class ImageFileDataset(Dataset):
    def __init__(self, root, size, style=False):
        self.files = sorted(
            path for path in Path(root).rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.files:
            raise ValueError(f"No images found in {root}")
        self.style = style
        if style:
            self.transform = transforms.Compose(
                [
                    transforms.Resize((size, size)),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(size),
                    transforms.RandomCrop(size),
                    transforms.ToTensor(),
                ]
            )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        with Image.open(self.files[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
        return self.transform(image)


def infinite_loader(loader):
    return cycle(loader)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune AdaIN decoder with optional DINOv2 structure loss")
    parser.add_argument("--content-dir", required=True)
    parser.add_argument("--style-dir", required=True)
    parser.add_argument("--output", default=str(CHECKPOINT_DIR / "adain_dino.pth"))
    parser.add_argument("--resume", default="")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--content-weight", type=float, default=1.0)
    parser.add_argument("--style-weight", type=float, default=0.1)
    parser.add_argument("--dino-weight", type=float, default=0.5)
    parser.add_argument("--tv-weight", type=float, default=1e-6)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    content_dataset = ImageFileDataset(args.content_dir, args.image_size, style=False)
    style_dataset = ImageFileDataset(args.style_dir, args.image_size, style=True)
    content_loader = DataLoader(
        content_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
    )
    style_loader = DataLoader(
        style_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
    )
    content_iter = infinite_loader(content_loader)
    style_iter = infinite_loader(style_loader)

    model = AdaINModel(CHECKPOINT_DIR / "vgg_normalised.pth", CHECKPOINT_DIR / "decoder.pth")
    if args.resume:
        model.load_decoder(args.resume)
    model.to(DEVICE)
    model.encoder.eval()
    model.decoder.train()

    dino = DINOFeatureExtractor(DEVICE) if args.dino_weight > 0 else None
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")
    print(f"Content images: {len(content_dataset)}, style images: {len(style_dataset)}")
    print(f"DINOv2: {'enabled' if dino is not None else 'disabled'}")

    for step in range(1, args.steps + 1):
        content = next(content_iter).to(DEVICE)
        style = next(style_iter).to(DEVICE)

        with torch.cuda.amp.autocast(enabled=DEVICE.type == "cuda"):
            generated, generated_feats, style_feats, fused = model.forward_with_features(content, style)
            loss_content = model.content_loss(generated_feats, fused)
            loss_style = model.style_loss(generated_feats, style_feats)
            loss_tv = total_variation(generated)
            loss = args.content_weight * loss_content + args.style_weight * loss_style + args.tv_weight * loss_tv
            loss_dino = generated.new_zeros(())
            if dino is not None:
                dino_size = max(224, (args.image_size // 14) * 14)
                loss_dino, _ = dino.structure_loss(content, generated, size=dino_size)
                loss = loss + args.dino_weight * loss_dino

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0 or step == 1:
            print(
                f"step={step:06d} total={loss.item():.5f} content={loss_content.item():.5f} "
                f"style={loss_style.item():.5f} dino={loss_dino.item():.5f} tv={loss_tv.item():.5f}"
            )

        if step % args.save_every == 0 or step == args.steps:
            torch.save(
                {
                    "decoder": model.decoder.state_dict(),
                    "step": step,
                    "args": vars(args),
                },
                output_path,
            )
            sample = tensor_to_pil(generated)
            sample.save(OUTPUT_DIR / f"train_sample_{step:06d}.png")
            print(f"Saved checkpoint: {output_path}")


if __name__ == "__main__":
    main()

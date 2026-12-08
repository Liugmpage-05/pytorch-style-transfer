from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from config import DEVICE, OUTPUT_DIR, STYLE_DIR
from pipeline import StyleTransferPipeline
from style_presets import STYLE_LABELS, ensure_style_presets


def main():
    parser = argparse.ArgumentParser(description="AdaIN + DINOv2 travel photo style transfer")
    parser.add_argument("--content", required=True, help="Content image path")
    parser.add_argument("--style", help="Style image path")
    parser.add_argument("--preset", choices=sorted(STYLE_LABELS), default="oil")
    parser.add_argument("--output", default=str(OUTPUT_DIR / "stylized.png"))
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--preserve-color", action="store_true")
    parser.add_argument("--dino-weight", type=float, default=0.0, help="0 disables test-time DINO refinement")
    parser.add_argument("--refine-steps", type=int, default=60)
    parser.add_argument("--no-dino", action="store_true")
    parser.add_argument("--list-styles", action="store_true")
    args = parser.parse_args()

    if args.list_styles:
        for key, label in STYLE_LABELS.items():
            print(f"{key}: {label}")
        return

    content = Image.open(args.content).convert("RGB")
    ensure_style_presets(STYLE_DIR)
    if args.style:
        style = Image.open(args.style).convert("RGB")
    else:
        style = Image.open(STYLE_DIR / f"{args.preset}.png").convert("RGB")

    pipeline = StyleTransferPipeline(device=DEVICE, load_dino=not args.no_dino)
    output = pipeline.stylize(content, style, alpha=args.alpha, preserve_color=args.preserve_color, size=args.size)
    if args.dino_weight > 0:
        output, history = pipeline.refine(
            content,
            style,
            output,
            dino_weight=args.dino_weight,
            steps=args.refine_steps,
            size=min(args.size, 384),
        )
        print(f"Refinement final loss: {history[-1]['total']:.6f}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.save(output_path)
    metrics = pipeline.compute_metrics(content, style, output)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()

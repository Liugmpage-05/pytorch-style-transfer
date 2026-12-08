from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


STYLE_LABELS = {
    "oil": "油画笔触",
    "watercolor": "水彩晕染",
    "ink": "水墨写意",
    "ukiyo_e": "浮世绘",
    "impressionist": "印象派点彩",
    "cyberpunk": "赛博霓虹",
    "pop_art": "波普艺术",
    "pencil": "铅笔素描",
}


def _canvas(rng, color=(238, 228, 210), size=512):
    array = np.full((size, size, 3), color, dtype=np.float32)
    noise = rng.normal(0, 5, (size, size, 1))
    array = np.clip(array + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(array, "RGB")


def _oil(rng):
    image = _canvas(rng, (92, 66, 48))
    draw = ImageDraw.Draw(image, "RGBA")
    palette = [(222, 171, 82), (171, 62, 45), (47, 92, 105), (231, 207, 146), (73, 45, 38)]
    for _ in range(420):
        x, y = rng.integers(-40, 552, 2)
        length = int(rng.integers(25, 120))
        width = int(rng.integers(4, 18))
        color = palette[int(rng.integers(0, len(palette)))] + (int(rng.integers(80, 190)),)
        draw.line((x, y, x + length, y + int(rng.integers(-25, 25))), fill=color, width=width)
    return image.filter(ImageFilter.GaussianBlur(0.6))


def _watercolor(rng):
    image = _canvas(rng, (246, 242, 232))
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    palette = [(55, 126, 160), (212, 91, 92), (236, 183, 73), (83, 148, 112), (111, 83, 151)]
    for _ in range(90):
        x, y = rng.integers(0, 512, 2)
        radius = int(rng.integers(18, 85))
        color = palette[int(rng.integers(0, len(palette)))] + (int(rng.integers(25, 80)),)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    layer = layer.filter(ImageFilter.GaussianBlur(7))
    return Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")


def _ink(rng):
    image = _canvas(rng, (242, 237, 222))
    draw = ImageDraw.Draw(image, "RGBA")
    for _ in range(150):
        x, y = rng.integers(-30, 542, 2)
        length = int(rng.integers(30, 180))
        width = int(rng.integers(2, 16))
        alpha = int(rng.integers(40, 170))
        draw.line((x, y, x + length, y + int(rng.integers(-35, 35))), fill=(20, 22, 24, alpha), width=width)
    return image.filter(ImageFilter.GaussianBlur(0.4))


def _ukiyo_e(rng):
    image = _canvas(rng, (224, 210, 174))
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rectangle((0, 300, 512, 512), fill=(42, 103, 128, 255))
    for row in range(7):
        y = 315 + row * 28
        points = []
        for x in range(-20, 553, 12):
            points.append((x, y + int(10 * np.sin(x / 38 + row))))
        draw.line(points, fill=(235, 226, 198, 220), width=5)
    draw.polygon([(0, 300), (120, 150), (250, 300)], fill=(54, 82, 72, 255))
    draw.polygon([(170, 300), (330, 110), (512, 300)], fill=(74, 96, 79, 255))
    draw.ellipse((365, 55, 445, 135), fill=(181, 67, 52, 255))
    return image


def _impressionist(rng):
    image = _canvas(rng, (224, 216, 190))
    draw = ImageDraw.Draw(image, "RGBA")
    palette = [(64, 125, 166), (238, 190, 67), (210, 83, 69), (75, 139, 91), (245, 224, 171)]
    for _ in range(2600):
        x, y = rng.integers(0, 512, 2)
        radius = int(rng.integers(2, 8))
        color = palette[int(rng.integers(0, len(palette)))] + (int(rng.integers(90, 220)),)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    return image.filter(ImageFilter.GaussianBlur(0.5))


def _cyberpunk(rng):
    image = _canvas(rng, (12, 14, 35))
    draw = ImageDraw.Draw(image, "RGBA")
    neon = [(241, 46, 147), (41, 226, 230), (142, 68, 255), (255, 184, 46)]
    for _ in range(170):
        x, y = rng.integers(0, 512, 2)
        length = int(rng.integers(20, 160))
        color = neon[int(rng.integers(0, len(neon)))] + (int(rng.integers(80, 220)),)
        draw.line((x, y, min(512, x + length), y), fill=color, width=int(rng.integers(1, 5)))
    glow = image.filter(ImageFilter.GaussianBlur(10))
    return Image.blend(image, glow, 0.45)


def _pop_art(rng):
    image = _canvas(rng, (250, 214, 46))
    draw = ImageDraw.Draw(image, "RGBA")
    palette = [(236, 45, 73), (37, 178, 214), (245, 241, 220), (30, 31, 43)]
    for y in range(0, 512, 64):
        for x in range(0, 512, 64):
            color = palette[int(rng.integers(0, len(palette)))] + (255,)
            radius = int(rng.integers(18, 30))
            draw.ellipse((x + 32 - radius, y + 32 - radius, x + 32 + radius, y + 32 + radius), fill=color)
    return image


def _pencil(rng):
    image = _canvas(rng, (247, 244, 235))
    draw = ImageDraw.Draw(image, "RGBA")
    for _ in range(700):
        x, y = rng.integers(0, 512, 2)
        length = int(rng.integers(8, 55))
        draw.line((x, y, x + length, y + int(rng.integers(-12, 12))), fill=(55, 58, 62, int(rng.integers(25, 100))), width=1)
    return image


def ensure_style_presets(style_dir: Path):
    style_dir.mkdir(parents=True, exist_ok=True)
    generators = {
        "oil": _oil,
        "watercolor": _watercolor,
        "ink": _ink,
        "ukiyo_e": _ukiyo_e,
        "impressionist": _impressionist,
        "cyberpunk": _cyberpunk,
        "pop_art": _pop_art,
        "pencil": _pencil,
    }
    paths = {}
    for index, (name, generator) in enumerate(generators.items()):
        path = style_dir / f"{name}.png"
        if not path.exists():
            generator(np.random.default_rng(20261205 + index)).save(path)
        paths[name] = path
    return paths


def ensure_sample_content(sample_dir: Path):
    sample_dir.mkdir(parents=True, exist_ok=True)
    path = sample_dir / "travel_sample.png"
    if path.exists():
        return path

    width, height = 900, 600
    top = np.array([96, 164, 210], dtype=np.float32)
    bottom = np.array([238, 205, 157], dtype=np.float32)
    gradient = np.linspace(0, 1, height)[:, None, None]
    sky = top[None, None, :] * (1 - gradient) + bottom[None, None, :] * gradient
    sky = np.repeat(sky, width, axis=1).astype(np.uint8)
    image = Image.fromarray(sky, "RGB")
    draw = ImageDraw.Draw(image, "RGBA")

    draw.ellipse((680, 70, 780, 170), fill=(255, 221, 128, 255))
    draw.polygon([(0, 390), (180, 190), (350, 390)], fill=(71, 101, 112, 255))
    draw.polygon([(210, 390), (430, 150), (660, 390)], fill=(83, 113, 119, 255))
    draw.polygon([(500, 390), (700, 220), (900, 390)], fill=(64, 91, 103, 255))
    draw.rectangle((0, 390, width, height), fill=(61, 126, 151, 255))
    for y in range(405, 600, 18):
        draw.line((0, y, width, y), fill=(151, 196, 201, 90), width=2)

    draw.polygon([(0, 470), (180, 420), (360, 470), (360, 600), (0, 600)], fill=(48, 91, 72, 255))
    draw.polygon([(650, 470), (800, 410), (900, 455), (900, 600), (650, 600)], fill=(43, 82, 67, 255))
    for x, y in [(90, 430), (150, 455), (740, 430), (820, 450)]:
        draw.polygon([(x - 28, y + 70), (x, y), (x + 28, y + 70)], fill=(31, 67, 55, 255))
        draw.rectangle((x - 4, y + 65, x + 4, y + 95), fill=(74, 55, 40, 255))

    draw.rectangle((390, 315, 435, 435), fill=(190, 176, 148, 255))
    draw.polygon([(380, 315), (412, 270), (445, 315)], fill=(121, 62, 49, 255))
    draw.rectangle((405, 355, 420, 390), fill=(65, 76, 79, 255))
    image.save(path)
    return path

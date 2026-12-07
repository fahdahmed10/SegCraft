"""Curated procedural sample images for the thresholding and segmentation workspaces."""
from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .common import to_gray_uint8

SampleKind = Literal["thresholding", "segmentation"]


def _vignette(rgb: np.ndarray, strength: float = 0.16) -> np.ndarray:
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / math.sqrt(cx * cx + cy * cy)
    mask = np.clip(1.0 - strength * r**2, 0.0, 1.0)
    return rgb * mask[..., None] if rgb.ndim == 3 else rgb * mask


def _ridge_points(
    rng: np.random.Generator, w: int, base_y: float, amplitude: float, roughness: float, phase: float, count: int = 96
) -> list[tuple[float, float]]:
    xs = np.linspace(0, w - 1, count)
    waves = (
        0.48
        + 0.30 * np.sin(xs / w * math.tau * 1.15 + phase)
        + 0.16 * np.sin(xs / w * math.tau * 2.7 + phase * 1.7)
        + 0.06 * np.sin(xs / w * math.tau * 6.1 + phase * 0.6)
    )
    ys = base_y - amplitude * np.clip(waves, 0.0, 1.0) + rng.normal(0, roughness, count)
    return [(float(x), float(y)) for x, y in zip(xs, np.clip(ys, 8, base_y))]


def make_thresholding_sample(h: int = 480, w: int = 640, seed: int = 17) -> np.ndarray:
    """A grayscale nocturne built to stress global and local thresholding."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    horizon = int(h * 0.63)
    mx, my = int(w * 0.735), int(h * 0.265)
    mr = int(min(h, w) * 0.105)

    sky = 14.0 + 66.0 * (yy / h) ** 1.08
    dist2 = (xx - mx) ** 2 + (yy - my) ** 2
    glow = 46.0 * np.exp(-dist2 / (2.0 * (mr * 2.7) ** 2)) + 72.0 * np.exp(-dist2 / (2.0 * (mr * 0.95) ** 2))
    canvas = np.clip(sky + glow, 0, 255).astype(np.uint8)
    base = Image.fromarray(canvas, mode="L")
    draw = ImageDraw.Draw(base)

    # stars
    for _ in range(120):
        sx = int(rng.integers(0, w))
        sy = int(rng.integers(0, int(h * 0.53)))
        if (sx - mx) ** 2 + (sy - my) ** 2 < (mr * 1.45) ** 2:
            continue
        radius = int(rng.choice([0, 0, 0, 1, 1, 2]))
        value = int(rng.integers(150, 246))
        draw.ellipse([sx - radius, sy - radius, sx + radius, sy + radius], fill=value)

    # moon and its craters
    moon_glow = Image.new("L", (w, h), 0)
    mg = ImageDraw.Draw(moon_glow)
    mg.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=245)
    moon_glow = moon_glow.filter(ImageFilter.GaussianBlur(radius=max(2, mr * 0.12)))
    base = Image.fromarray(np.clip(np.asarray(base, dtype=np.float32) + np.asarray(moon_glow, dtype=np.float32) * 0.36, 0, 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(base)
    draw.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=247)
    for dx, dy, rr, shade in [(-0.28, -0.18, 0.17, 214), (0.22, 0.08, 0.11, 221), (-0.05, 0.35, 0.08, 230), (0.36, -0.28, 0.06, 233)]:
        cx = mx + dx * mr
        cy = my + dy * mr
        r = rr * mr
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=shade)
    draw.ellipse([mx - mr, my - mr, mx + mr, my + mr], outline=255, width=2)

    # soft cloud veils
    clouds = Image.new("L", (w, h), 0)
    cd = ImageDraw.Draw(clouds)
    for _ in range(11):
        ccx = int(rng.integers(-40, w + 40))
        ccy = int(rng.integers(int(h * 0.10), int(h * 0.43)))
        crx = int(rng.integers(55, 165))
        cry = int(rng.integers(7, 22))
        cd.ellipse([ccx - crx, ccy - cry, ccx + crx, ccy + cry], fill=int(rng.integers(44, 88)))
    clouds = clouds.filter(ImageFilter.GaussianBlur(17))
    base = Image.fromarray(
        np.clip(np.asarray(base, dtype=np.float32) + np.asarray(clouds, dtype=np.float32) * 0.42, 0, 255).astype(np.uint8),
        mode="L",
    )
    draw = ImageDraw.Draw(base)

    # layered ridges
    layers = [
        (horizon - 2, 132, 7.0, 0.35, 118),
        (horizon + 6, 102, 5.0, 1.65, 82),
        (horizon + 16, 72, 4.0, 3.10, 52),
    ]
    for base_y, amplitude, roughness, phase, value in layers:
        ridge = _ridge_points(rng, w, base_y, amplitude, roughness, phase)
        polygon = [(0, h), (0, base_y)] + ridge + [(w - 1, base_y), (w - 1, h)]
        draw.polygon(polygon, fill=value)
        draw.line(ridge, fill=min(255, value + 30), width=2)
        # a few snow / light streaks on the upper ridge
        for _ in range(18):
            px = int(rng.integers(0, w))
            py = int(rng.integers(int(base_y - amplitude), int(base_y)))
            if rng.random() < 0.7:
                draw.line([px, py, px + int(rng.integers(4, 18)), py + int(rng.integers(-2, 3))], fill=min(255, value + 18), width=1)

    # water surface
    water_top = horizon
    water = np.zeros((h, w), dtype=np.float32)
    depth = np.clip((yy - water_top) / max(h - water_top, 1), 0, 1)
    water[:] = 38.0 + 38.0 * depth**0.72
    reflection = np.exp(-((xx - mx) ** 2) / (2.0 * (mr * 0.65) ** 2)) * np.clip(1.0 - depth * 0.45, 0.0, 1.0)
    water += reflection * 78.0
    water = np.where(yy >= water_top, water, 0)
    water_img = Image.fromarray(np.clip(water, 0, 255).astype(np.uint8), mode="L")
    water_mask = Image.fromarray((yy >= water_top).astype(np.uint8) * 255, mode="L")
    base.paste(water_img, (0, 0), water_mask)
    draw = ImageDraw.Draw(base)

    # horizontal ripples and reflection dashes
    for _ in range(84):
        y = int(rng.integers(water_top + 3, h - 4))
        depth_frac = (y - water_top) / max(h - water_top, 1)
        length = int(rng.integers(18, 160) * (0.45 + depth_frac))
        x = int(rng.integers(-30, w))
        value = int(rng.integers(62, 128))
        draw.line([x, y, x + length, y], fill=value, width=1)
    for _ in range(40):
        y = int(rng.integers(water_top + 4, h - 6))
        depth_frac = (y - water_top) / max(h - water_top, 1)
        spread = int(mr * (1.2 + depth_frac * 2.2))
        x = mx + int(rng.normal(0, spread * 0.35))
        length = int(rng.integers(4, max(5, int(24 * (1 - depth_frac * 0.5)))))
        value = int(rng.integers(150, 235))
        draw.line([x - length, y, x + length, y], fill=value, width=1)

    # small birds crossing the sky
    for bx, by in [(205, 154), (232, 140), (260, 160), (292, 132), (318, 148)]:
        draw.line([bx - 7, by - 2, bx, by + 3, bx + 7, by - 2], fill=10, width=2)

    # distant lantern boat
    boat_x, boat_y = 438, water_top + 39
    draw.polygon(
        [(boat_x - 34, boat_y - 4), (boat_x + 34, boat_y - 4), (boat_x + 24, boat_y + 6), (boat_x - 24, boat_y + 6)],
        fill=14,
    )
    draw.line([boat_x - 34, boat_y - 4, boat_x + 34, boat_y - 4], fill=96, width=1)
    draw.line([boat_x - 12, boat_y - 6, boat_x - 4, boat_y - 22], fill=18, width=2)
    draw.ellipse([boat_x - 9, boat_y - 27, boat_x + 1, boat_y - 17], fill=246)
    draw.ellipse([boat_x - 22, boat_y - 12, boat_x + 14, boat_y - 2], fill=120, outline=160, width=1)
    for step in range(8):
        y = boat_y + 10 + step * 3
        half = max(2, 16 - step * 2)
        draw.line([boat_x - half, y, boat_x + half, y], fill=150 - step * 8, width=1)

    # foreground reeds
    for _ in range(22):
        x0 = int(rng.integers(8, w - 8))
        height = int(rng.integers(60, 205))
        bend = rng.uniform(-35, 35)
        value = int(rng.integers(6, 26))
        points = []
        for step in range(12):
            t = step / 11
            x = x0 + bend * math.sin(t * math.pi * 0.8) * t
            y = h - height * t
            points.append((x, y))
        draw.line(points, fill=value, width=int(rng.choice([1, 1, 2, 2, 3])))
        tip_x, tip_y = points[-1]
        if rng.random() < 0.45:
            r = int(rng.integers(2, 5))
            draw.ellipse([tip_x - r, tip_y - r * 2.2, tip_x + r, tip_y + r * 2.2], fill=min(255, value + 18))
    # a few bright grass blades
    for _ in range(12):
        x0 = int(rng.integers(10, w - 10))
        height = int(rng.integers(45, 150))
        bend = rng.uniform(-22, 22)
        points = []
        for step in range(10):
            t = step / 9
            points.append((x0 + bend * math.sin(t * math.pi * 0.8) * t, h - height * t))
        draw.line(points, fill=int(rng.integers(105, 185)), width=1)

    # subtle film grain and vignette
    arr = np.asarray(base, dtype=np.float32)
    arr += rng.normal(0, 5.5, (h, w))
    arr = _vignette(arr, strength=0.20)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _ellipse_points(cx: float, cy: float, rx: float, ry: float, angle: float, n: int = 80) -> list[tuple[float, float]]:
    theta = np.linspace(0, math.tau, n)
    x = rx * np.cos(theta)
    y = ry * np.sin(theta)
    ca, sa = math.cos(angle), math.sin(angle)
    return [(float(cx + x[i] * ca - y[i] * sa), float(cy + x[i] * sa + y[i] * ca)) for i in range(n)]


def _rotate_points(points: np.ndarray, cx: float, cy: float, angle: float) -> list[tuple[float, float]]:
    ca, sa = math.cos(angle), math.sin(angle)
    rotated = np.column_stack((points[:, 0] * ca - points[:, 1] * sa, points[:, 0] * sa + points[:, 1] * ca))
    rotated += np.array([cx, cy], dtype=np.float64)
    return [(float(x), float(y)) for x, y in rotated]


def _koi_body_points(cx: float, cy: float, length: float, width: float, angle: float, n: int = 72) -> list[tuple[float, float]]:
    t = np.linspace(-1.0, 1.0, n)
    half = (width * 0.5) * np.sqrt(np.clip(1.0 - t * t, 0.0, 1.0)) * (0.78 + 0.22 * (t + 1.0) * 0.5)
    top = np.column_stack((t * length * 0.5, -half))
    bottom = np.column_stack((t[::-1] * length * 0.5, half[::-1]))
    return _rotate_points(np.vstack((top, bottom)), cx, cy, angle)


def _koi_tail_points(cx: float, cy: float, length: float, width: float, angle: float) -> list[tuple[float, float]]:
    l, w = length * 0.5, width * 0.5
    points = np.array(
        [
            [-l * 0.92, -w * 0.34],
            [-l * 1.52, -w * 0.86],
            [-l * 1.30, -w * 0.05],
            [-l * 1.58, w * 0.78],
            [-l * 0.92, w * 0.34],
        ]
    )
    return _rotate_points(points, cx, cy, angle)


def _koi(
    base: Image.Image,
    cx: float,
    cy: float,
    length: float,
    width: float,
    angle: float,
    body: tuple[int, int, int],
    patch: tuple[int, int, int],
    outline: tuple[int, int, int],
) -> None:
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    rx, ry = length / 2, width / 2
    body_points = _koi_body_points(cx, cy, length, width, angle)
    tail_points = _koi_tail_points(cx, cy, length, width, angle)
    perp = angle + math.pi / 2

    # translucent fins, behind the body
    fin_base = (cx - rx * 0.10 * math.cos(angle), cy - rx * 0.10 * math.sin(angle))
    for sign, length_fin, alpha in [(1, width * 0.62, 150), (-1, width * 0.46, 125)]:
        tip = (
            fin_base[0] + sign * length_fin * math.cos(perp) - rx * 0.20 * math.cos(angle),
            fin_base[1] + sign * length_fin * math.sin(perp) - rx * 0.20 * math.sin(angle),
        )
        draw.polygon(
            [
                fin_base,
                (cx - rx * 0.30 * math.cos(angle) + sign * width * 0.12 * math.cos(perp), cy - rx * 0.30 * math.sin(angle) + sign * width * 0.12 * math.sin(perp)),
                tip,
            ],
            fill=patch + (alpha,),
            outline=outline + (150,),
            width=1,
        )

    # flowing tail
    draw.polygon(tail_points, fill=outline + (255,))
    draw.polygon(tail_points, fill=body + (228,), outline=outline + (255,), width=2)
    # body
    draw.polygon(body_points, fill=outline + (255,))
    draw.polygon(body_points, fill=body + (255,), outline=outline + (255,), width=2)

    # clipped patches keep the koi markings inside the body
    patch_layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    pd = ImageDraw.Draw(patch_layer)
    pd.ellipse(_bbox(cx + rx * 0.42, cy + ry * 0.06, rx * 0.35, ry * 0.62, angle), fill=patch + (255,), outline=outline + (170,), width=1)
    pd.ellipse(_bbox(cx - rx * 0.30, cy - ry * 0.20, rx * 0.28, ry * 0.24, angle), fill=patch + (235,))
    pd.ellipse(_bbox(cx + rx * 0.02, cy + ry * 0.28, rx * 0.22, ry * 0.17, angle), fill=patch + (210,))
    body_mask = Image.new("L", base.size, 0)
    ImageDraw.Draw(body_mask).polygon(body_points, fill=255)
    patch_layer.putalpha(ImageChops.multiply(patch_layer.getchannel("A"), body_mask))
    layer = Image.alpha_composite(layer, patch_layer)

    # crisp body outline and eye on top
    draw = ImageDraw.Draw(layer)
    draw.line(body_points + [body_points[0]], fill=outline + (255,), width=2)
    ex = cx + rx * 0.76 * math.cos(angle) - ry * 0.30 * math.sin(angle)
    ey = cy + rx * 0.76 * math.sin(angle) + ry * 0.30 * math.cos(angle)
    draw.ellipse([ex - 4.5, ey - 4.5, ex + 4.5, ey + 4.5], fill=(18, 24, 26, 255))
    draw.ellipse([ex - 1.5, ey - 1.5, ex + 1.5, ey + 1.5], fill=(245, 245, 235, 255))
    out = Image.alpha_composite(base.convert("RGBA"), layer)
    base.paste(out.convert("RGB"))


def _bbox(cx: float, cy: float, rx: float, ry: float, angle: float) -> list[float]:
    pts = _ellipse_points(cx, cy, rx, ry, angle, 32)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def make_segmentation_sample(h: int = 480, w: int = 640, seed: int = 23) -> np.ndarray:
    """A colour koi-garden study with strong, overlapping colour regions."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    water = np.zeros((h, w, 3), dtype=np.float32)
    depth = yy / h
    water[..., 0] = 8.0 + 20.0 * depth + 4.0 * np.sin(xx / w * math.tau * 1.7)
    water[..., 1] = 36.0 + 66.0 * depth + 4.0 * np.sin(xx / w * math.tau * 1.3 + 0.7)
    water[..., 2] = 54.0 + 74.0 * depth
    sun = np.exp(-(((xx - w * 0.18) ** 2 + (yy - h * 0.12) ** 2) / (2 * (w * 0.27) ** 2)))
    water += sun[..., None] * np.array([20, 40, 32], dtype=np.float32)
    base = Image.fromarray(np.clip(water, 0, 255).astype(np.uint8), mode="RGB")
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    # ripples
    for _ in range(46):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        rx = int(rng.integers(24, 180))
        ry = int(rng.integers(6, 42))
        start = float(rng.integers(0, 360))
        draw.arc([cx - rx, cy - ry, cx + rx, cy + ry], start=start, end=start + float(rng.integers(60, 220)), fill=(150, 226, 222, int(rng.integers(18, 52))), width=int(rng.choice([1, 1, 2])))
    base = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")

    # lily pads (with shadows, slits, and veins)
    pads = [
        (115, 365, 96, 42, 18, (43, 112, 61), (119, 178, 91)),
        (470, 380, 112, 48, 202, (30, 94, 58), (101, 163, 82)),
        (565, 258, 72, 31, 112, (49, 121, 65), (133, 190, 98)),
        (305, 135, 66, 29, 34, (38, 106, 62), (115, 175, 92)),
        (215, 285, 52, 24, 260, (54, 128, 72), (144, 198, 108)),
    ]
    for cx, cy, rx, ry, start, fill, vein in pads:
        shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        sd.ellipse([cx - rx - 12, cy - ry + 9, cx + rx + 12, cy + ry + 16], fill=(2, 24, 30, 92))
        shadow = shadow.filter(ImageFilter.GaussianBlur(8))
        base = Image.alpha_composite(base.convert("RGBA"), shadow).convert("RGB")
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        bbox = [cx - rx, cy - ry, cx + rx, cy + ry]
        draw.pieslice(bbox, start=start - 12, end=start + 348, fill=(18, 59, 38, 255), outline=(16, 48, 34, 255), width=3)
        draw.pieslice(bbox, start=start, end=start + 348, fill=fill + (255,), outline=(20, 62, 40, 255), width=2)
        for k in range(9):
            theta = math.radians(start + 14 + k * 40)
            x2 = cx + rx * 0.86 * math.cos(theta)
            y2 = cy + ry * 0.86 * math.sin(theta)
            draw.line([cx, cy, x2, y2], fill=vein + (140,), width=1)
        draw.ellipse([cx - 5, cy - 4, cx + 5, cy + 4], fill=(186, 224, 117, 220))
        base = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")

    # reeds and leaves at the edges
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for _ in range(18):
        x0 = int(rng.choice([int(rng.integers(0, 120)), int(rng.integers(w - 130, w))]))
        height = int(rng.integers(70, 230))
        bend = int(rng.integers(-36, 36))
        points = []
        for step in range(14):
            t = step / 13
            points.append((x0 + bend * math.sin(t * math.pi * 0.7) * t, h - height * t))
        draw.line(points, fill=(10, 47, 34, 255), width=int(rng.choice([2, 3, 4])))
        if rng.random() < 0.55:
            tx, ty = points[-1]
            draw.ellipse([tx - 4, ty - 11, tx + 4, ty + 11], fill=(42, 96, 54, 255))
    # loose leaves
    for _ in range(10):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        rx = int(rng.integers(9, 28))
        ry = int(rng.integers(3, 9))
        angle = float(rng.integers(0, 360))
        draw.polygon(_ellipse_points(cx, cy, rx, ry, math.radians(angle), 24), fill=(27, 84, 54, 210))
    base = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")

    # koi
    _koi(base, 330, 275, 190, 62, math.radians(-18), (226, 84, 46), (247, 230, 203), (69, 25, 27))
    _koi(base, 520, 150, 128, 42, math.radians(24), (247, 240, 220), (226, 89, 46), (72, 42, 34))
    _koi(base, 172, 185, 88, 28, math.radians(12), (231, 156, 54), (255, 235, 184), (91, 54, 28))

    # water-lily flowers
    for cx, cy, scale, tint in [(560, 330, 1.0, (249, 214, 190)), (118, 95, 0.82, (247, 228, 212)), (405, 405, 0.72, (252, 205, 209))]:
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        for k in range(9):
            theta = math.radians(k * 40 + 10)
            px = cx + math.cos(theta) * 17 * scale
            py = cy + math.sin(theta) * 8 * scale
            draw.ellipse([px - 14 * scale, py - 6 * scale, px + 14 * scale, py + 6 * scale], fill=tint + (230,), outline=(150, 79, 72, 150), width=1)
        draw.ellipse([cx - 9 * scale, cy - 5 * scale, cx + 9 * scale, cy + 5 * scale], fill=(247, 194, 52, 255), outline=(154, 102, 31, 200), width=1)
        base = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")

    # bubbles
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for _ in range(28):
        cx = int(rng.integers(0, w))
        cy = int(rng.integers(0, h))
        r = int(rng.integers(2, 8))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(190, 242, 236, int(rng.integers(35, 95))), width=1)
    base = Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")

    arr = np.asarray(base, dtype=np.float32)
    arr += rng.normal(0, 3.2, (h, w, 1))
    arr = _vignette(arr, strength=0.18)
    return np.clip(arr, 0, 255).astype(np.uint8)


def make_sample(
    kind: SampleKind = "thresholding",
) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
    """Return the grayscale thresholding image, optional RGB source, and display filename."""
    if kind == "segmentation":
        rgb = make_segmentation_sample()
        return to_gray_uint8(rgb), rgb, "sample_koi_garden.png"
    if kind == "thresholding":
        return make_thresholding_sample(), None, "sample_nocturne.png"
    raise ValueError(f"Unknown sample kind {kind!r}; choose 'thresholding' or 'segmentation'.")

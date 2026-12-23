"""Image preprocessing pipeline for OCR (deskew, denoise, contrast, binarize)."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import math
from typing import Any, Literal

try:
    from PIL import Image as _PILImage  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _PILImage = None


BinarizationMethod = Literal["otsu", "sauvola", "none"]


@dataclass
class GrayscaleImage:
    """Compact 8-bit grayscale image representation (row-major, 0=black, 255=white)."""

    width: int
    height: int
    pixels: bytearray
    dpi: int = 300

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Image dimensions must be positive")
        expected = self.width * self.height
        if len(self.pixels) != expected:
            raise ValueError(f"Expected {expected} pixels, got {len(self.pixels)}")

    def get(self, x: int, y: int) -> int:
        return self.pixels[y * self.width + x]

    def copy(self) -> GrayscaleImage:
        return GrayscaleImage(self.width, self.height, bytearray(self.pixels), self.dpi)

    def histogram(self) -> list[int]:
        hist = [0] * 256
        for value in self.pixels:
            hist[value] += 1
        return hist

    def to_pgm(self) -> bytes:
        header = f"P5\n{self.width} {self.height}\n255\n".encode("ascii")
        return header + bytes(self.pixels)

    @classmethod
    def from_pgm(cls, data: bytes, dpi: int = 300) -> GrayscaleImage:
        tokens: list[bytes] = []
        idx = 0
        length = len(data)
        while len(tokens) < 4 and idx < length:
            while idx < length and data[idx] in b" \t\r\n":
                idx += 1
            if idx < length and data[idx:idx + 1] == b"#":
                while idx < length and data[idx:idx + 1] != b"\n":
                    idx += 1
                continue
            start = idx
            while idx < length and data[idx] not in b" \t\r\n":
                idx += 1
            if start < idx:
                tokens.append(data[start:idx])
        if len(tokens) < 4 or tokens[0] != b"P5":
            raise ValueError("Invalid binary PGM (P5) payload")
        width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
        if maxval != 255:
            raise ValueError(f"Unsupported PGM maxval: {maxval}")
        pixel_start = idx + 1 if idx < length and data[idx] in b" \t\r\n" else idx
        pixel_bytes = data[pixel_start:pixel_start + width * height]
        return cls(width, height, bytearray(pixel_bytes), dpi=dpi)

    @classmethod
    def from_bytes(cls, data: bytes, dpi: int = 300) -> GrayscaleImage:
        if data.startswith(b"P5"):
            return cls.from_pgm(data, dpi=dpi)
        if _PILImage is None:
            raise RuntimeError("Pillow is required to decode non-PGM image bytes")
        with _PILImage.open(io.BytesIO(data)) as img:
            gray = img.convert("L")
            return cls(gray.width, gray.height, bytearray(gray.tobytes()), dpi=dpi)

    def to_png_bytes(self) -> bytes:
        if _PILImage is None:
            return self.to_pgm()
        img = _PILImage.frombytes("L", (self.width, self.height), bytes(self.pixels))
        buf = io.BytesIO()
        img.save(buf, format="PNG", dpi=(self.dpi, self.dpi))
        return buf.getvalue()


@dataclass
class PreprocessConfig:
    """Configuration controlling OCR image preprocessing stages."""

    contrast_stretch: bool = True
    contrast_clip_percent: float = 1.0
    denoise: bool = True
    deskew: bool = True
    max_skew_angle: float = 12.0
    skew_step: float = 0.5
    binarize: BinarizationMethod = "sauvola"
    sauvola_window: int = 15
    sauvola_k: float = 0.2
    remove_specks: bool = False
    trim_margins: bool = True
    margin_padding: int = 4
    border_fill: int = 255


@dataclass
class PreprocessMetrics:
    """Diagnostics produced by a preprocessing run."""

    original_size: tuple[int, int]
    final_size: tuple[int, int]
    skew_angle_deg: float = 0.0
    threshold_used: int | None = None
    foreground_ratio: float = 0.0
    steps_applied: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def contrast_stretch(image: GrayscaleImage, clip_percent: float = 1.0) -> GrayscaleImage:
    """Apply linear histogram stretching after clipping extreme percentiles."""
    total = image.width * image.height
    hist = image.histogram()
    clip = int(total * max(0.0, min(clip_percent, 25.0)) / 100.0)

    low = 0
    acc = 0
    for i, count in enumerate(hist):
        acc += count
        if acc > clip:
            low = i
            break

    high = 255
    acc = 0
    for i in range(255, -1, -1):
        acc += hist[i]
        if acc > clip:
            high = i
            break

    if high <= low:
        return image.copy()

    scale = 255.0 / (high - low)
    lut = bytes(0 if i <= low else 255 if i >= high else int(round((i - low) * scale)) for i in range(256))
    return GrayscaleImage(image.width, image.height, bytearray(lut[p] for p in image.pixels), image.dpi)


def median_denoise_3x3(image: GrayscaleImage) -> GrayscaleImage:
    """Remove salt-and-pepper noise using a 3x3 median filter."""
    w, h = image.width, image.height
    src = image.pixels
    out = bytearray(src)
    if w < 3 or h < 3:
        return GrayscaleImage(w, h, out, image.dpi)

    for y in range(1, h - 1):
        row = y * w
        row_up = row - w
        row_dn = row + w
        for x in range(1, w - 1):
            window = [
                src[row_up + x - 1], src[row_up + x], src[row_up + x + 1],
                src[row + x - 1], src[row + x], src[row + x + 1],
                src[row_dn + x - 1], src[row_dn + x], src[row_dn + x + 1],
            ]
            window.sort()
            out[row + x] = window[4]
    return GrayscaleImage(w, h, out, image.dpi)


def otsu_threshold(image: GrayscaleImage) -> int:
    """Compute optimal global binarization threshold using Otsu's method."""
    hist = image.histogram()
    total = image.width * image.height
    total_sum = sum(i * count for i, count in enumerate(hist))

    sum_bg = 0.0
    weight_bg = 0
    max_variance = -1.0
    best_thresh = 127

    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (total_sum - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > max_variance:
            max_variance = variance
            best_thresh = t
    return best_thresh


def binarize_otsu(image: GrayscaleImage) -> tuple[GrayscaleImage, int]:
    """Binarize image globally using Otsu's threshold."""
    thresh = otsu_threshold(image)
    out = bytearray(0 if p <= thresh else 255 for p in image.pixels)
    return GrayscaleImage(image.width, image.height, out, image.dpi), thresh


def binarize_sauvola(
    image: GrayscaleImage,
    window_size: int = 15,
    k: float = 0.2,
    r: float = 128.0,
) -> GrayscaleImage:
    """Adaptive local binarization using integral images for O(W*H) Sauvola thresholding."""
    w, h = image.width, image.height
    win = max(3, window_size | 1)
    half = win // 2
    stride = w + 1

    integral = [0] * ((w + 1) * (h + 1))
    integral_sq = [0] * ((w + 1) * (h + 1))
    src = image.pixels

    for y in range(h):
        row_sum = 0
        row_sq_sum = 0
        src_row = y * w
        dst_row = (y + 1) * stride
        prev_row = y * stride
        for x in range(w):
            val = src[src_row + x]
            row_sum += val
            row_sq_sum += val * val
            integral[dst_row + x + 1] = integral[prev_row + x + 1] + row_sum
            integral_sq[dst_row + x + 1] = integral_sq[prev_row + x + 1] + row_sq_sum

    out = bytearray(w * h)
    for y in range(h):
        y0 = max(0, y - half)
        y1 = min(h, y + half + 1)
        r0 = y0 * stride
        r1 = y1 * stride
        out_row = y * w
        for x in range(w):
            x0 = max(0, x - half)
            x1 = min(w, x + half + 1)
            area = (x1 - x0) * (y1 - y0)
            s = integral[r1 + x1] - integral[r0 + x1] - integral[r1 + x0] + integral[r0 + x0]
            sq = (
                integral_sq[r1 + x1]
                - integral_sq[r0 + x1]
                - integral_sq[r1 + x0]
                + integral_sq[r0 + x0]
            )
            mean = s / area
            variance = max(0.0, (sq / area) - (mean * mean))
            std = math.sqrt(variance)
            threshold = mean * (1.0 + k * ((std / r) - 1.0))
            out[out_row + x] = 0 if src[out_row + x] <= threshold else 255

    return GrayscaleImage(w, h, out, image.dpi)


def morphological_open_3x3(image: GrayscaleImage) -> GrayscaleImage:
    """Remove isolated dark specks from a binary image (erode then dilate ink)."""
    w, h = image.width, image.height

    def _op(src: bytearray, mode: str) -> bytearray:
        dst = bytearray(src)
        for y in range(1, h - 1):
            row = y * w
            for x in range(1, w - 1):
                vals = (
                    src[row - w + x - 1], src[row - w + x], src[row - w + x + 1],
                    src[row + x - 1], src[row + x], src[row + x + 1],
                    src[row + w + x - 1], src[row + w + x], src[row + w + x + 1],
                )
                # Ink is 0: erosion shrinks ink (max), dilation expands ink (min).
                dst[row + x] = max(vals) if mode == "erode" else min(vals)
        return dst

    eroded = _op(image.pixels, "erode")
    opened = _op(eroded, "dilate")
    return GrayscaleImage(w, h, opened, image.dpi)


def rotate_image(image: GrayscaleImage, angle_deg: float, fill: int = 255) -> GrayscaleImage:
    """Rotate image around its center using bilinear interpolation."""
    if abs(angle_deg) < 1e-3:
        return image.copy()
    w, h = image.width, image.height
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    src = image.pixels
    out = bytearray([fill]) * (w * h)

    for y in range(h):
        dy = y - cy
        row = y * w
        for x in range(w):
            dx = x - cx
            sx = cos_a * dx + sin_a * dy + cx
            sy = -sin_a * dx + cos_a * dy + cy
            ix = int(math.floor(sx))
            iy = int(math.floor(sy))
            if 0 <= ix < w - 1 and 0 <= iy < h - 1:
                fx = sx - ix
                fy = sy - iy
                p00 = src[iy * w + ix]
                p10 = src[iy * w + ix + 1]
                p01 = src[(iy + 1) * w + ix]
                p11 = src[(iy + 1) * w + ix + 1]
                val = (
                    p00 * (1.0 - fx) * (1.0 - fy)
                    + p10 * fx * (1.0 - fy)
                    + p01 * (1.0 - fx) * fy
                    + p11 * fx * fy
                )
                out[row + x] = max(0, min(255, int(round(val))))
    return GrayscaleImage(w, h, out, image.dpi)


def estimate_skew_angle(
    image: GrayscaleImage,
    max_angle: float = 12.0,
    step: float = 0.5,
) -> float:
    """Estimate document skew angle by maximizing horizontal projection variance."""
    w, h = image.width, image.height
    thresh = otsu_threshold(image)
    ink_points: list[tuple[float, float]] = []
    stride = max(1, int(math.sqrt((w * h) / 6000)))
    cx = w / 2.0
    cy = h / 2.0

    for y in range(0, h, stride):
        row = y * w
        for x in range(0, w, stride):
            if image.pixels[row + x] <= thresh:
                ink_points.append((x - cx, y - cy))

    if len(ink_points) < 20:
        return 0.0

    bins_count = max(16, h // stride)
    best_angle = 0.0
    best_score = -1.0
    steps = int(round((2.0 * max_angle) / step)) + 1

    for i in range(steps):
        angle = -max_angle + i * step
        rad = math.radians(angle)
        sin_a = math.sin(rad)
        cos_a = math.cos(rad)
        profile = [0] * bins_count
        for dx, dy in ink_points:
            ry = -sin_a * dx + cos_a * dy + cy
            idx = int(ry / stride)
            if 0 <= idx < bins_count:
                profile[idx] += 1
        score = sum((profile[j + 1] - profile[j]) ** 2 for j in range(bins_count - 1))
        if score > best_score:
            best_score = score
            best_angle = angle
    return best_angle


def trim_margins(image: GrayscaleImage, padding: int = 4, threshold: int = 240) -> GrayscaleImage:
    """Crop empty white margins around foreground ink content."""
    w, h = image.width, image.height
    min_x, min_y = w, h
    max_x, max_y = -1, -1
    src = image.pixels

    for y in range(h):
        row = y * w
        for x in range(w):
            if src[row + x] < threshold:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y

    if max_x < min_x or max_y < min_y:
        return image.copy()

    x0 = max(0, min_x - padding)
    y0 = max(0, min_y - padding)
    x1 = min(w, max_x + 1 + padding)
    y1 = min(h, max_y + 1 + padding)
    new_w = x1 - x0
    new_h = y1 - y0
    out = bytearray(new_w * new_h)
    for y in range(new_h):
        src_start = (y0 + y) * w + x0
        dst_start = y * new_w
        out[dst_start:dst_start + new_w] = src[src_start:src_start + new_w]
    return GrayscaleImage(new_w, new_h, out, image.dpi)


class ImagePreprocessor:
    """Configurable OCR preprocessing pipeline."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()

    def process(self, image: GrayscaleImage) -> tuple[GrayscaleImage, PreprocessMetrics]:
        """Run all enabled preprocessing stages and return the enhanced image + metrics."""
        cfg = self.config
        metrics = PreprocessMetrics(
            original_size=(image.width, image.height),
            final_size=(image.width, image.height),
        )
        current = image.copy()

        if cfg.contrast_stretch:
            current = contrast_stretch(current, cfg.contrast_clip_percent)
            metrics.steps_applied.append("contrast_stretch")

        if cfg.denoise:
            current = median_denoise_3x3(current)
            metrics.steps_applied.append("median_denoise_3x3")

        if cfg.deskew:
            skew = estimate_skew_angle(current, cfg.max_skew_angle, cfg.skew_step)
            metrics.skew_angle_deg = skew
            if abs(skew) >= cfg.skew_step:
                current = rotate_image(current, -skew, fill=cfg.border_fill)
                metrics.steps_applied.append(f"deskew({-skew:.2f})")

        if cfg.binarize == "otsu":
            current, thresh = binarize_otsu(current)
            metrics.threshold_used = thresh
            metrics.steps_applied.append("binarize_otsu")
        elif cfg.binarize == "sauvola":
            current = binarize_sauvola(current, cfg.sauvola_window, cfg.sauvola_k)
            metrics.steps_applied.append("binarize_sauvola")

        if cfg.remove_specks and cfg.binarize != "none":
            current = morphological_open_3x3(current)
            metrics.steps_applied.append("morphological_open_3x3")

        if cfg.trim_margins:
            current = trim_margins(current, padding=cfg.margin_padding)
            metrics.steps_applied.append("trim_margins")

        ink_count = sum(1 for p in current.pixels if p < 128)
        metrics.foreground_ratio = ink_count / max(1, len(current.pixels))
        metrics.final_size = (current.width, current.height)
        return current, metrics

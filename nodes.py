"""Image watermark nodes for ComfyUI.

The watermark is placed with a nine-way anchor system (plus an arbitrary
percentage position).  Sizing is relative to the target image by default and
is always constrained to the space inside the configured margins, so the same
graph works for landscape, portrait, square, and extreme aspect ratios without
stretching or cropping the watermark.

Tensor conventions match ComfyUI:
    IMAGE : [B, H, W, C], float in [0, 1]
    MASK  : [B, H, W],    float in [0, 1]

The loader in this package returns an *opacity* mask (1 = visible), which is
the opposite of the mask returned by ComfyUI's built-in LoadImage node
(1 = transparent).  Set ``invert_mask`` when plugging a built-in LoadImage mask
into the watermark node.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

try:  # ComfyUI provides this module; the compositor itself does not need it.
    import folder_paths
except ImportError:  # pragma: no cover - useful for standalone unit tests
    folder_paths = None


POSITIONS = [
    "top_left",
    "top_center",
    "top_right",
    "middle_left",
    "center",
    "middle_right",
    "bottom_left",
    "bottom_center",
    "bottom_right",
    "custom",
]

SIZE_MODES = ["relative", "original"]

REFERENCES = ["width", "height", "shorter_side", "longer_side"]

MARGIN_UNITS = ["percent", "pixels"]

IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".gif",
    ".tif",
    ".tiff",
    ".avif",
)


# ---------------------------------------------------------------------------
# tensor helpers
# ---------------------------------------------------------------------------


def _as_image_batch(image: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.is_tensor(image):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(image)!r}")
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4:
        raise ValueError(
            f"{name} must have shape [B, H, W, C]; got {tuple(image.shape)}"
        )
    if image.shape[-1] < 3:
        raise ValueError(
            f"{name} must have at least 3 channels (RGB); got {image.shape[-1]}"
        )
    if image.shape[1] < 1 or image.shape[2] < 1:
        raise ValueError(f"{name} has an empty spatial dimension: {tuple(image.shape)}")
    if image.shape[0] < 1:
        raise ValueError(f"{name} has an empty batch: {tuple(image.shape)}")
    return image


def _as_mask_batch(mask: torch.Tensor, name: str) -> torch.Tensor:
    """Return a float mask shaped [B, 1, H, W]."""
    if not torch.is_tensor(mask):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(mask)!r}")
    if mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        mask = mask.unsqueeze(1)
    elif mask.ndim == 4:
        if mask.shape[1] == 1:
            pass
        elif mask.shape[-1] == 1:
            mask = mask.movedim(-1, 1)
        else:
            raise ValueError(
                f"{name} must be a single-channel mask; got shape {tuple(mask.shape)}"
            )
    else:
        raise ValueError(
            f"{name} must have 2, 3, or 4 dimensions; got {tuple(mask.shape)}"
        )
    if mask.shape[0] < 1:
        raise ValueError(f"{name} has an empty batch: {tuple(mask.shape)}")
    return mask.to(dtype=torch.float32)


def _match_batch(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Broadcast, repeat, or trim a tensor along its batch dimension."""
    current = tensor.shape[0]
    if current == batch_size:
        return tensor
    if current == 1:
        return tensor.expand(batch_size, *tensor.shape[1:])
    if current < batch_size:
        repeats = (batch_size + current - 1) // current
        return tensor.repeat(repeats, *([1] * (tensor.ndim - 1)))[:batch_size]
    return tensor[:batch_size]


def _resize_mask(mask: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if mask.shape[-2] == height and mask.shape[-1] == width:
        return mask
    resized = F.interpolate(
        mask, size=(height, width), mode="bilinear", align_corners=False
    )
    return resized.clamp(0.0, 1.0)


def _premultiplied_resize(
    rgb: torch.Tensor, alpha: torch.Tensor, out_h: int, out_w: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize straight-alpha RGB without dark/light fringes.

    RGB is premultiplied before interpolation and kept premultiplied for the
    final ``dst * (1 - a) + src`` blend.  This is important for logos with
    transparent backgrounds: resizing straight RGBA often pulls the hidden
    black/white RGB values into the visible edge pixels.
    """
    in_h, in_w = rgb.shape[1], rgb.shape[2]
    premultiplied = rgb * alpha

    if in_h == out_h and in_w == out_w:
        return premultiplied.clamp(0.0, 1.0), alpha.clamp(0.0, 1.0)

    stacked = torch.cat((premultiplied, alpha), dim=-1)
    stacked = stacked.permute(0, 3, 1, 2)
    antialias = out_h < in_h or out_w < in_w
    try:
        stacked = F.interpolate(
            stacked,
            size=(out_h, out_w),
            mode="bicubic",
            align_corners=False,
            antialias=antialias,
        )
    except (RuntimeError, NotImplementedError):
        # Some accelerator backends do not implement antialiased bicubic.
        stacked = F.interpolate(
            stacked,
            size=(out_h, out_w),
            mode="bicubic",
            align_corners=False,
        )
    stacked = stacked.clamp(0.0, 1.0)

    resized_alpha = stacked[:, 3:4]
    resized_premultiplied = torch.minimum(stacked[:, 0:3], resized_alpha)
    return (
        resized_premultiplied.permute(0, 2, 3, 1).contiguous(),
        resized_alpha.permute(0, 2, 3, 1).contiguous(),
    )


def _fit_size(
    desired_w: float, desired_h: float, max_w: int, max_h: int
) -> tuple[int, int]:
    """Round to pixels and shrink while preserving aspect ratio if needed."""
    desired_w = max(1, int(round(desired_w)))
    desired_h = max(1, int(round(desired_h)))

    if desired_w <= max_w and desired_h <= max_h:
        return desired_w, desired_h

    scale = min(max_w / desired_w, max_h / desired_h)
    width = max(1, int(round(desired_w * scale)))
    height = max(1, int(round(desired_h * scale)))

    # Guard against independent rounding pushing a dimension over the limit.
    if width > max_w:
        width = max_w
        height = max(1, int(round(width * desired_h / desired_w)))
    if height > max_h:
        height = max_h
        width = max(1, int(round(height * desired_w / desired_h)))

    return min(width, max_w), min(height, max_h)


_NAMED_COLORS = {
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
}


def _parse_color(value: str, field_name: str) -> tuple[float, float, float]:
    """Parse ``#RRGGBB``, ``#RGB``, ``black``, or ``white`` into RGB floats."""
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a color string, got {type(value)!r}")

    text = value.strip().lower()
    if text in _NAMED_COLORS:
        return _NAMED_COLORS[text]

    if text.startswith("#"):
        text = text[1:]
    if len(text) == 3:
        text = "".join(character * 2 for character in text)
    if len(text) != 6 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(
            f"{field_name} must be a hex color such as '#000000' or '#FFFFFF'; "
            f"got {value!r}"
        )
    return tuple(int(text[index : index + 2], 16) / 255.0 for index in (0, 2, 4))


def _pick_auto_color(
    target_region: torch.Tensor,
    alpha: torch.Tensor,
    threshold: float,
    on_light_color: tuple[float, float, float],
    on_dark_color: tuple[float, float, float],
) -> torch.Tensor:
    """Choose one watermark color per batch item from the covered background.

    Only pixels where the watermark is actually visible contribute to the
    average, so transparent padding around a logo does not skew the result.
    """
    luminance = (
        target_region[..., 0] * 0.2126
        + target_region[..., 1] * 0.7152
        + target_region[..., 2] * 0.0722
    )
    weights = alpha[..., 0].clamp(0.0, 1.0)
    weight_sum = weights.sum(dim=(1, 2))
    mean_luminance = (luminance * weights).sum(dim=(1, 2)) / weight_sum.clamp_min(
        1e-6
    )
    use_light_color = mean_luminance >= threshold

    light = torch.tensor(
        on_light_color, dtype=torch.float32, device=target_region.device
    ).view(1, 1, 1, 3)
    dark = torch.tensor(
        on_dark_color, dtype=torch.float32, device=target_region.device
    ).view(1, 1, 1, 3)
    return torch.where(use_light_color.view(-1, 1, 1, 1), light, dark)


# ---------------------------------------------------------------------------
# compositor
# ---------------------------------------------------------------------------


def apply_watermark(
    image: torch.Tensor,
    watermark: torch.Tensor,
    position: str = "bottom_right",
    size_mode: str = "relative",
    size_percent: float = 20.0,
    reference: str = "width",
    margin_x: float = 2.0,
    margin_y: float = 2.0,
    margin_unit: str = "percent",
    opacity: float = 1.0,
    custom_x: float = 50.0,
    custom_y: float = 50.0,
    watermark_mask: Optional[torch.Tensor] = None,
    invert_mask: bool = False,
    auto_color: bool = False,
    on_light_color: str = "#000000",
    on_dark_color: str = "#FFFFFF",
    auto_threshold: float = 0.5,
) -> torch.Tensor:
    """Composite ``watermark`` onto every image in ``image``.

    Parameters are documented by ``ImageWatermark.INPUT_TYPES``.  The function
    is deliberately free of ComfyUI model-management calls so it can be tested
    on CPU and reused by other nodes.

    When ``auto_color`` is true, the watermark is recolored per target image:
    bright covered areas use ``on_light_color`` and dark areas use
    ``on_dark_color``.  The decision uses alpha-weighted average luminance.
    """
    if position not in POSITIONS:
        raise ValueError(f"Unknown position {position!r}; expected one of {POSITIONS}")
    if size_mode not in SIZE_MODES:
        raise ValueError(f"Unknown size_mode {size_mode!r}; expected {SIZE_MODES}")
    if reference not in REFERENCES:
        raise ValueError(f"Unknown reference {reference!r}; expected {REFERENCES}")
    if margin_unit not in MARGIN_UNITS:
        raise ValueError(
            f"Unknown margin_unit {margin_unit!r}; expected {MARGIN_UNITS}"
        )

    target = _as_image_batch(image, "image")
    mark = _as_image_batch(watermark, "watermark")

    batch_size = target.shape[0]
    target_h, target_w = int(target.shape[1]), int(target.shape[2])
    mark_h, mark_w = int(mark.shape[1]), int(mark.shape[2])

    device = target.device
    mark = _match_batch(mark, batch_size).to(device=device, dtype=torch.float32)
    mark_rgb = mark[..., :3].clamp(0.0, 1.0)

    # --- opacity ---------------------------------------------------------
    if watermark_mask is None:
        alpha = torch.ones(
            (batch_size, mark_h, mark_w, 1), dtype=torch.float32, device=device
        )
    else:
        alpha = _as_mask_batch(watermark_mask, "watermark_mask")
        alpha = _match_batch(alpha, batch_size).to(device=device)
        alpha = _resize_mask(alpha, mark_h, mark_w)
        if invert_mask:
            alpha = 1.0 - alpha
        alpha = alpha.permute(0, 2, 3, 1).clamp(0.0, 1.0)

    alpha = (alpha * float(opacity)).clamp(0.0, 1.0)

    # --- margins ---------------------------------------------------------
    if margin_unit == "percent":
        resolved_margin_x = target_w * max(0.0, float(margin_x)) / 100.0
        resolved_margin_y = target_h * max(0.0, float(margin_y)) / 100.0
    else:
        resolved_margin_x = max(0.0, float(margin_x))
        resolved_margin_y = max(0.0, float(margin_y))

    # Leave at least one pixel for the watermark even if the margins are huge.
    resolved_margin_x = min(resolved_margin_x, max(0.0, (target_w - 1) / 2.0))
    resolved_margin_y = min(resolved_margin_y, max(0.0, (target_h - 1) / 2.0))
    max_w = max(1, int(math.floor(target_w - 2.0 * resolved_margin_x)))
    max_h = max(1, int(math.floor(target_h - 2.0 * resolved_margin_y)))

    # --- desired size ----------------------------------------------------
    if size_mode == "original":
        desired_w, desired_h = float(mark_w), float(mark_h)
    else:
        percent = max(0.0, float(size_percent)) / 100.0
        if reference == "width":
            desired_w = target_w * percent
            desired_h = desired_w * mark_h / mark_w
        elif reference == "height":
            desired_h = target_h * percent
            desired_w = desired_h * mark_w / mark_h
        elif reference == "shorter_side":
            base = min(target_w, target_h)
            desired_w = base * percent
            desired_h = desired_w * mark_h / mark_w
        else:  # longer_side
            base = max(target_w, target_h)
            desired_w = base * percent
            desired_h = desired_w * mark_h / mark_w

    out_w, out_h = _fit_size(desired_w, desired_h, max_w, max_h)

    # --- anchor ----------------------------------------------------------
    left = resolved_margin_x
    top = resolved_margin_y
    right = target_w - out_w - resolved_margin_x
    bottom = target_h - out_h - resolved_margin_y
    center_x = (target_w - out_w) / 2.0
    center_y = (target_h - out_h) / 2.0

    if position == "top_left":
        x, y = left, top
    elif position == "top_center":
        x, y = center_x, top
    elif position == "top_right":
        x, y = right, top
    elif position == "middle_left":
        x, y = left, center_y
    elif position == "center":
        x, y = center_x, center_y
    elif position == "middle_right":
        x, y = right, center_y
    elif position == "bottom_left":
        x, y = left, bottom
    elif position == "bottom_center":
        x, y = center_x, bottom
    elif position == "bottom_right":
        x, y = right, bottom
    else:  # custom: percentage of the free travel, always inside the image
        x = (target_w - out_w) * min(max(float(custom_x), 0.0), 100.0) / 100.0
        y = (target_h - out_h) * min(max(float(custom_y), 0.0), 100.0) / 100.0

    x = int(round(min(max(x, 0.0), float(target_w - out_w))))
    y = int(round(min(max(y, 0.0), float(target_h - out_h))))

    # --- resize and blend ------------------------------------------------
    premultiplied, alpha = _premultiplied_resize(mark_rgb, alpha, out_h, out_w)

    if auto_color:
        threshold = min(max(float(auto_threshold), 0.0), 1.0)
        light_color = _parse_color(on_light_color, "on_light_color")
        dark_color = _parse_color(on_dark_color, "on_dark_color")
        background = target[:, y : y + out_h, x : x + out_w, :3].to(torch.float32)
        chosen_color = _pick_auto_color(
            background, alpha, threshold, light_color, dark_color
        )
        premultiplied = chosen_color * alpha

    output = target.clone()
    region = output[:, y : y + out_h, x : x + out_w, :3]
    region_float = region.to(torch.float32)
    blended = region_float * (1.0 - alpha) + premultiplied
    output[:, y : y + out_h, x : x + out_w, :3] = blended.to(dtype=output.dtype)
    return output


# ---------------------------------------------------------------------------
# ComfyUI nodes
# ---------------------------------------------------------------------------


class LoadWatermarkImage:
    """Load an image and expose its real alpha as a 1 = visible mask."""

    CATEGORY = "image/watermark"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("watermark", "alpha")
    FUNCTION = "load_image"
    DESCRIPTION = (
        "加载水印图片（PNG 透明通道会被保留）。alpha 输出中 1 = 可见，"
        "与 ComfyUI 原生 LoadImage 的 MASK 相反。"
    )
    OUTPUT_TOOLTIPS = (
        "RGB 水印图片 [1, H, W, 3]。",
        "不透明度遮罩 [1, H, W]，1 = 可见。",
    )
    SEARCH_ALIASES = ["watermark", "logo", "watermark loader", "水印"]

    @classmethod
    def INPUT_TYPES(cls):
        if folder_paths is None:  # pragma: no cover
            raise RuntimeError("folder_paths is unavailable outside ComfyUI")

        input_dir = folder_paths.get_input_directory()
        files = [
            name
            for name in os.listdir(input_dir)
            if os.path.isfile(os.path.join(input_dir, name))
        ]

        filter_files = getattr(folder_paths, "filter_files_content_types", None)
        if callable(filter_files):
            files = filter_files(files, ["image"])
        else:  # pragma: no cover - compatibility with older ComfyUI
            files = [
                name
                for name in files
                if name.lower().endswith(IMAGE_EXTENSIONS)
            ]

        return {
            "required": {
                "image": (
                    sorted(files),
                    {
                        "image_upload": True,
                        "tooltip": "从 ComfyUI/input 目录选择水印图片，或点击上传。",
                    },
                )
            }
        }

    def load_image(self, image: str):
        image_path = folder_paths.get_annotated_filepath(image)
        with Image.open(image_path) as source:
            source = ImageOps.exif_transpose(source)
            try:
                source.seek(0)
            except EOFError:
                pass
            rgba = source.convert("RGBA")
            array = np.array(rgba, dtype=np.float32, copy=True) / 255.0

        rgb = torch.from_numpy(array[..., :3].copy()).unsqueeze(0)
        alpha = torch.from_numpy(array[..., 3].copy()).unsqueeze(0)

        filename, subfolder = self._preview_location(image_path)
        preview = {
            "ui": {
                "images": [
                    {
                        "filename": filename,
                        "subfolder": subfolder,
                        "type": "input",
                    }
                ]
            },
            "result": (rgb, alpha),
        }
        return preview

    @staticmethod
    def _preview_location(image_path: str):
        input_dir = os.path.abspath(folder_paths.get_input_directory())
        absolute = os.path.abspath(image_path)
        try:
            if os.path.commonpath([input_dir, absolute]) == input_dir:
                relative = os.path.relpath(absolute, input_dir)
                return (
                    os.path.basename(relative),
                    os.path.dirname(relative).replace("\\", "/"),
                )
        except ValueError:
            pass
        return os.path.basename(absolute), ""

    @classmethod
    def IS_CHANGED(cls, image: str):
        image_path = folder_paths.get_annotated_filepath(image)
        digest = hashlib.sha256()
        with open(image_path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, image: str):
        try:
            exists = folder_paths.exists_annotated_filepath(image)
        except AttributeError:  # pragma: no cover - older ComfyUI
            exists = os.path.isfile(folder_paths.get_annotated_filepath(image))
        if not exists:
            return f"Invalid watermark image: {image}"
        return True


class ImageWatermark:
    """Position and size an image watermark on any target aspect ratio."""

    CATEGORY = "image/watermark"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply"
    DESCRIPTION = (
        "把水印图片放到目标图片的九宫格位置或自定义百分比位置。"
        "水印尺寸可相对目标宽度/高度/短边/长边缩放，并会自动限制在边距内，"
        "适用于横图、竖图、方图和超宽图，不会拉伸或裁切水印。"
        "开启自动双色后，会根据水印覆盖区域的平均亮度在亮/暗两种水印颜色之间切换。"
    )
    OUTPUT_TOOLTIPS = ("添加水印后的图片。",)
    SEARCH_ALIASES = [
        "watermark",
        "logo",
        "overlay",
        "brand",
        "auto color",
        "contrast",
        "水印",
        "自动水印",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": (
                    "IMAGE",
                    {"tooltip": "目标图片（任意画幅，支持批次）。"},
                ),
                "watermark": (
                    "IMAGE",
                    {"tooltip": "水印图片，通常连接“加载水印图片”的 watermark 输出。"},
                ),
                "position": (
                    POSITIONS,
                    {
                        "default": "bottom_right",
                        "tooltip": (
                            "九宫格位置。custom 使用 custom_x / custom_y 百分比。"
                        ),
                    },
                ),
                "size_mode": (
                    SIZE_MODES,
                    {
                        "default": "relative",
                        "tooltip": (
                            "relative = 按目标尺寸百分比缩放；original = 使用水印原始像素。"
                            "两种模式下水印过大时都会自动等比缩小到边距以内。"
                        ),
                    },
                ),
                "size_percent": (
                    "FLOAT",
                    {
                        "default": 20.0,
                        "min": 0.1,
                        "max": 200.0,
                        "step": 0.1,
                        "tooltip": "水印大小（百分比），仅在 relative 模式使用。",
                    },
                ),
                "reference": (
                    REFERENCES,
                    {
                        "default": "width",
                        "tooltip": (
                            "百分比参照：width=目标宽度，height=目标高度，"
                            "shorter_side=短边，longer_side=长边。水印始终保持原始宽高比。"
                        ),
                    },
                ),
                "margin_x": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.0,
                        "max": 8192.0,
                        "step": 0.1,
                        "tooltip": "左右边距；单位由 margin_unit 决定。",
                    },
                ),
                "margin_y": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.0,
                        "max": 8192.0,
                        "step": 0.1,
                        "tooltip": "上下边距；单位由 margin_unit 决定。",
                    },
                ),
                "margin_unit": (
                    MARGIN_UNITS,
                    {
                        "default": "percent",
                        "tooltip": (
                            "percent = 水平边距按目标宽度、垂直边距按目标高度取百分比；"
                            "pixels = 绝对像素。"
                        ),
                    },
                ),
                "opacity": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "水印整体不透明度。",
                    },
                ),
                "custom_x": (
                    "FLOAT",
                    {
                        "default": 50.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "tooltip": (
                            "仅 position=custom 时使用。0=左边缘，100=右边缘；"
                            "按水印可移动范围计算，因此不会超出画面。"
                        ),
                    },
                ),
                "custom_y": (
                    "FLOAT",
                    {
                        "default": 50.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "tooltip": (
                            "仅 position=custom 时使用。0=上边缘，100=下边缘；"
                            "按水印可移动范围计算，因此不会超出画面。"
                        ),
                    },
                ),
                "invert_mask": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "反相遮罩",
                        "label_off": "正常遮罩",
                        "tooltip": (
                            "默认 1=可见（本插件 loader 的 alpha 输出）。"
                            "如果连接 ComfyUI 原生 LoadImage 的 MASK（1=透明），请开启。"
                        ),
                    },
                ),
                "auto_color": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "label_on": "自动双色",
                        "label_off": "保持原色",
                        "tooltip": (
                            "开启后根据水印覆盖区域的平均亮度自动换色："
                            "亮背景用 on_light_color，暗背景用 on_dark_color。"
                            "适合单色/透明 Logo；会替换水印 RGB，只保留 alpha 形状。"
                        ),
                    },
                ),
                "on_light_color": (
                    "STRING",
                    {
                        "default": "#000000",
                        "multiline": False,
                        "tooltip": (
                            "背景较亮时使用的水印颜色。支持 #RRGGBB、#RGB、black、white。"
                            "仅在 auto_color 开启时生效。"
                        ),
                    },
                ),
                "on_dark_color": (
                    "STRING",
                    {
                        "default": "#FFFFFF",
                        "multiline": False,
                        "tooltip": (
                            "背景较暗时使用的水印颜色。支持 #RRGGBB、#RGB、black、white。"
                            "仅在 auto_color 开启时生效。"
                        ),
                    },
                ),
                "auto_threshold": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": (
                            "亮度阈值：平均亮度 >= 该值视为亮背景，使用 on_light_color；"
                            "否则使用 on_dark_color。"
                        ),
                    },
                ),
            },
            "optional": {
                "watermark_mask": (
                    "MASK",
                    {
                        "tooltip": (
                            "不透明度遮罩，1=可见。不连接则水印完全不透明。"
                            "支持与目标图片相同或不同的批次大小。"
                        )
                    },
                )
            },
        }

    def apply(
        self,
        image: torch.Tensor,
        watermark: torch.Tensor,
        position: str,
        size_mode: str,
        size_percent: float,
        reference: str,
        margin_x: float,
        margin_y: float,
        margin_unit: str,
        opacity: float,
        custom_x: float,
        custom_y: float,
        invert_mask: bool,
        auto_color: bool = False,
        on_light_color: str = "#000000",
        on_dark_color: str = "#FFFFFF",
        auto_threshold: float = 0.5,
        watermark_mask: Optional[torch.Tensor] = None,
    ):
        with torch.no_grad():
            return (
                apply_watermark(
                    image=image,
                    watermark=watermark,
                    position=position,
                    size_mode=size_mode,
                    size_percent=size_percent,
                    reference=reference,
                    margin_x=margin_x,
                    margin_y=margin_y,
                    margin_unit=margin_unit,
                    opacity=opacity,
                    custom_x=custom_x,
                    custom_y=custom_y,
                    watermark_mask=watermark_mask,
                    invert_mask=invert_mask,
                    auto_color=auto_color,
                    on_light_color=on_light_color,
                    on_dark_color=on_dark_color,
                    auto_threshold=auto_threshold,
                ),
            )


NODE_CLASS_MAPPINGS = {
    "LoadWatermarkImage": LoadWatermarkImage,
    "ImageWatermark": ImageWatermark,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadWatermarkImage": "加载水印图片 / Load Watermark",
    "ImageWatermark": "图像水印 / Image Watermark",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "apply_watermark",
]

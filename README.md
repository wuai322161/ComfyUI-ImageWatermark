# ComfyUI Image Watermark

一个轻量、无额外依赖的 ComfyUI 图片水印插件：加载带透明通道的水印图片，把它放到目标图片的九宫格位置或任意自定义位置，并可自动切换黑色/白色水印。

**同一套参数可用于横图、竖图、方图、超宽图和长图**。水印会按目标尺寸等比缩放，并被限制在边距以内，不会拉伸、不会裁切，也不会跑出画面。

![九宫格位置](docs/positions_grid.jpg)

![不同画幅](docs/aspect_ratios.jpg)

![自动双色](docs/auto_contrast.jpg)

## 功能

- **加载水印**：保留 PNG 透明通道，也支持 palette 透明、GIF 首帧、EXIF 方向。
- **九宫格定位**：左上、上中、右上、左中、中心、右中、左下、下中、右下。
- **自定义位置**：`position=custom` 后用百分比精调，0–100 对应水印可移动范围的两端。
- **任意画幅**：位置根据目标图片实际宽高和水印实际尺寸计算；尺寸可相对目标宽度、高度、短边或长边缩放。
- **自动适配**：水印比可用区域大时自动等比缩小到边距内，始终完整可见。
- **自动双色**：根据水印覆盖区域的平均亮度，自动切换亮/暗两种水印颜色；纯白区域自动用黑水印，纯黑区域自动用白水印。
- **透明边缘干净**：预乘 alpha 缩放，避免透明 PNG 缩放后出现黑边/白边。
- **批次支持**：目标图和水印可以是 batch；单张水印会自动广播到整个 batch，自动双色会逐张判断。
- **可选控件**：整体不透明度、独立 X/Y 边距、像素或百分比边距、外部遮罩。

## 安装

1. 把整个 `ComfyUI-ImageWatermark` 文件夹放入：

   ```text
   ComfyUI/custom_nodes/ComfyUI-ImageWatermark
   ```

2. 重启 ComfyUI。
3. 在节点菜单 `image/watermark` 下找到两个节点：

   - **加载水印图片 / Load Watermark**
   - **图像水印 / Image Watermark**

不需要手动安装额外依赖；插件使用 ComfyUI 自带的 `torch`、`Pillow` 和 `numpy`。

<details>
<summary>Windows 路径示例</summary>

```text
E:\AI\ComfyUI-aki-v3\ComfyUI\custom_nodes\ComfyUI-ImageWatermark
```

最终目录中应直接看到 `__init__.py`、`nodes.py`，不要再套一层同名文件夹。

</details>

## 快速接线

```text
LoadImage（目标图） ───────────────────────────┐
                                                ├── Image Watermark ── SaveImage
Load Watermark（水印图） ── watermark ──────────┤
                          └─ alpha ── watermark_mask（可选）
```

最小用法：

1. `LoadImage` 加载目标图片。
2. `Load Watermark` 选择/上传水印图片。
3. 把水印节点的 `watermark` 接到 `Image Watermark` 的 `watermark`。
4. 把水印节点的 `alpha` 接到 `watermark_mask`（透明背景必需；不接则按不透明矩形处理）。
5. 选择 `position`，例如 `bottom_right`，然后 `SaveImage`。
6. 如需自动黑白切换，开启 `auto_color`，默认 `on_light_color=#000000`、`on_dark_color=#FFFFFF` 即可。

> 水印节点的 `alpha` 输出是 **1 = 可见**。
> ComfyUI 原生 `LoadImage` 的 `MASK` 是 **1 = 透明**，两者相反。如果你用原生 `LoadImage` 加载水印，请连接它的 `MASK` 并开启 `invert_mask`。

## 节点说明

### 加载水印图片 / Load Watermark

| 输入 | 说明 |
| --- | --- |
| `image` | 从 `ComfyUI/input` 选择图片，或点击上传 |

| 输出 | 说明 |
| --- | --- |
| `watermark` | RGB 水印图片，`IMAGE` |
| `alpha` | 不透明度遮罩，`MASK`，**1 = 可见** |

### 图像水印 / Image Watermark

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `image` | — | 目标图片，任意画幅，支持 batch |
| `watermark` | — | 水印图片 |
| `position` | `bottom_right` | 九宫格位置或 `custom` |
| `size_mode` | `relative` | `relative` 按目标尺寸百分比；`original` 用原始像素 |
| `size_percent` | `20.0` | 相对尺寸百分比，仅 `relative` 模式使用 |
| `reference` | `width` | 百分比的参照边：`width` / `height` / `shorter_side` / `longer_side` |
| `margin_x` | `2.0` | 左右边距 |
| `margin_y` | `2.0` | 上下边距 |
| `margin_unit` | `percent` | `percent` 或 `pixels` |
| `opacity` | `1.0` | 水印整体不透明度，0–1 |
| `custom_x` | `50.0` | 仅 `custom` 位置使用，0=左，100=右 |
| `custom_y` | `50.0` | 仅 `custom` 位置使用，0=上，100=下 |
| `invert_mask` | `false` | 把遮罩反相，用于原生 `LoadImage` 的 MASK |
| `auto_color` | `false` | 开启自动双色：按水印覆盖区域的平均亮度切换颜色 |
| `on_light_color` | `#000000` | 亮背景时使用的水印颜色，支持 `#RRGGBB`、`#RGB`、`black`、`white` |
| `on_dark_color` | `#FFFFFF` | 暗背景时使用的水印颜色 |
| `auto_threshold` | `0.5` | 亮度阈值；平均亮度 ≥ 阈值视为亮背景 |
| `watermark_mask` | 可选 | 外部不透明度遮罩，1 = 可见 |

#### 位置参数

| 值 | 含义 |
| --- | --- |
| `top_left` | 左上角 |
| `top_center` | 上边居中 |
| `top_right` | 右上角 |
| `middle_left` | 左边居中 |
| `center` | 正中心 |
| `middle_right` | 右边居中 |
| `bottom_left` | 左下角 |
| `bottom_center` | 下边居中 |
| `bottom_right` | 右下角 |
| `custom` | 使用 `custom_x` / `custom_y` 百分比定位 |

#### 百分比参照

| 值 | `size_percent` 的参照 |
| --- | --- |
| `width` | 目标图片宽度（默认，适合大多数横图/竖图） |
| `height` | 目标图片高度（适合超宽横幅、以高度为准的排版） |
| `shorter_side` | 目标短边（在各画幅下视觉大小更稳定） |
| `longer_side` | 目标长边 |

水印始终保留原始宽高比。

## 自动双色水印

适合单色/透明 Logo。开启 `auto_color` 后，节点只统计水印实际覆盖的区域（按 alpha 加权，透明留白不计入），计算该区域的平均亮度：

```text
平均亮度 >= auto_threshold  ->  on_light_color（默认黑色）
平均亮度 <  auto_threshold  ->  on_dark_color（默认白色）
```

因此：

- 目标是纯白背景、白色卡片或白色区域 → 自动使用黑色水印。
- 目标是纯黑背景、黑色卡片或深色区域 → 自动使用白色水印。
- Batch 中的每张目标图会单独判断，可以同一批里有的用黑、有的用白。
- 透明 Logo 的透明留白不会把背景平均值带偏。

示例参数：

```text
auto_color       = true
on_light_color   = #000000
on_dark_color    = #FFFFFF
auto_threshold   = 0.5
```

颜色支持 `#RRGGBB`、`#RGB`、`black`、`white`，也可以填自己的品牌色，例如 `#FF6600`。

> 自动双色会把水印 RGB 统一替换为选中的颜色，只保留 alpha 形状，所以最适合单色/剪影式 Logo。彩色 Logo 开启后会变成单色剪影。

如果底层是明暗混合的复杂照片，平均值可能落在中间，可以调整 `auto_threshold`，或把水印放到相对纯净的区域。

## 任意画幅是如何保证的

假设目标尺寸为 `W × H`，水印原始尺寸为 `w × h`，边距为 `mx / my`：

1. 根据 `size_percent` 和 `reference` 计算目标水印尺寸。例如 `reference=width`：

   ```text
   wm_w = W × size_percent / 100
   wm_h = wm_w × h / w
   ```

2. 计算可用区域：

   ```text
   max_w = W - 2 × mx
   max_h = H - 2 × my
   ```

3. 如果水印大于可用区域，按统一比例缩小：

   ```text
   scale = min(1, max_w / wm_w, max_h / wm_h)
   ```

4. 根据 `position`、目标实际宽高和水印实际宽高计算坐标；`custom` 使用可移动范围的百分比，因此 0–100 一定在画面内。

因此：

- **不会拉伸**：宽高始终按原始比例缩放。
- **不会裁切**：超出边距时会先缩小，再放置。
- **不会跑出画面**：最终坐标会被限制在 `[0, W-wm_w] × [0, H-wm_h]`。
- 极端情况下仍保证水印至少为 1 像素。

### 边距说明

- `percent`：`margin_x` 按目标宽度取百分比，`margin_y` 按目标高度取百分比。
- `pixels`：绝对像素。
- 边距过大时会自动收缩到最多占用一半画面，给水印留下至少 1 像素空间。

## 示例工作流

`examples/watermark_workflow.json` 已包含完整接线：

- 目标图：`watermark_demo_target.png`
- 水印：`watermark_demo_logo.png`
- 位置：右下角，宽度 18%，边距 2.5%
- 连接了水印的 alpha 输出
- 自动双色默认关闭；需要时把 `auto_color` 改为 `true`

自动双色可以用 `examples/watermark_mono.png` 测试：它是一张白色单色透明 Logo，开启后会在亮背景上变黑、暗背景上变白。

使用前把下面两个文件复制到 `ComfyUI/input`（或在工作流里改用自己的图片）：

```text
examples/watermark_demo_target.png
examples/watermark_demo_logo.png
```

然后在 ComfyUI 中拖入 `examples/watermark_workflow.json`。

示例输出：

![示例输出](docs/example_output.png)

## 视频支持

插件本身不直接读写 MP4；它处理 ComfyUI 的 `IMAGE` 批次。配合 [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) 即可给视频逐帧加水印：

```text
VHS_LoadVideo ── IMAGE ───────────────┐
              ├─ audio ───────────────┼── VHS_VideoCombine
              └─ video_info ─ VHS_VideoInfo
                                   └─ loaded_fps ──┘
Load Watermark ── watermark ── Image Watermark ── IMAGE ──┘
                └─ alpha ───── watermark_mask
```

- 把 `audio` 接到 `VHS_VideoCombine` 的 `audio`，否则输出没有声音。
- `frame_rate` 可接 `VHS_VideoInfo` 的 `loaded_fps`，或手动填写源视频帧率。
- 长视频会形成很大的 `IMAGE` batch，建议用 `frame_load_cap` 分段或降低分辨率。
- 水印位置是固定画面锚点，不会跟踪画面中的物体。
- **自动双色在视频里是逐帧判断的**，背景亮度在阈值附近波动时可能闪烁；视频建议关闭 `auto_color` 固定使用黑/白，或把水印放在背景稳定的区域。

## 常见问题

**水印透明区域出现黑边或白边？**

请连接水印的 `alpha` 到 `watermark_mask`。插件内部使用预乘 alpha 缩放，不会把透明区域隐藏的 RGB 颜色混进边缘。

**水印完全没出现？**

依次检查：

- `opacity` 是否大于 0；
- `watermark_mask` 是否几乎全透明；
- 用了原生 `LoadImage` 的 MASK 时，`invert_mask` 是否开启；
- `size_percent` 是否过小。

**水印比设定的小？**

当水印加边距超出目标图片时，插件会主动等比缩小以保证完整可见。减小 `size_percent` 或 `margin_x/y`，或把 `margin_unit` 改成 `pixels` 后使用较小值。

**切到 `pixels` 后边距变得很小？**

`margin_x/y` 的数值不会随单位自动换算。例如 `2.0 percent` 切到 `pixels` 后是 `2 px`，需要手动改成想要的值。

**目标图是 batch，水印只有一张？**

单张水印会自动广播到整个 batch。水印 batch 小于目标 batch 时会循环补齐，大于目标 batch 时会截断。

**能用于视频帧吗？**

可以。`IMAGE` 批次会逐帧应用；水印尺寸和位置对整批相同（ComfyUI 的 IMAGE batch 要求同尺寸）。

## 兼容性

- 已在 **ComfyUI 0.45.2**、Python 3.13、PyTorch 2.10（Windows / CPU 与 CUDA）下验证。
- 使用 ComfyUI 传统 `INPUT_TYPES` 节点接口，不依赖前端扩展，安装后无需额外构建。
- 单元测试 **24 项**全部通过，覆盖九宫格、任意画幅、透明遮罩、batch，以及自动双色（黑白切换、阈值、自定义颜色、alpha 加权、逐张判断）。
- 示例工作流已更新到新版参数。

## 文件结构

```text
ComfyUI-ImageWatermark/
├─ __init__.py                 # 节点注册
├─ nodes.py                    # loader + 水印合成逻辑
├─ requirements.txt
├─ README.md
├─ LICENSE
├─ docs/                       # 演示图
└─ examples/
   ├─ watermark_workflow.json
   ├─ watermark_demo_logo.png
   ├─ watermark_demo_target.png
   ├─ watermark_mono.png
   └─ target_*.png
```

## License

MIT

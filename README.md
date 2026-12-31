# comfy-native

**用 Rust 加速 ComfyUI 的二值遮罩扩张、精确取色和图片保存前的像素转换。** Python 继续负责节点、工作流和文件编码。运行时只依赖 NumPy，安装包不会修改 ComfyUI 或自动替换节点。

[PyPI](https://pypi.org/project/comfy-native/0.2.0/) · [发布文件与校验值](https://github.com/allenflux/comfy-native/releases/tag/v0.2.0) · [基准脚本](https://github.com/allenflux/comfy-native/tree/v0.2.0/benchmarks) · [问题反馈](https://github.com/allenflux/comfy-native/issues)

在 Apple M5 Pro 上，1080p 二值遮罩扩张 32 像素的 ComfyUI 工作流从 **401.24 ms 降至 66.97 ms**，包含读图和 PNG 写盘。取色后扩张 8 像素提速 **2.42 倍**。三组 CPU 工作流的 120 份计时输出均与基线逐字节一致。

## 安装和使用

支持 CPython 3.10+ 和 NumPy 1.25+。Linux x86_64（glibc 2.17+）和 macOS 11+ arm64 可直接安装预编译 wheel。

```sh
python -m pip install --only-binary=:all: comfy-native==0.2.0
```

```python
import numpy as np
from comfy_native import grow_mask, image_color_to_mask, image_to_uint8

image = np.zeros((1, 5, 5, 3), dtype=np.float32)
image[0, 2, 2] = [1, 0, 0]
mask = image_color_to_mask(image, 0xFF0000)
assert mask is not None
expanded = grow_mask(mask[0], 1)
assert expanded is not None and expanded.sum() == 5

pixels = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
assert image_to_uint8(pixels).tolist() == [[0, 127, 255]]
```

### 遮罩接口

两个函数都接收本机字节序、对齐的普通 `float32` 数组。成功时返回独立、可写、C 连续的 `float32` 数组。**返回 `None` 时，调用方应对原始输入执行原版节点逻辑。** 输入类型、维度或参数非法时会抛出异常。计算期间释放 GIL，请勿并发修改底层缓冲区。

| 函数 | 输入与输出 | 规则 |
| --- | --- | --- |
| `grow_mask(mask, expand, tapered_corners=True)` | 单帧 HW → HW | 正数扩张，负数收缩，0 返回独立副本。默认菱形，传入 `False` 使用方形。只处理 C 连续且仅含 0 和 1 的二值遮罩。 |
| `image_color_to_mask(image, color)` | BHWC → BHW | RGB 或 RGBA，匹配整数 `0xRRGGBB`，忽略透明度。可直接读取移轴、裁剪和翻转视图。 |

- **扩张和收缩**以两次扫描计算每个像素到最近目标像素的距离，再按半径判断。直接复用输出数组存储距离，扫描次数与半径无关。整数半径超过 H + W 后结果不再变化，进入 Rust 前按此范围限幅。布尔半径报 `TypeError`。软遮罩和非连续输入返回 `None`，保留 SciPy 的灰度形态学语义。
- **精确取色**在一次遍历中限幅、乘 255、按最近偶数舍入后比较 RGB。0.5 对应 128。正负无穷分别限幅到 1 和 0，RGB 出现 NaN 则返回 `None`，由 Torch 处理。
- **数组子类**（包括 `np.ma.MaskedArray`）由原调用方解释。遮罩接口返回 `None`，`image_to_uint8` 使用原 NumPy 表达式，保留掩码。

### 接入 ComfyUI

在 `GrowMask` 现有逐帧循环中，保留内存检查，在 SciPy 循环前尝试 `grow_mask`。在 `ImageColorToMask` 入口仅对 CPU 上无需梯度的 FP32 RGB(A) 张量尝试 `image_color_to_mask`。用 `torch.from_numpy` 接收成功结果。缺包、旧包或返回 `None` 时继续执行原代码。无需为加速把 GPU 张量搬到 CPU。

**统一回退**　已接入的 ComfyUI 分支沿用 `COMFY_NATIVE_IMAGE`。默认自动启用，设置 `COMFY_NATIVE_IMAGE=0` 并重启后，遮罩和保存转换一起回到 SciPy、Torch 和 NumPy。移除设置后重启即可恢复。开关由接入层读取，直接调用本库的 Python 接口不受影响。

在保存节点中，对单张 HWC 图像调用一次即可。文件名、元数据和编码参数继续使用原节点的逻辑。

```python
from comfy_native import image_to_uint8
from PIL import Image

img = Image.fromarray(image_to_uint8(image.cpu().numpy()))
```

## 0.2.0 · 遮罩工作流实测

![三组 ComfyUI 工作流的中位耗时，从读图到 PNG 写盘。](https://raw.githubusercontent.com/allenflux/comfy-native/v0.2.0/docs/mask-workflows.png)

| 工作流 | 遮罩节点 P50（原版 → Rust） | 整单 P50（原版 → Rust） | 整单加速比 | 耗时降幅 | 整单更快 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p 扩张 32 px | 342.29 → 9.67 ms | 401.24 → 66.97 ms | **5.99×** | 83.3% | 20/20 |
| 4K 精确取色 | 19.63 → 6.07 ms | 161.91 → 154.21 ms | **1.05×** | 4.8% | 16/20 |
| 1080p 取色后扩张 8 px | 86.81 → 10.45 ms | 135.93 → 56.11 ms | **2.42×** | 58.7% | 20/20 |

计时涵盖 ComfyUI 0.50.0 的 `PromptExecutor`、读取 `input/example.png`、双三次缩放、遮罩操作、`MaskToImage` 和 `SaveImage` 写盘。第一组对绿色通道做 0.8 阈值分割，取色组使用 `#5E94FF`。两组扩张均使用菱形。4K 单独取色时，PNG 保存占用了大部分时间，节点提速对整单影响较小。

- Apple M5 Pro，macOS arm64，Python 3.13.5，NumPy 2.5.5，Torch 2.15.0（6 线程），SciPy 1.18.1，Pillow 13.0.0。未加载生成模型，结果仅适用于这三组 CPU 工作流。
- 两个常驻进程均安装 0.2.0、启用同一保存加速、关闭节点缓存，只切换遮罩后端。每个场景预热 2 对，再交替顺序计时 20 对。加速比按未舍入的中位数计算。120 份计时输出的 PNG 文件、元数据与预先记录的 0.1.0 原遮罩路径一致。每次均检查原生函数是否实际命中。
- 使用[当前工作流脚本](https://github.com/allenflux/comfy-native/blob/main/benchmarks/masks.py)和已接入的 ComfyUI 分支复测。默认对照组仅在测试子进程内模拟旧版缺少遮罩接口的情况，保留保存加速，复现上表的测试条件。传入 `--full-fallback` 后，对照组通过原有开关关闭所有原生操作，用于验证整体回退。两种模式均检查原生函数实际命中次数。

```sh
# 在已接入的 ComfyUI 根目录执行。输出包含三份 API 工作流、逐轮计时和汇总。
.venv/bin/python -B /path/to/comfy-native/benchmarks/masks.py --runs 20 --warmup 2 --out /tmp/mask-results
# 用同一批输入验证保存和遮罩一起回退
.venv/bin/python -B /path/to/comfy-native/benchmarks/masks.py --full-fallback --runs 20 --warmup 2 --out /tmp/fallback-results
```

## 0.1.0 · 像素保存历史基准

![4K FP32 移轴视图。转换耗时减少 69.7%，转换峰值分配减少 88.9%，含 PNG 编码耗时减少 4.10%。](https://raw.githubusercontent.com/allenflux/comfy-native/v0.1.0/docs/benchmark.png)

一张 4K RGB 图有 24,883,200 个通道值。按 `float32` 存储，每个全尺寸临时数组约占 94.9 MiB。NumPy 基线分别为乘法和限幅分配数组。Rust 在一次遍历中完成缩放、限幅和截断，直接写入约 23.7 MiB 的输出，还能直接读取移轴后的通道，无须先复制成连续输入。

| 分辨率 | 输入 | 布局 | NumPy | Rust | 加速比 | 峰值分配变化 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1080p | FP32 | HWC | 4.12 ms | 0.75 ms | 5.49× | 53.4 → 5.9 MiB |
| 1080p | FP32 | CHW → HWC | 4.03 ms | 1.19 ms | 3.39× | 53.4 → 5.9 MiB |
| 1080p | FP16 | HWC | 33.68 ms | 3.12 ms | 10.79× | 29.7 → 5.9 MiB |
| 1080p | FP16 | CHW → HWC | 34.73 ms | 3.02 ms | 11.50× | 29.7 → 5.9 MiB |
| 4K | FP32 | HWC | 16.07 ms | 3.08 ms | 5.22× | 213.6 → 23.7 MiB |
| 4K | FP32 | CHW → HWC | 16.29 ms | 4.94 ms | 3.30× | 213.6 → 23.7 MiB |
| 4K | FP16 | HWC | 137.90 ms | 11.12 ms | 12.40× | 118.7 → 23.7 MiB |
| 4K | FP16 | CHW → HWC | 125.48 ms | 12.02 ms | 10.44× | 118.7 → 23.7 MiB |

环境为 Apple M5 Pro、macOS arm64、CPython 3.13.5、NumPy 2.5.5、Pillow 13.0.0。使用固定种子的 RGB 合成输入。HWC 表示连续数组，CHW → HWC 表示移轴视图。

- **转换**取 11 次中位数，加速比为基线耗时除以 Rust 耗时。`tracemalloc` 单独测量峰值，包含输出、排除输入。进程常驻内存和显存需另行测量。
- **含 PNG 编码**使用 4K FP32 移轴视图，压缩级别 4，交替测试各 7 次。中位数从 412.49 ms 降至 395.58 ms。编码占了大部分时间，整段节省约 17 ms。
- 两项测试均不含模型推理、GPU 传输和磁盘写入。硬件、图片内容及压缩参数会影响结果。

### 进程实际占用多少内存

从 PyPI 回装 0.1.0 后，在同一台 Mac 上用独立 Python 进程复测 4K FP32 移轴视图。每个进程只转换一张图，保留输入和输出。两种实现交替启动，各 7 次，14 份输出的像素校验值一致。

| 实现 | 创建输入后的峰值 RSS | 转换后的峰值 RSS | 转换后范围 |
| --- | ---: | ---: | ---: |
| NumPy | 129.25 MiB | 342.91 MiB | 342.69 – 343.02 MiB |
| comfy-native | 129.06 MiB | 152.89 MiB | 152.86 – 153.20 MiB |

独立进程峰值中位数降低了 **190.02 MiB（55.41%）**。进程峰值计入了解释器、依赖和输入，所以降幅与单独测量转换分配时不同。测试没有加载模型或编码器。可在 macOS 或 Linux 上用下列命令复测，脚本取自首发后的主分支。

```sh
python benchmarks/peak_rss.py
```

## 转换规则

`image_to_uint8(image)` 接收 HW、HWC 或 BHWC 的 NumPy 数组，按原精度乘 255、限幅至 0–255 后截断。0.5 对应 127。返回同形状、C 连续、可写的独立数组，输入保持不变。传给 Pillow 时每次取一张图。

- Rust 直接读取本机字节序、对齐的 `float16` 和 `float32`。支持 VAE 移轴后的通道布局、裁剪、负步长和只读视图。计算期间释放 GIL，调用方须保持输入及其底层缓冲区不变。
- 其他类型、未对齐的数组和非有限乘积使用原 NumPy 表达式，保留 `np.seterr` 行为。输入始终按归一化像素解释，已编码的 0–255 字节图不要重复转换。
- 不处理 GPU 传输、PNG 编码、元数据或文件命名。

## 构建和验证

使用 Rust 1.88+ 和 CPython 3.10+。版本取自 `Cargo.toml`，提交时保留 `Cargo.lock`。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'maturin>=1.9.4,<2' 'numpy>=1.25'
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
maturin build --release --locked -o dist
maturin sdist -o dist
python -m pip install --no-index --find-links dist --only-binary=:all: --no-deps --force-reinstall comfy-native
python -m unittest discover -s tests -v
python benchmarks/image.py
python -m pip install Pillow
python benchmarks/png.py
```

Pillow 仅用于 PNG 测试和保存示例。包本身运行时只需要 NumPy。

在 macOS 上交叉构建 Linux x86_64 wheel 时，再执行以下命令。运行镜像只需安装匹配平台的 wheel。

```sh
rustup target add x86_64-unknown-linux-gnu
python -m pip install 'ziglang>=0.13,<0.16'
maturin build --release --locked --zig --target x86_64-unknown-linux-gnu --compatibility manylinux_2_17 -o dist
```

## 跟进 ComfyUI 上游

同步上游后，在已装好 ComfyUI 依赖的环境中直接比对 `GrowMask`、`ImageColorToMask`、`SaveImage` 和 `ImageSaveHelper`。以下命令从本项目根目录运行，将 wheel 单独安装到 `target/check`，无需改动 ComfyUI 环境。将 `COMFYUI` 指向待验收的原版源码目录。

```sh
COMFYUI=/path/to/ComfyUI
python -m pip install --no-index --find-links dist --only-binary=:all: --no-deps --upgrade --target target/check comfy-native==0.2.0
PYTHONPATH="$PWD/target/check:$COMFYUI" "$COMFYUI/.venv/bin/python" -B tests/check_comfyui.py -v
```

脚本在导入节点前设置 `COMFY_NATIVE_IMAGE=0`，避免把扩展与自身比对。测试直接调用 SciPy 和 Torch 所在的原节点，覆盖 150 组双帧遮罩（两种核、扩张、收缩及零半径）、256 个色阶及半值两侧、RGB 与 RGBA 视图、无穷值和 24 张保存图片。如果出现差异，先关闭加速并保留输入、精度、步长和差异位置，再补充回归用例。

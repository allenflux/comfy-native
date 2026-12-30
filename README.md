# comfy-native

**Rust 加速 ComfyUI 保存前的像素转换。** Python 继续负责工作流、节点和图片保存。只需把归一化数组交给 `image_to_uint8`，就能得到可直接传给 Pillow 的 8 位像素。

[PyPI](https://pypi.org/project/comfy-native/) · [发布文件与校验值](https://github.com/allenflux/comfy-native/releases/tag/v0.1.0) · [基准脚本](https://github.com/allenflux/comfy-native/tree/v0.1.0/benchmarks) · [问题反馈](https://github.com/allenflux/comfy-native/issues)

在 Apple M5 Pro 的 4K RGB 移轴视图上，单帧转换从 **16.29 ms 降至 4.94 ms**，峰值分配减少 **189.9 MiB**。计入 Pillow 建图和 PNG 内存编码后，总耗时缩短 **4.10%**。两条路径生成的 14 份 PNG 逐字节一致。

## 安装和使用

支持 CPython 3.10+ 和 NumPy 1.25+。Linux x86_64（glibc 2.17+）和 macOS 11+ arm64 可直接安装预编译 wheel。安装不会修改 ComfyUI 或自动替换节点。

```sh
python -m pip install --only-binary=:all: comfy-native==0.1.0
```

```python
import numpy as np
from comfy_native import image_to_uint8

pixels = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
assert image_to_uint8(pixels).tolist() == [[0, 127, 255]]
```

在 ComfyUI 保存节点中，对单张 HWC 图像调用一次即可。文件名、元数据和编码参数继续使用原节点的逻辑。

```python
from comfy_native import image_to_uint8
from PIL import Image

img = Image.fromarray(image_to_uint8(image.cpu().numpy()))
```

## 性能实测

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

同步上游后，在已装好 ComfyUI 依赖的环境中比对 `nodes.SaveImage` 输出的 PNG 和 `ImageSaveHelper._convert_tensor_to_pil`。以下命令从本项目根目录运行，将 wheel 单独安装到 `target/check`，无需改动 ComfyUI 环境。将 `COMFYUI` 指向待验收的原版源码目录。

```sh
COMFYUI=/path/to/ComfyUI
python -m pip install --no-index --find-links dist --only-binary=:all: --no-deps --upgrade --target target/check comfy-native
PYTHONPATH="$PWD/target/check:$COMFYUI" "$COMFYUI/.venv/bin/python" -B tests/check_comfyui.py -v
```

测试覆盖 RGB、RGBA、两种精度、连续布局、移轴和裁剪视图，共检查 24 张图。若任一像素与上游有差异，保留上游转换逻辑，先核对源数据类型、缩放顺序、舍入和限幅规则。回退时只需恢复原来的像素转换表达式。

"""CPU PromptExecutor benchmark. Run with the ComfyUI checkout as cwd and its .venv Python."""
import argparse
import asyncio
from collections import Counter
from functools import wraps
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
SCENARIOS = ("grow1080", "color4k", "color_grow1080")
MASKS = {"GrowMask": "grow_mask", "ImageColorToMask": "image_color_to_mask"}


def workflow(name):
    def node(kind, **inputs):
        return {"class_type": kind, "inputs": inputs}

    width, height = (3840, 2160) if name == "color4k" else (1920, 1080)
    graph = {
        "1": node("LoadImage", image="example.png"),
        "2": node("ImageScale", image=["1", 0], width=width, height=height,
                  upscale_method="bicubic", crop="center"),
    }
    if name == "grow1080":
        graph["3"] = node("ImageToMask", image=["2", 0], channel="green")
        graph["4"] = node("ThresholdMask", mask=["3", 0], value=0.8)
    else:
        graph["4"] = node("ImageColorToMask", image=["2", 0], color=0x5E94FF)
    if name != "color4k":
        graph["5"] = node("GrowMask", mask=["4", 0], expand=32 if name == "grow1080" else 8,
                          tapered_corners=True)
    graph["6"] = node("MaskToImage", mask=["5" if "5" in graph else "4", 0])
    graph["7"] = node("SaveImage", images=["6", 0], filename_prefix="result")
    return graph


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def worker(mode):
    sys.path.insert(0, str(Path.cwd()))
    import comfy_native
    import numpy as np
    from PIL import Image

    returns = Counter()
    times = {}

    def observe(fn, name):
        @wraps(fn)
        def counted(*args, **kwargs):
            value = fn(*args, **kwargs)
            if value:
                returns[name] += 1
            return value
        return counted

    # Simulate the pixel-only 0.1 wheel in the isolated mask baseline.
    if mode == "off":
        for name in MASKS.values():
            if hasattr(comfy_native, name):
                delattr(comfy_native, name)
    backend = comfy_native._native
    for name in ("convert", *MASKS.values()):
        if mode == "on" or hasattr(backend, name):
            setattr(backend, name, observe(getattr(backend, name), name))

    from comfy.cli_args import args
    args.cpu = args.offline = args.disable_assets = True
    import folder_paths
    import nodes
    import execution
    import torch
    from comfy_extras import nodes_mask

    torch.set_num_threads(6)
    torch.manual_seed(23)

    def timed(fn, name):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            start = perf_counter()
            value = fn(*args, **kwargs)
            if name in times:
                raise AssertionError(f"Repeated node: {name}")
            times[name] = (perf_counter() - start) * 1000
            return value
        return wrapped

    for name in ("ImageToMask", "ThresholdMask", *MASKS, "MaskToImage"):
        cls = getattr(nodes_mask, name)
        nodes.NODE_CLASS_MAPPINGS[name] = cls
        if name in MASKS:
            cls.execute = classmethod(timed(cls.execute.__func__, name))
    nodes.SaveImage.save_images = timed(nodes.SaveImage.save_images, "SaveImage")
    server = SimpleNamespace(client_id=None, last_node_id=None, sockets_metadata={},
                             send_sync=lambda *a, **kw: None, queue_updated=lambda: None)
    executor = execution.PromptExecutor(server, cache_type=execution.CacheType.NONE,
                                        cache_args={"ram": 0, "ram_inactive": 0})

    def run(spec, prompt_id, output):
        graph = workflow(spec)
        ok, err, targets, details = asyncio.run(execution.validate_prompt(prompt_id, graph, None))
        if not ok:
            raise ValueError((err, details))
        kinds = {item["class_type"] for item in graph.values()}
        returns.clear()
        times.clear()
        start = perf_counter()
        executor.execute(graph, prompt_id, {}, targets)
        times["total"] = (perf_counter() - start) * 1000
        if not executor.success:
            raise RuntimeError(str(executor.status_messages)[-1200:])
        required = kinds.intersection(MASKS)
        if set(times) != required | {"total", "SaveImage"}:
            raise AssertionError(times)
        expected = {"convert": int(mode != "fallback")}
        expected.update({fn: int(mode == "on" and key in required) for key, fn in MASKS.items()})
        if returns != Counter(expected):
            raise AssertionError(f"Unexpected successful native returns {returns}, expected {expected}")
        times["masks"] = sum(times[k] for k in required)

        saved, = executor.history_result["outputs"]["7"]["images"]
        file = output / saved["subfolder"] / saved["filename"]
        with Image.open(file) as im:
            scale = graph["2"]["inputs"]
            if im.size != (scale["width"], scale["height"]) or im.mode != "RGB":
                raise AssertionError((im.size, im.mode))
            if json.loads(im.text["prompt"]) != workflow(spec):
                raise AssertionError("PNG prompt differs from exported workflow")
            meta = json.dumps(im.text, sort_keys=True, ensure_ascii=False).encode()
            pixels = np.asarray(im)[..., 0]
            count = int(np.count_nonzero(pixels))
            if not 0 < count < pixels.size or count != int(np.count_nonzero(pixels == 255)):
                raise AssertionError(f"Expected a nonconstant binary mask, got {count}/{pixels.size}")
        result = {"png_sha256": sha256(file.read_bytes()), "metadata_sha256": sha256(meta),
                  "foreground": count, "pixels": pixels.size}
        file.unlink()
        return {"ms": times, "native_returns": {k: returns[k] for k in expected}, "result": result}

    with tempfile.TemporaryDirectory() as directory:
        folder_paths.set_output_directory(directory)
        folder_paths.set_temp_directory(directory)
        folder_paths.set_previews_directory(directory)
        for index, line in enumerate(sys.stdin):
            row = run(line.strip(), str(index), Path(directory))
            print("RESULT", json.dumps(row), flush=True)


def launch(mode, out):
    env = dict(os.environ, TMPDIR=str(out), PYTHONDONTWRITEBYTECODE="1")
    if mode == "fallback":
        env["COMFY_NATIVE_IMAGE"] = "0"
    else:
        env.pop("COMFY_NATIVE_IMAGE", None)
    return subprocess.Popen([sys.executable, "-B", "-u", __file__, "--worker", mode],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)


def invoke(proc, spec):
    print(spec, file=proc.stdin, flush=True)
    for line in proc.stdout:
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"Worker exited with status {proc.wait()}")


def summarize(pairs):
    metrics = {}
    for key in pairs[0]["off"]["ms"]:
        off, on = ([p[m]["ms"][key] for p in pairs] for m in ("off", "on"))
        p = math.ceil(len(pairs) * 0.95) - 1
        stats = {"off_p50_ms": median(off), "on_p50_ms": median(on),
                 "off_p95_ms": sorted(off)[p], "on_p95_ms": sorted(on)[p],
                 "speedup": median(off) / median(on),
                 "reduction_pct": (1 - median(on) / median(off)) * 100,
                 "wins": sum(a > b for a, b in zip(off, on)), "pairs": len(pairs)}
        metrics[key] = stats
        print(f"  {key:17} P50 {median(off):8.2f} -> {median(on):7.2f} ms "
              f"P95 {sorted(off)[p]:8.2f} -> {sorted(on)[p]:7.2f} ms "
              f"{stats['speedup']:.2f}x  wins {stats['wins']}/{len(pairs)}", flush=True)
    return metrics


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20, help="timed pairs per workflow")
    parser.add_argument("--warmup", type=int, default=2, help="untimed pairs per workflow")
    parser.add_argument("--baseline", action="store_true", help="only check one off run per graph")
    parser.add_argument("--full-fallback", action="store_true",
                        help="disable native saving as well as masks in the off process")
    parser.add_argument("--reference", type=Path, help="check every run against a baseline summary.json")
    parser.add_argument("--out", type=Path, help="output directory, defaults to results/ or baseline/ beside script")
    parser.add_argument("--worker", choices=("off", "on", "fallback"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.runs < 1 or args.warmup < 0:
        parser.error("Use --runs >= 1 and --warmup >= 0")
    if not Path("input/example.png").is_file() or not Path("execution.py").is_file():
        parser.error("Run from the ComfyUI repository root")
    if args.baseline:
        args.runs, args.warmup = 1, 0
    methods = ("off",) if args.baseline else ("off", "on")
    out = (args.out or ROOT / ("baseline" if args.baseline else "results")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    reference = json.loads(args.reference.read_text())["scenarios"] if args.reference else {}
    info = {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system(),
            "packages": {k: version(k) for k in ("comfy-native", "numpy", "torch", "scipy", "Pillow")},
            "example_sha256": sha256(Path("input/example.png").read_bytes()), "threads": 6,
            "full_fallback": args.full_fallback, "warmup": args.warmup, "runs": args.runs, "scenarios": {}}
    procs = {}
    try:
        for method in methods:
            mode = "fallback" if method == "off" and args.full_fallback else method
            procs[method] = launch(mode, out)
        for spec in SCENARIOS:
            save(out / f"{spec}.json", workflow(spec))
            expected = reference[spec]["result"] if args.reference else None
            pairs = []
            with (out / f"{spec}.jsonl").open("w") as log:
                for i in range(-args.warmup, args.runs):
                    order = methods if i % 2 == 0 else methods[::-1]
                    pair = {"round": i, "order": order}
                    for method in order:
                        row = invoke(procs[method], spec)
                        if expected is None:
                            expected = row["result"]
                        if expected != row["result"]:
                            raise AssertionError((spec, i, method, expected, row["result"]))
                        pair[method] = row
                    print(json.dumps(pair), file=log, flush=True)
                    if i >= 0:
                        pairs.append(pair)
            print(spec, expected, flush=True)
            stats = {} if args.baseline else summarize(pairs)
            info["scenarios"][spec] = {"result": expected, "metrics": stats}
            save(out / "summary.json", info)
    finally:
        for proc in procs.values():
            proc.stdin.close()
            proc.wait(timeout=30)


if __name__ == "__main__":
    main()

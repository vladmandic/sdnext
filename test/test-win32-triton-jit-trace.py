#!/usr/bin/env python
"""Trace loaded modules and child executables around one small Triton GPU JIT.

Run from the SD.Next virtual environment:
    python test/test-win32-triton-jit-trace.py

The report and isolated Triton cache are written under tmp/triton-jit-trace/.
"""

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import psutil


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "tmp" / "triton-jit-trace"
IMAGE_SUFFIXES = {".dll", ".exe", ".pyd", ".so", ".dylib"}
BINARY_SUFFIXES = IMAGE_SUFFIXES | {".hsaco", ".cubin"}


def is_admin():
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


def mapped_images():
    images = set()
    try:
        for mapping in psutil.Process().memory_maps(grouped=True):
            path = mapping.path
            if path and Path(path).suffix.lower() in IMAGE_SUFFIXES:
                images.add(path)
    except psutil.Error as exc:
        return [f"<module enumeration failed: {exc}>"]
    return sorted(images, key=str.casefold)


def cache_binaries(cache_dir):
    if not cache_dir:
        return []
    root = Path(cache_dir)
    if not root.is_dir():
        return []
    result = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in BINARY_SUFFIXES:
            try:
                result.append({"path": str(path), "size": path.stat().st_size})
            except OSError:
                continue
    return sorted(result, key=lambda item: item["path"].casefold())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def worker(report_path):
    report = {
        "pid": os.getpid(),
        "python": sys.executable,
        "success": False,
        "module_snapshots": {},
        "stage_times": {},
        "generated_binaries": [],
    }
    def mark_stage(name):
        report["stage_times"][name] = time.time()
        report["module_snapshots"][name] = mapped_images()

    mark_stage("process_start")
    try:
        import torch
        import triton
        import triton.language as tl

        report["versions"] = {"torch": torch.__version__, "triton": triton.__version__}
        mark_stage("imports_completed")

        report["stage_times"]["runtime_init_started"] = time.time()
        target = triton.runtime.driver.active.get_current_target()
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is false; no GPU JIT was run")
        report["device"] = {
            "name": torch.cuda.get_device_name(0),
            "backend": target.backend,
            "architecture": target.arch,
            "warp_size": target.warp_size,
        }
        mark_stage("runtime_initialized")

        @triton.jit
        def add_kernel(x_ptr, y_ptr, out_ptr, size, BLOCK: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offsets < size
            x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
            y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
            tl.store(out_ptr + offsets, x + y, mask=mask)

        size = 128
        x = torch.arange(size, dtype=torch.float32).to("cuda")
        y = torch.full((size,), 2.0, dtype=torch.float32).to("cuda")
        out = torch.empty_like(x)
        report["stage_times"]["jit_started"] = time.time()
        add_kernel[(triton.cdiv(size, 64),)](x, y, out, size, BLOCK=64)
        torch.cuda.synchronize()
        actual = out.cpu().tolist()
        expected = [float(index + 2) for index in range(size)]
        if actual != expected:
            raise AssertionError("Triton add kernel returned incorrect values")

        report["success"] = True
        report["kernel"] = "float32 elementwise add, 128 elements, one launch"
        mark_stage("jit_completed")
        report["cache_dir"] = triton.knobs.cache.dir
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        mark_stage("failed")
    finally:
        try:
            import triton
            report["cache_dir"] = triton.knobs.cache.dir
        except Exception:
            pass
        report["generated_binaries"] = cache_binaries(report.get("cache_dir"))
        write_json(Path(report_path), report)
    return 0 if report["success"] else 1


class DescendantSampler:
    def __init__(self, root_pid, interval=0.02):
        self.root_pid = root_pid
        self.interval = interval
        self.stop_event = threading.Event()
        self.processes = {}
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                children = psutil.Process(self.root_pid).children(recursive=True)
                for child in children:
                    try:
                        info = child.as_dict(attrs=["pid", "ppid", "name", "exe", "create_time"])
                        self.processes[str(info["pid"])] = info
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return
            self.stop_event.wait(self.interval)


def main():
    if os.name != "nt":
        raise SystemExit("This trace harness currently supports Windows only")

    run_dir = OUTPUT_ROOT / time.strftime("%Y%m%d-%H%M%S")
    cache_dir = run_dir / "triton-cache"
    worker_report = run_dir / "worker.json"
    run_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = str(cache_dir)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(worker_report)]
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    sampler = DescendantSampler(process.pid)
    sampler.start()
    try:
        stdout, stderr = process.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        exit_code = process.returncode if process.returncode is not None else -1
        timeout = True
    else:
        exit_code = process.returncode
        timeout = False
    finally:
        sampler.stop()

    child_report = {}
    if worker_report.exists():
        child_report = json.loads(worker_report.read_text(encoding="utf-8"))
    snapshots = child_report.get("module_snapshots", {})
    deltas = {}
    previous = set()
    for stage, paths in snapshots.items():
        current = set(paths)
        deltas[stage] = sorted(current - previous, key=str.casefold)
        previous = current
    stage_times = child_report.get("stage_times", {})
    phases = sorted(stage_times.items(), key=lambda item: item[1])
    observed_processes = list(sampler.processes.values())
    for process_info in observed_processes:
        started = process_info.get("create_time")
        previous_stage = "worker_started"
        for stage, stage_time in phases:
            if started is None or started < stage_time:
                break
            previous_stage = stage
        process_info["stage_at_start"] = previous_stage

    report = {
        "success": bool(child_report.get("success")) and exit_code == 0 and not timeout,
        "exit_code": exit_code,
        "timed_out": timeout,
        "trace_method": "loaded-module snapshots plus 20ms child-process sampling (not kernel ETW)",
        "kernel_etw_captured": False,
        "current_user_is_admin": is_admin(),
        "worker": child_report,
        "new_modules_by_stage": deltas,
        "child_processes_observed": sorted(
            observed_processes, key=lambda item: (item.get("create_time") or 0, item["pid"])
        ),
        "worker_stdout": stdout[-4000:],
        "worker_stderr": stderr[-4000:],
        "report_path": str(run_dir / "report.json"),
    }
    write_json(run_dir / "report.json", report)
    print(json.dumps(report, indent=2))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        raise SystemExit(worker(sys.argv[2]))
    raise SystemExit(main())

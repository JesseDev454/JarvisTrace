"""GPU Resource Manager and Hardware Telemetry for 8 GB VRAM RTX 4060 deployment.

Enforces bounded VRAM consumption via lazy loading, explicit LRU eviction,
model lifecycle tracking, and optional CPU fallback so recording and live
viewing are never disrupted by AI inference out-of-memory conditions.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import logging
import threading
import time
from typing import Any, Callable, Iterator

import psutil

logger = logging.getLogger(__name__)


@dataclass
class LoadedModelEntry:
    model_id: str
    handle: Any
    estimated_vram_mb: float
    actual_vram_delta_mb: float
    load_seconds: float
    loaded_at: float
    last_used_at: float
    pinned: bool = False
    use_count: int = 0
    unload_fn: Callable[[Any], None] | None = None
    device: str = "cpu"


@dataclass
class TelemetrySample:
    label: str
    wall_seconds: float = 0.0
    peak_vram_allocated_mb: float = 0.0
    peak_vram_reserved_mb: float = 0.0
    nvml_used_mb: float | None = None
    nvml_total_mb: float | None = None
    nvml_gpu_util_pct: float | None = None
    nvml_temp_c: float | None = None
    ram_rss_mb: float = 0.0
    system_ram_available_mb: float = 0.0
    cpu_percent: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "wall_seconds": round(self.wall_seconds, 4),
            "peak_vram_allocated_mb": round(self.peak_vram_allocated_mb, 2),
            "peak_vram_reserved_mb": round(self.peak_vram_reserved_mb, 2),
            "nvml_used_mb": round(self.nvml_used_mb, 2) if self.nvml_used_mb is not None else None,
            "nvml_total_mb": round(self.nvml_total_mb, 2) if self.nvml_total_mb is not None else None,
            "nvml_gpu_util_pct": self.nvml_gpu_util_pct,
            "nvml_temp_c": self.nvml_temp_c,
            "ram_rss_mb": round(self.ram_rss_mb, 2),
            "system_ram_available_mb": round(self.system_ram_available_mb, 2),
            "cpu_percent": round(self.cpu_percent, 2),
            **self.extra,
        }


def read_nvml_stats(device_index: int = 0) -> dict[str, Any]:
    """Read board-level GPU stats via NVML when available; fails safe without raising."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        return {
            "nvml_used_mb": mem.used / (1024 ** 2),
            "nvml_total_mb": mem.total / (1024 ** 2),
            "nvml_gpu_util_pct": float(util.gpu),
            "nvml_temp_c": float(temp),
        }
    except Exception:
        return {}


def release_gpu_memory() -> None:
    """Force garbage collection and release PyTorch CUDA allocator caches."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


@contextmanager
def gpu_telemetry_scope(label: str, device_index: int = 0) -> Iterator[TelemetrySample]:
    """Context manager measuring wall time, peak CUDA VRAM, NVML, RAM, and CPU."""
    sample = TelemetrySample(label=label)
    proc = psutil.Process()
    proc.cpu_percent(interval=None)
    has_cuda = False
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            torch.cuda.synchronize(device_index)
            torch.cuda.reset_peak_memory_stats(device_index)
    except Exception:
        has_cuda = False

    t0 = time.perf_counter()
    try:
        yield sample
    finally:
        if has_cuda:
            import torch
            torch.cuda.synchronize(device_index)
            sample.peak_vram_allocated_mb = torch.cuda.max_memory_allocated(device_index) / (1024 ** 2)
            sample.peak_vram_reserved_mb = torch.cuda.max_memory_reserved(device_index) / (1024 ** 2)
        sample.wall_seconds = time.perf_counter() - t0
        sample.ram_rss_mb = proc.memory_info().rss / (1024 ** 2)
        sample.system_ram_available_mb = psutil.virtual_memory().available / (1024 ** 2)
        sample.cpu_percent = proc.cpu_percent(interval=None)
        nvml = read_nvml_stats(device_index)
        sample.nvml_used_mb = nvml.get("nvml_used_mb")
        sample.nvml_total_mb = nvml.get("nvml_total_mb")
        sample.nvml_gpu_util_pct = nvml.get("nvml_gpu_util_pct")
        sample.nvml_temp_c = nvml.get("nvml_temp_c")


class GPUResourceManager:
    """Thread-safe VRAM-budgeted lazy model loader and LRU evictor for 8 GB GPUs.

    On an RTX 4060 Laptop GPU (8,188 MiB total, WDDM shared), keeping the active
    PyTorch budget under ``vram_budget_mb`` (default 5,800 MiB) prevents WDDM
    system-RAM spill and OOM crashes when combining detection, embedding, OCR,
    local feature matching, and on-demand VLM reranking.
    """

    def __init__(
        self,
        vram_budget_mb: float = 5800.0,
        device_index: int = 0,
        allow_cpu_fallback: bool | None = None,
        headroom_mb: float = 512.0,
    ) -> None:
        import os

        self.vram_budget_mb = float(vram_budget_mb)
        self.device_index = int(device_index)
        env_headroom = os.getenv("JARVISTRACE_VRAM_HEADROOM_MB")
        self.headroom_mb = max(0.0, float(env_headroom if env_headroom is not None else headroom_mb))
        if allow_cpu_fallback is None:
            self.allow_cpu_fallback = os.getenv("JARVISTRACE_ALLOW_CPU_FALLBACK", "1").strip() != "0"
        else:
            self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self._lock = threading.RLock()
        self._loaded: OrderedDict[str, LoadedModelEntry] = OrderedDict()
        self._eviction_count = 0

    def current_allocated_mb(self) -> float:
        try:
            import torch
            if torch.cuda.is_available():
                return torch.cuda.memory_allocated(self.device_index) / (1024 ** 2)
        except Exception:
            pass
        return sum(e.estimated_vram_mb for e in self._loaded.values())

    def free_device_mb(self) -> float:
        try:
            import torch
            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info(self.device_index)
                free_mb = free / (1024 ** 2)
                board = read_nvml_stats(self.device_index)
                if board:
                    free_mb = min(free_mb, board["nvml_total_mb"] - board["nvml_used_mb"])
                return max(0, free_mb)
        except Exception:
            pass
        return self.vram_budget_mb

    def _evict_entry(self, model_id: str) -> None:
        entry = self._loaded.pop(model_id, None)
        if entry is None:
            return
        try:
            if entry.unload_fn is not None:
                entry.unload_fn(entry.handle)
            elif hasattr(entry.handle, "to"):
                entry.handle.to("cpu")
        except Exception as exc:
            logger.debug("Non-fatal error while unloading %s: %s", model_id, exc)
        del entry
        self._eviction_count += 1
        release_gpu_memory()

    def ensure_headroom(self, needed_mb: float, exclude: set[str] | None = None) -> bool:
        """Evict unpinned LRU models until ``needed_mb`` fits within the VRAM budget."""
        exclude = exclude or set()
        flushed_cache = False
        with self._lock:
            while True:
                allocated = self.current_allocated_mb()
                tracked_est = sum(e.estimated_vram_mb for e in self._loaded.values())
                used = max(allocated, tracked_est)
                free_hw = self.free_device_mb()
                if (used + needed_mb <= self.vram_budget_mb) and (free_hw >= needed_mb + self.headroom_mb):
                    return True
                victim = next(
                    (mid for mid, entry in self._loaded.items() if not entry.pinned and mid not in exclude),
                    None,
                )
                if victim is None:
                    # Flush empty PyTorch CUDA caching-allocator blocks once before declaring insufficient VRAM
                    if not flushed_cache:
                        flushed_cache = True
                        release_gpu_memory()
                        continue
                    return False
                logger.info("Evicting GPU model '%s' to make room for %.1f MiB", victim, needed_mb)
                self._evict_entry(victim)

    def acquire(
        self,
        model_id: str,
        loader: Callable[[str], Any],
        *,
        estimated_vram_mb: float = 512.0,
        pinned: bool = False,
        unload_fn: Callable[[Any], None] | None = None,
        prefer_device: str | None = None,
    ) -> Any:
        """Return a loaded model handle, loading lazily and evicting LRU models if required."""
        with self._lock:
            if model_id in self._loaded:
                entry = self._loaded[model_id]
                entry.last_used_at = time.monotonic()
                entry.use_count += 1
                self._loaded.move_to_end(model_id)
                return entry.handle

            device = prefer_device
            if device is None:
                try:
                    import torch
                    device = f"cuda:{self.device_index}" if torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"

            if device.startswith("cuda"):
                has_room = self.ensure_headroom(estimated_vram_mb)
                if not has_room:
                    if self.allow_cpu_fallback:
                        logger.warning(
                            "Insufficient VRAM for %s (needs %.1f MiB, budget %.1f MiB); falling back to CPU",
                            model_id,
                            estimated_vram_mb,
                            self.vram_budget_mb,
                        )
                        device = "cpu"
                    else:
                        raise MemoryError(
                            f"VRAM budget exceeded for {model_id}: requested {estimated_vram_mb:.1f} MiB"
                        )

            before_mb = self.current_allocated_mb()
            t0 = time.perf_counter()
            try:
                handle = loader(device)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and device.startswith("cuda"):
                    logger.warning("CUDA OOM loading %s; evicting all unpinned models and retrying", model_id)
                    self.unload_all(keep_pinned=True)
                    try:
                        handle = loader(device)
                    except RuntimeError:
                        if self.allow_cpu_fallback:
                            release_gpu_memory()
                            device = "cpu"
                            handle = loader(device)
                        else:
                            raise
                else:
                    raise
            load_s = time.perf_counter() - t0
            after_mb = self.current_allocated_mb()
            delta_mb = max(0.0, after_mb - before_mb) if device.startswith("cuda") else 0.0
            now = time.monotonic()
            self._loaded[model_id] = LoadedModelEntry(
                model_id=model_id,
                handle=handle,
                estimated_vram_mb=estimated_vram_mb if device.startswith("cuda") else 0.0,
                actual_vram_delta_mb=delta_mb,
                load_seconds=load_s,
                loaded_at=now,
                last_used_at=now,
                pinned=pinned,
                use_count=1,
                unload_fn=unload_fn,
                device=device,
            )
            return handle

    def unload(self, model_id: str) -> None:
        with self._lock:
            self._evict_entry(model_id)

    def unload_all(self, *, keep_pinned: bool = False) -> None:
        with self._lock:
            targets = [mid for mid, entry in self._loaded.items() if not (keep_pinned and entry.pinned)]
            for mid in targets:
                self._evict_entry(mid)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "vram_budget_mb": self.vram_budget_mb,
                "current_allocated_mb": round(self.current_allocated_mb(), 2),
                "headroom_mb": self.headroom_mb,
                "free_device_mb": round(self.free_device_mb(), 2),
                "eviction_count": self._eviction_count,
                "loaded_models": [
                    {
                        "model_id": e.model_id,
                        "estimated_vram_mb": e.estimated_vram_mb,
                        "actual_vram_delta_mb": round(e.actual_vram_delta_mb, 2),
                        "load_seconds": round(e.load_seconds, 3),
                        "use_count": e.use_count,
                        "pinned": e.pinned,
                        "device": e.device,
                    }
                    for e in self._loaded.values()
                ],
            }


def assert_adapter_on_cuda(adapter: Any, label: str = "model") -> str:
    """Fail-fast safeguard verifying a GPU adapter's actual PyTorch parameters reside on CUDA."""
    dev_attr = str(getattr(adapter, "device", ""))
    inner = getattr(adapter, "_inner", None)
    net = (
        getattr(adapter, "_model", None)
        or getattr(adapter, "_net", None)
        or (getattr(inner, "_model", None) if inner is not None else None)
    )
    param_dev = ""
    if net is not None and hasattr(net, "parameters"):
        try:
            first_p = next(net.parameters())
            param_dev = str(first_p.device)
        except StopIteration:
            param_dev = ""
    if param_dev:
        if not param_dev.startswith("cuda"):
            raise RuntimeError(
                f"FAIL-FAST CPU FALLBACK GUARD: '{label}' parameters are on '{param_dev}' (expected cuda)!"
            )
        return param_dev
    if not dev_attr.startswith("cuda"):
        raise RuntimeError(
            f"FAIL-FAST CPU FALLBACK GUARD: '{label}' device is '{dev_attr}' (expected cuda)!"
        )
    return dev_attr


_GLOBAL_MANAGER: GPUResourceManager | None = None
_GLOBAL_LOCK = threading.Lock()


def get_gpu_manager(vram_budget_mb: float = 5800.0) -> GPUResourceManager:
    global _GLOBAL_MANAGER
    with _GLOBAL_LOCK:
        if _GLOBAL_MANAGER is None:
            import os
            _GLOBAL_MANAGER = GPUResourceManager(vram_budget_mb=float(os.getenv("JARVISTRACE_VRAM_BUDGET_MB", vram_budget_mb)))
        return _GLOBAL_MANAGER

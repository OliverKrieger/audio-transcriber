from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GpuThermalConfig:
    """Temperature limits used to gate and suspend GPU workloads."""

    enabled: bool = True
    device_index: int = 0
    pause_temp_c: int = 84
    resume_temp_c: int = 75
    poll_seconds: float = 1.0

    def validate(self) -> None:
        if self.device_index < 0:
            raise ValueError("GPU device index must be zero or greater")
        if self.pause_temp_c <= 0:
            raise ValueError("GPU pause temperature must be greater than zero")
        if self.resume_temp_c <= 0:
            raise ValueError("GPU resume temperature must be greater than zero")
        if self.resume_temp_c >= self.pause_temp_c:
            raise ValueError("GPU resume temperature must be lower than pause temperature")
        if self.poll_seconds <= 0:
            raise ValueError("GPU thermal poll interval must be greater than zero")


class GpuThermalController:
    """Monitor an NVIDIA GPU and thermally gate an isolated worker process.

    The controller intentionally lives outside pyannote. Before a worker starts,
    it waits until the GPU is below the configured pause threshold. While the
    worker runs on POSIX systems, it suspends the process with SIGSTOP when the
    threshold is reached and resumes it with SIGCONT only after the GPU cools to
    the lower resume threshold.

    Suspending the process prevents it from scheduling further CUDA work. A
    small amount of already-submitted GPU work may still complete, so the pause
    temperature should leave headroom below the hardware/driver limit.
    """

    def __init__(self, config: GpuThermalConfig) -> None:
        config.validate()
        self.config = config
        self._pynvml: Any | None = None
        self._handle: Any | None = None
        self._initialized = False

    @property
    def can_suspend_process(self) -> bool:
        return (
            os.name == "posix"
            and hasattr(signal, "SIGSTOP")
            and hasattr(signal, "SIGCONT")
        )

    def __enter__(self) -> GpuThermalController:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def start(self) -> None:
        if not self.config.enabled or self._initialized:
            return

        try:
            import pynvml
        except ImportError as exc:
            raise RuntimeError(
                "GPU thermal protection requires the 'nvidia-ml-py' package. "
                "Run 'uv sync' before using CUDA diarization."
            ) from exc

        try:
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.config.device_index)
        except Exception as exc:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            raise RuntimeError(
                f"Could not initialize NVIDIA GPU thermal monitoring for device "
                f"{self.config.device_index}: {exc}"
            ) from exc

        self._pynvml = pynvml
        self._handle = handle
        self._initialized = True

        name = self._device_name()
        print(
            f"  GPU thermal guard: {name} | pause at {self.config.pause_temp_c}°C | "
            f"resume at {self.config.resume_temp_c}°C | poll {self.config.poll_seconds:g}s",
            flush=True,
        )
        if not self.can_suspend_process:
            print(
                "  ⚠ This platform cannot suspend/resume the diarization worker; "
                "thermal protection is limited to pre-worker gating.",
                flush=True,
            )

    def close(self) -> None:
        if not self._initialized or self._pynvml is None:
            return
        try:
            self._pynvml.nvmlShutdown()
        finally:
            self._initialized = False
            self._handle = None
            self._pynvml = None

    def temperature_c(self) -> int:
        if not self.config.enabled:
            raise RuntimeError("GPU thermal controller is disabled")
        if not self._initialized:
            self.start()
        assert self._pynvml is not None
        assert self._handle is not None
        return int(
            self._pynvml.nvmlDeviceGetTemperature(
                self._handle,
                self._pynvml.NVML_TEMPERATURE_GPU,
            )
        )

    def wait_until_safe(self, *, reason: str = "GPU workload") -> None:
        """Block only while the GPU is at or above the hot threshold."""
        if not self.config.enabled:
            return

        temperature = self.temperature_c()
        if temperature < self.config.pause_temp_c:
            print(f"  GPU {temperature}°C — ready for {reason}", flush=True)
            return

        print(
            f"  ❄ GPU {temperature}°C — waiting before {reason} "
            f"(resume ≤ {self.config.resume_temp_c}°C)",
            flush=True,
        )
        self._wait_for_resume_temperature()
        print(f"  ✔ GPU cooled to {self.temperature_c()}°C — resuming", flush=True)

    def monitor_process(self, process: subprocess.Popen[Any], *, label: str) -> int:
        """Watch a worker and suspend/resume it as GPU temperature changes."""
        if not self.config.enabled:
            return process.wait()

        paused = False
        try:
            while process.poll() is None:
                temperature = self.temperature_c()

                if (
                    self.can_suspend_process
                    and not paused
                    and temperature >= self.config.pause_temp_c
                ):
                    process.send_signal(signal.SIGSTOP)
                    paused = True
                    print(
                        f"\n  🔥 GPU {temperature}°C — pausing {label}; "
                        f"resume ≤ {self.config.resume_temp_c}°C",
                        flush=True,
                    )

                if paused:
                    if temperature <= self.config.resume_temp_c:
                        process.send_signal(signal.SIGCONT)
                        paused = False
                        print(
                            f"  ✔ GPU {temperature}°C — resumed {label}",
                            flush=True,
                        )
                    else:
                        time.sleep(self.config.poll_seconds)
                        continue

                time.sleep(self.config.poll_seconds)
        finally:
            # Never leave a live worker permanently stopped if monitoring itself
            # exits because of an exception or Ctrl+C.
            if paused and process.poll() is None and self.can_suspend_process:
                try:
                    process.send_signal(signal.SIGCONT)
                except ProcessLookupError:
                    pass

        return process.wait()

    def _wait_for_resume_temperature(self) -> None:
        while True:
            temperature = self.temperature_c()
            if temperature <= self.config.resume_temp_c:
                return
            time.sleep(self.config.poll_seconds)

    def _device_name(self) -> str:
        assert self._pynvml is not None
        assert self._handle is not None
        try:
            name = self._pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(name, bytes):
                return name.decode("utf-8", errors="replace")
            return str(name)
        except Exception:
            return f"NVIDIA GPU {self.config.device_index}"

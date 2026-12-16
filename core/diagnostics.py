"""Controlled, throttled diagnostic logging for simulation and AI lifecycle events."""

from __future__ import annotations

import logging
import time


def configure_diagnostics_logger() -> logging.Logger:
    """Configure a clean console logger for NEURAL PLAYGROUND without duplicate handlers."""
    logger = logging.getLogger("neural_playground")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


class ThrottledDiagnosticLogger:
    """Emits structured simulation and AI telemetry logs at a safe bounded interval."""

    def __init__(self, interval_seconds: float = 1.0) -> None:
        self.logger = configure_diagnostics_logger()
        self.interval_seconds = max(0.1, float(interval_seconds))
        self._last_log_time: float = 0.0

    def log_event(self, message: str) -> None:
        """Log discrete lifecycle transitions immediately."""
        self.logger.info(message)

    def log_warning(self, message: str) -> None:
        self.logger.warning(message)

    def log_telemetry(
        self,
        mode: str,
        sim_rate_hz: float,
        bird_y: float,
        bird_vy: float,
        next_pipe_x: float | None,
        inputs: tuple[float, ...] | list[float] | None = None,
        output: float | None = None,
        decision: str | None = None,
        genome_id: int | None = None,
        generation: int | None = None,
    ) -> None:
        """Log continuous simulation and AI telemetry at most once per interval_seconds."""
        now = time.perf_counter()
        if (now - self._last_log_time) < self.interval_seconds:
            return
        self._last_log_time = now

        pipe_str = f"{next_pipe_x:.1f}" if next_pipe_x is not None else "none"
        if inputs is not None and output is not None and decision is not None:
            in_fmt = ", ".join(f"{v:+.2f}" for v in inputs)
            self.logger.info(
                "[%s] rate=%.1fHz G#%s(gen=%s) bird=(y=%.1f, vy=%.1f) pipe_x=%s "
                "in=[%s] out=%.3f -> %s",
                mode,
                sim_rate_hz,
                genome_id,
                generation,
                bird_y,
                bird_vy,
                pipe_str,
                in_fmt,
                output,
                decision,
            )
        else:
            self.logger.info(
                "[%s] rate=%.1fHz bird=(y=%.1f, vy=%.1f) pipe_x=%s",
                mode,
                sim_rate_hz,
                bird_y,
                bird_vy,
                pipe_str,
            )

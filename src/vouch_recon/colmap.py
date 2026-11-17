"""Thin wrapper around the COLMAP command-line interface.

COLMAP renamed several options between releases (for example
``SiftExtraction.use_gpu`` became ``FeatureExtraction.use_gpu``). The wrapper reads
each command's ``-h`` output once and picks the option names the installed binary
accepts, so the same pipeline runs against a distro package and a current build.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)


class ColmapError(RuntimeError):
    pass


def _bool(value: bool) -> str:
    return "1" if value else "0"


@dataclass
class Colmap:
    binary: str = field(default_factory=lambda: os.environ.get("COLMAP_BIN", "colmap"))
    _help_cache: dict[str, str] = field(default_factory=dict, repr=False)

    # -- discovery ---------------------------------------------------------
    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.setdefault("QT_QPA_PLATFORM", "offscreen")  # headless servers have no display
        return env

    def help_text(self, command: str | None = None) -> str:
        key = command or ""
        if key not in self._help_cache:
            args = [self.binary] + ([command, "-h"] if command else ["-h"])
            proc = subprocess.run(args, capture_output=True, text=True, env=self._env())
            self._help_cache[key] = (proc.stdout or "") + (proc.stderr or "")
        return self._help_cache[key]

    def version(self) -> str:
        match = re.search(r"COLMAP (\d+\.\d+(?:\.\d+)?)", self.help_text())
        return match.group(1) if match else "unknown"

    def supports(self, command: str, option: str) -> bool:
        return f"--{option} " in self.help_text(command) or f"--{option}\n" in self.help_text(command)

    def first_supported(self, command: str, *options: str) -> str | None:
        for option in options:
            if self.supports(command, option):
                return option
        return None

    # -- execution ---------------------------------------------------------
    def run(self, command: str, options: dict[str, object], log_path: Path | None = None) -> str:
        args = [self.binary, command]
        for key, value in options.items():
            if value is None:
                continue
            args += [f"--{key}", _bool(value) if isinstance(value, bool) else str(value)]
        log.info("$ %s", " ".join(args))
        start = time.monotonic()
        proc = subprocess.run(args, capture_output=True, text=True, env=self._env())
        output = (proc.stdout or "") + (proc.stderr or "")
        if log_path is not None:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(f"$ {' '.join(args)}\n{output}\n")
        if proc.returncode != 0:
            raise ColmapError(f"colmap {command} failed ({proc.returncode}):\n{output[-3000:]}")
        log.info("colmap %s finished in %.1fs", command, time.monotonic() - start)
        return output

    # -- option helpers used by the pipeline -------------------------------
    def extraction_options(
        self, *, use_gpu: bool, max_image_size: int | None, max_num_features: int | None,
        num_threads: int = -1,
    ) -> dict[str, object]:
        cmd = "feature_extractor"
        opts: dict[str, object] = {}
        gpu = self.first_supported(cmd, "FeatureExtraction.use_gpu", "SiftExtraction.use_gpu")
        if gpu:
            opts[gpu] = use_gpu
        threads = self.first_supported(cmd, "FeatureExtraction.num_threads", "SiftExtraction.num_threads")
        if threads:
            opts[threads] = num_threads
        if max_image_size:
            size = self.first_supported(cmd, "FeatureExtraction.max_image_size", "SiftExtraction.max_image_size")
            if size:
                opts[size] = max_image_size
        if max_num_features:
            opts["SiftExtraction.max_num_features"] = max_num_features
        return opts

    def matching_options(self, command: str, *, use_gpu: bool, num_threads: int = -1) -> dict[str, object]:
        opts: dict[str, object] = {}
        gpu = self.first_supported(command, "FeatureMatching.use_gpu", "SiftMatching.use_gpu")
        if gpu:
            opts[gpu] = use_gpu
        threads = self.first_supported(command, "FeatureMatching.num_threads", "SiftMatching.num_threads")
        if threads:
            opts[threads] = num_threads
        return opts

#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Google Colab runner and helper module for Google GNM.

Works both as a standalone CLI in Google Colab cells and as an importable
Python module:

  CLI examples:
    !python scripts/colab_gnm.py setup --mode predict-all --install --install-system-deps
    !python scripts/colab_gnm.py shape --variant head --expression happy --identity-seed 42
    !python scripts/colab_gnm.py shape --variant body --identity-seed 7 --export-format both
    !python scripts/colab_gnm.py predict-image --input single_image/image_01.jpg --mode fit --profile balanced --openxr
    !python scripts/colab_gnm.py predict-video --input video/set_01/clip_01.mp4 --mode gmr --max-frames 30 --scale 0.5 --openxr --postprocess-openxr

  Python import example:
    from scripts import colab_gnm
    colab_gnm.configure_colab_env(drive_cache_dir="/content/drive/MyDrive/gnm_cache")
    colab_gnm.run_shape_demo(variant="head", expression="happy", identity_seed=42)

This module intentionally avoids importing heavy ML/graphics libraries
(`numpy`, `jax`, `tensorflow`, `mitsuba`, `trimesh`, `gnm`) at import time so
that `configure_colab_env()` and `install_for_colab()` can safely configure
environment variables (such as `XLA_PYTHON_CLIENT_PREALLOCATE=false` and
`GNM_CACHE_DIR`) before JAX, TensorFlow, or Mitsuba initialize.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import dataclasses
import gc
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any
import warnings

MIN_PYTHON_VERSION: tuple[int, int] = (3, 12)
DEFAULT_REPO_URL: str = "https://github.com/google/GNM.git"
COLAB_DRIVE_MOUNT_ROOT: str = "/content/drive/MyDrive"
DEFAULT_DRIVE_CACHE_DIR: str = "/content/drive/MyDrive/gnm_cache"

# Supported `setup --mode` installation targets mapped to `pyproject.toml` extras.
INSTALL_MODE_EXTRAS: dict[str, str | None] = {
    "shape": None,
    "shape-mitsuba": "mitsuba",
    "predict": "predict",
    "predict-all": "predict-all",
    "all": "all",
}


@dataclasses.dataclass(frozen=True, kw_only=True)
class PredictionProfile:
  """Model preset and step-budget profile tuned for Google Colab runtimes.

  Attributes:
    name: Profile identifier (`"fast-cpu"`, `"balanced"`, or `"high-gpu"`).
    detector_preset: `LandmarkModelPreset` string value for face detection /
      tracking (`"edge_xxs"` or `"vit_large"`).
    landmark_preset: `LandmarkModelPreset` string value for dense 729-point
      2D landmark regression (`"edge_xxs"` or `"vit_large"`).
    gmr_preset: `GMRModelPreset` string value for 3D GNM Head regression.
    default_image_fit_steps: Default single-image `FirstOrderFitter` step count
      when `--steps` is not explicitly specified.
    default_video_fit_steps: Default per-stage video `FirstOrderFitter` step
      count when `--steps` is not explicitly specified.
    description: Human-readable summary of runtime trade-offs.
  """

  name: str
  detector_preset: str
  landmark_preset: str
  gmr_preset: str
  default_image_fit_steps: int
  default_video_fit_steps: int
  description: str


PREDICTION_PROFILES: dict[str, PredictionProfile] = {
    "fast-cpu": PredictionProfile(
        name="fast-cpu",
        detector_preset="edge_xxs",
        landmark_preset="edge_xxs",
        gmr_preset="vit_large",
        default_image_fit_steps=400,
        default_video_fit_steps=300,
        description=(
            "Low-RAM / Colab Free CPU profile: lightweight edge_xxs (~33 MB)"
            " for detection & landmarks + vit_large GMR, shorter default fit."
        ),
    ),
    "balanced": PredictionProfile(
        name="balanced",
        detector_preset="edge_xxs",
        landmark_preset="vit_large",
        gmr_preset="vit_large",
        default_image_fit_steps=1000,
        default_video_fit_steps=600,
        description=(
            "Recommended Colab T4/CPU profile: fast edge_xxs detector with"
            " high-accuracy vit_large landmarks and GMR."
        ),
    ),
    "high-gpu": PredictionProfile(
        name="high-gpu",
        detector_preset="vit_large",
        landmark_preset="vit_large",
        gmr_preset="vit_large",
        default_image_fit_steps=2000,
        default_video_fit_steps=2000,
        description=(
            "Maximum accuracy GPU profile: vit_large for detector, landmarks,"
            " and GMR with full 2000-step fitting schedule."
        ),
    ),
}


def resolve_prediction_profile(profile: str) -> PredictionProfile:
  """Resolves a Colab prediction profile name to a `PredictionProfile`.

  Args:
    profile: One of `"fast-cpu"`, `"balanced"`, or `"high-gpu"`
      (case-insensitive).

  Returns:
    The corresponding `PredictionProfile`.

  Raises:
    ValueError: If `profile` is not a recognized profile name.
  """
  key = profile.strip().lower()
  if key not in PREDICTION_PROFILES:
    supported = ", ".join(sorted(PREDICTION_PROFILES))
    raise ValueError(
        f"Unknown prediction profile {profile!r}. Choose one of: {supported}."
    )
  return PREDICTION_PROFILES[key]


# ---------------------------------------------------------------------------
# Environment setup, installation, and diagnostics (zero heavy imports)
# ---------------------------------------------------------------------------


def check_python_version(
    version_info: tuple[int, ...] | None = None,
) -> tuple[bool, str]:
  """Checks whether the active Python interpreter satisfies GNM's >=3.12 floor.

  GNM uses PEP 695 generic type parameter syntax (e.g., `def take[T](...)`),
  which raises `SyntaxError` on Python <= 3.11.

  Args:
    version_info: Optional `(major, minor, ...)` tuple for testing. Defaults to
      `sys.version_info[:3]`.

  Returns:
    Tuple `(is_supported, message)`.
  """
  actual = tuple(version_info) if version_info is not None else tuple(
      sys.version_info[:3]
  )
  major, minor = actual[0], actual[1]
  version_str = ".".join(str(part) for part in actual[:3])
  if (major, minor) >= MIN_PYTHON_VERSION:
    return (
        True,
        f"Python {version_str} meets GNM requirement (>="
        f" {MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]}).",
    )
  return (
      False,
      f"Python {version_str} is not supported by GNM. GNM requires Python"
      f" >={MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]} (PEP 695 syntax).\n"
      "In Google Colab: open 'Runtime -> Change runtime type' and select a"
      " current Python 3.12+ runtime (or create a fresh Colab session).",
  )


def is_colab_runtime() -> bool:
  """Returns True when running inside a Google Colab runtime."""
  return (
      "google.colab" in sys.modules
      or "COLAB_RELEASE_TAG" in os.environ
      or "COLAB_GPU" in os.environ
  )


def _try_read_colab_secret(secret_name: str) -> str | None:
  """Reads a secret from `google.colab.userdata` if available, else None."""
  try:
    from google.colab import userdata  # type: ignore[import-not-found]
  except Exception:  # pylint: disable=broad-exception-caught
    return None
  try:
    value = userdata.get(secret_name)
    return value.strip() if isinstance(value, str) and value.strip() else None
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def configure_colab_env(
    *,
    drive_cache_dir: str | os.PathLike[str] | None = None,
    hf_token: str | None = None,
    disable_jax_preallocate: bool = True,
    tf_log_level: str = "3",
    force_cache_override: bool = False,
    colab_drive_root: str | os.PathLike[str] = COLAB_DRIVE_MOUNT_ROOT,
) -> dict[str, str]:
  """Configures Colab-friendly environment variables BEFORE heavy imports.

  Call this before importing `jax`, `tensorflow`, `mitsuba`, or `gnm`:
  - Disables JAX's 75% VRAM preallocation (`XLA_PYTHON_CLIENT_PREALLOCATE=false`)
    so JAX and Mitsuba CUDA can coexist on a 15 GB Colab T4 GPU.
  - Quiets verbose TensorFlow C++ logs (`TF_CPP_MIN_LOG_LEVEL=3`).
  - Configures persistent model caching (`GNM_CACHE_DIR` and
    `GNM_PREDICTION_CACHE_DIR`), automatically using Google Drive when
    `drive_cache_dir` is given or `/content/drive/MyDrive` is already mounted.
  - Optionally sets `HF_TOKEN` (from argument, existing env, or Colab Secrets)
    without ever printing or returning the secret value.

  Args:
    drive_cache_dir: Optional explicit cache root (e.g.,
      `"/content/drive/MyDrive/gnm_cache"`).
    hf_token: Optional Hugging Face token to avoid shared-IP Colab rate limits.
    disable_jax_preallocate: If True, sets
      `XLA_PYTHON_CLIENT_PREALLOCATE="false"` when unset.
    tf_log_level: Value for `TF_CPP_MIN_LOG_LEVEL` (default `"3"`).
    force_cache_override: If True, overwrites existing `GNM_CACHE_DIR` /
      `GNM_PREDICTION_CACHE_DIR` env vars when a cache root is resolved.
    colab_drive_root: Path checked to detect a mounted Google Drive (injectable
      for unit tests).

  Returns:
    Dictionary summarizing the configured environment variables (excluding any
    raw secret token values).
  """
  if disable_jax_preallocate:
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  if tf_log_level:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", str(tf_log_level))

  resolved_cache_root: Path | None = None
  if drive_cache_dir is not None and str(drive_cache_dir).strip():
    resolved_cache_root = Path(drive_cache_dir).expanduser()
    force_cache_override = True
  elif os.environ.get("GNM_CACHE_DIR"):
    resolved_cache_root = Path(os.environ["GNM_CACHE_DIR"]).expanduser()
  elif Path(colab_drive_root).exists():
    resolved_cache_root = Path(colab_drive_root) / "gnm_cache"

  if resolved_cache_root is not None:
    prediction_cache_dir = resolved_cache_root / "prediction"
    if force_cache_override or not os.environ.get("GNM_CACHE_DIR"):
      os.environ["GNM_CACHE_DIR"] = str(resolved_cache_root)
    if force_cache_override or not os.environ.get("GNM_PREDICTION_CACHE_DIR"):
      os.environ["GNM_PREDICTION_CACHE_DIR"] = str(prediction_cache_dir)
    for directory in (
        Path(os.environ["GNM_CACHE_DIR"]),
        Path(os.environ["GNM_PREDICTION_CACHE_DIR"]),
    ):
      try:
        directory.mkdir(parents=True, exist_ok=True)
      except OSError as exc:
        warnings.warn(
            f"Could not create cache directory {directory}: {exc}",
            stacklevel=2,
        )

  token_value = hf_token.strip() if isinstance(hf_token, str) else ""
  if token_value:
    os.environ["HF_TOKEN"] = token_value
  elif not (
      os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
  ):
    colab_secret = _try_read_colab_secret("HF_TOKEN")
    if colab_secret:
      os.environ["HF_TOKEN"] = colab_secret

  has_hf_token = bool(
      os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
  )
  return {
      "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get(
          "XLA_PYTHON_CLIENT_PREALLOCATE", ""
      ),
      "TF_CPP_MIN_LOG_LEVEL": os.environ.get("TF_CPP_MIN_LOG_LEVEL", ""),
      "GNM_CACHE_DIR": os.environ.get(
          "GNM_CACHE_DIR", str(Path.home() / ".cache" / "gnm" / "models")
      ),
      "GNM_PREDICTION_CACHE_DIR": os.environ.get(
          "GNM_PREDICTION_CACHE_DIR",
          str(Path.home() / ".cache" / "gnm" / "prediction"),
      ),
      "hf_token_configured": "yes" if has_hf_token else "no",
  }


def detect_nvidia_gpu() -> dict[str, Any]:
  """Detects NVIDIA GPU availability via `nvidia-smi` without importing JAX."""
  if shutil.which("nvidia-smi") is None:
    return {"available": False, "gpus": []}
  try:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
  except (OSError, subprocess.SubprocessError):
    return {"available": False, "gpus": []}

  if result.returncode != 0:
    return {"available": False, "gpus": []}
  gpus = [
      line.strip() for line in result.stdout.splitlines() if line.strip()
  ]
  return {"available": bool(gpus), "gpus": gpus}


def build_pip_install_command(
    mode: str,
    *,
    repo_url: str = DEFAULT_REPO_URL,
    local_repo_dir: str | os.PathLike[str] | None = None,
    editable: bool = False,
    quiet: bool = False,
) -> list[str]:
  """Builds the `pip install` command for a requested Colab installation mode.

  Args:
    mode: One of `"shape"`, `"shape-mitsuba"`, `"predict"`, `"predict-all"`, or
      `"all"`.
    repo_url: Git URL for remote installation when `local_repo_dir` is None.
    local_repo_dir: Optional path to a local clone of GNM.
    editable: If True and `local_repo_dir` is given, installs with `-e`.
    quiet: If True, passes `-q` to pip.

  Returns:
    Command list suitable for `subprocess.run(...)`.

  Raises:
    ValueError: If `mode` is not in `INSTALL_MODE_EXTRAS`.
  """
  if mode not in INSTALL_MODE_EXTRAS:
    supported = ", ".join(INSTALL_MODE_EXTRAS)
    raise ValueError(
        f"Unsupported install mode {mode!r}. Expected one of: {supported}."
    )
  extra = INSTALL_MODE_EXTRAS[mode]
  cmd = [sys.executable, "-m", "pip", "install"]
  if quiet:
    cmd.append("-q")

  if local_repo_dir is not None:
    target = str(Path(local_repo_dir))
    spec = f"{target}[{extra}]" if extra else target
    if editable:
      cmd.extend(["-e", spec])
    else:
      cmd.append(spec)
  else:
    if extra:
      spec = f"google-gnm[{extra}] @ git+{repo_url}"
    else:
      spec = f"git+{repo_url}"
    cmd.append(spec)
  return cmd


def _get_package_version(dist_name: str) -> str | None:
  """Returns installed distribution version or None if not installed."""
  try:
    return importlib.metadata.version(dist_name)
  except importlib.metadata.PackageNotFoundError:
    return None


def _check_jax_devices() -> tuple[list[str], str | None]:
  """Returns `(device_strings, error_message)` if JAX is installed."""
  if importlib.util.find_spec("jax") is None:
    return ([], "not installed")
  try:
    import jax  # pylint: disable=import-outside-toplevel

    devices = [str(dev) for dev in jax.devices()]
    return (devices, None)
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return ([], f"error querying jax.devices(): {exc}")


def _check_mitsuba_variants() -> tuple[list[str], str | None]:
  """Returns `(variants, error_message)` if Mitsuba is installed."""
  if importlib.util.find_spec("mitsuba") is None:
    return ([], "not installed")
  try:
    import mitsuba as mi  # pylint: disable=import-outside-toplevel

    return (list(mi.variants()), None)
  except Exception as exc:  # pylint: disable=broad-exception-caught
    return ([], f"error querying mitsuba.variants(): {exc}")


def install_for_colab(
    mode: str = "predict-all",
    *,
    install_python_deps: bool = True,
    install_system_deps: bool = False,
    repo_url: str = DEFAULT_REPO_URL,
    local_repo_dir: str | os.PathLike[str] | None = None,
    editable: bool = False,
    quiet: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
  """Installs GNM and optional Linux system libraries for Google Colab.

  Args:
    mode: Install profile (`"shape"`, `"shape-mitsuba"`, `"predict"`,
      `"predict-all"`, `"all"`).
    install_python_deps: If True, runs `pip install` for `mode`. Set to False
      to install only system libraries (`install_system_deps=True`).
    install_system_deps: If True, installs `libllvm18` (for Mitsuba CPU
      `llvm_ad_rgb` fallback) and `ffmpeg` (for `mediapy` video I/O) via
      `apt-get` when missing on Linux.
    repo_url: Git URL used when `local_repo_dir` is None.
    local_repo_dir: Optional local GNM checkout directory.
    editable: Install local repo in editable (`-e`) mode.
    quiet: Pass `-q` to pip/apt-get.
    dry_run: If True, returns the planned commands without executing them.

  Returns:
    Dictionary containing executed/planned commands and warnings.

  Raises:
    RuntimeError: If Python < 3.12 or if a subprocess fails.
  """
  py_ok, py_msg = check_python_version()
  if not py_ok:
    raise RuntimeError(py_msg)

  result_warnings: list[str] = []
  planned_commands: list[list[str]] = []

  if install_python_deps and mode == "all":
    result_warnings.append(
        "Install mode 'all' pulls both unpinned jax and torch; on Colab GPU"
        " runtimes prefer 'predict-all' or 'shape-mitsuba' to minimize wheel"
        " conflicts."
    )

  if install_system_deps and platform.system() == "Linux":
    apt_get = shutil.which("apt-get")
    if apt_get is None:
      result_warnings.append(
          "`apt-get` not found; skipping system package installation"
          " (libllvm18, ffmpeg)."
      )
    else:
      prefix = (
          ["sudo"]
          if (hasattr(os, "geteuid") and os.geteuid() != 0 and shutil.which("sudo"))
          else []
      )
      apt_flags = ["-qq"] if quiet else []
      planned_commands.append([*prefix, "apt-get", *apt_flags, "update"])
      planned_commands.append(
          [*prefix, "apt-get", *apt_flags, "install", "-y", "libllvm18", "ffmpeg"]
      )

  if install_python_deps:
    pip_cmd = build_pip_install_command(
        mode,
        repo_url=repo_url,
        local_repo_dir=local_repo_dir,
        editable=editable,
        quiet=quiet,
    )
    planned_commands.append(pip_cmd)

  for warning_text in result_warnings:
    print(f"[WARNING] {warning_text}")

  if dry_run:
    return {
        "dry_run": True,
        "mode": mode,
        "commands": planned_commands,
        "warnings": result_warnings,
    }

  for cmd in planned_commands:
    print(f"[RUN] {' '.join(cmd)}")
    completed = subprocess.run(cmd, check=False)
    if completed.returncode != 0:
      raise RuntimeError(
          f"Command failed with exit code {completed.returncode}: "
          f"{' '.join(cmd)}"
      )

  # Post-install CUDA JAX sanity check on GPU runtimes.
  gpu_info = detect_nvidia_gpu()
  if gpu_info["available"] and importlib.util.find_spec("jax") is not None:
    jax_devices, jax_err = _check_jax_devices()
    has_gpu_jax = any(
        ("cuda" in d.lower() or "gpu" in d.lower()) for d in jax_devices
    )
    if jax_err or not has_gpu_jax:
      cuda_warn = (
          "NVIDIA GPU detected, but JAX does not currently see a CUDA device"
          f" (devices={jax_devices}, err={jax_err}). If pip replaced Colab's"
          ' CUDA jaxlib with CPU-only jax, restore it with:\n'
          '  !pip install -U "jax[cuda12]"'
      )
      result_warnings.append(cuda_warn)
      print(f"[WARNING] {cuda_warn}")

  return {
      "dry_run": False,
      "mode": mode,
      "commands": planned_commands,
      "warnings": result_warnings,
  }


def check_environment(
    *,
    check_jax: bool = True,
    check_mitsuba: bool = True,
) -> dict[str, Any]:
  """Collects an environment diagnostic report for GNM on Colab/Linux.

  Args:
    check_jax: Whether to import `jax` (if installed) to inspect `jax.devices()`.
    check_mitsuba: Whether to import `mitsuba` (if installed) to list variants.

  Returns:
    Structured diagnostic dictionary (never includes raw API/HF tokens).
  """
  py_ok, py_msg = check_python_version()
  gpu_info = detect_nvidia_gpu()

  packages = {
      pkg: _get_package_version(pkg)
      for pkg in (
          "google-gnm",
          "numpy",
          "scipy",
          "trimesh",
          "tensorflow",
          "jax",
          "jaxlib",
          "optax",
          "ai-edge-litert",
          "mitsuba",
          "drjit",
          "mediapy",
          "typeguard",
          "huggingface-hub",
      )
  }

  jax_devices: list[str] = []
  jax_status: str | None = "skipped"
  if check_jax:
    jax_devices, jax_status = _check_jax_devices()

  mitsuba_variants: list[str] = []
  mitsuba_status: str | None = "skipped"
  if check_mitsuba:
    mitsuba_variants, mitsuba_status = _check_mitsuba_variants()

  installed_extras = {
      "shape": packages["google-gnm"] is not None,
      "mitsuba": (
          packages["mitsuba"] is not None and packages["drjit"] is not None
      ),
      "predict": (
          packages["ai-edge-litert"] is not None
          and packages["jax"] is not None
          and packages["optax"] is not None
      ),
  }

  return {
      "python_version": platform.python_version(),
      "python_supported": py_ok,
      "python_message": py_msg,
      "is_colab": is_colab_runtime(),
      "gpu": gpu_info,
      "jax_devices": jax_devices,
      "jax_status": jax_status,
      "mitsuba_variants": mitsuba_variants,
      "mitsuba_status": mitsuba_status,
      "ffmpeg_path": shutil.which("ffmpeg"),
      "env": {
          "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get(
              "XLA_PYTHON_CLIENT_PREALLOCATE"
          ),
          "TF_CPP_MIN_LOG_LEVEL": os.environ.get("TF_CPP_MIN_LOG_LEVEL"),
          "GNM_CACHE_DIR": os.environ.get("GNM_CACHE_DIR"),
          "GNM_PREDICTION_CACHE_DIR": os.environ.get(
              "GNM_PREDICTION_CACHE_DIR"
          ),
          "hf_token_configured": bool(
              os.environ.get("HF_TOKEN")
              or os.environ.get("HUGGING_FACE_HUB_TOKEN")
          ),
      },
      "installed_extras": installed_extras,
      "packages": packages,
  }


def format_environment_report(report: dict[str, Any]) -> str:
  """Formats the dict from `check_environment()` into a readable CLI report."""
  lines = [
      "=== GNM Colab Environment Diagnostics ===",
      f"Python       : {report['python_version']} "
      f"({'OK' if report['python_supported'] else 'UNSUPPORTED'})",
      f"Colab runtime: {'yes' if report['is_colab'] else 'no'}",
      f"NVIDIA GPU   : "
      + (
          ", ".join(report["gpu"]["gpus"])
          if report["gpu"]["available"]
          else "none detected (CPU runtime)"
      ),
      f"JAX devices  : "
      + (
          ", ".join(report["jax_devices"])
          if report["jax_devices"]
          else str(report["jax_status"])
      ),
      f"Mitsuba      : "
      + (
          ", ".join(report["mitsuba_variants"])
          if report["mitsuba_variants"]
          else str(report["mitsuba_status"])
      ),
      f"ffmpeg       : {report['ffmpeg_path'] or 'not found'}",
      "Cache dirs   : "
      f"GNM_CACHE_DIR={report['env']['GNM_CACHE_DIR'] or '(default ~/.cache/gnm/models)'}, "
      f"GNM_PREDICTION_CACHE_DIR={report['env']['GNM_PREDICTION_CACHE_DIR'] or '(default)'}",
      "Runtime env  : "
      f"XLA_PYTHON_CLIENT_PREALLOCATE={report['env']['XLA_PYTHON_CLIENT_PREALLOCATE']!r}, "
      f"TF_CPP_MIN_LOG_LEVEL={report['env']['TF_CPP_MIN_LOG_LEVEL']!r}, "
      f"HF_TOKEN={'configured' if report['env']['hf_token_configured'] else 'not set (public HTTP CDN works without auth)'}",
      "GNM extras   : "
      + ", ".join(
          f"{k}={'yes' if v else 'no'}"
          for k, v in report["installed_extras"].items()
      ),
      "Key packages : "
      + (
          ", ".join(
              f"{name}={ver}"
              for name, ver in report["packages"].items()
              if ver is not None
          )
          or "(none installed)"
      ),
  ]
  if not report["python_supported"]:
    lines.append("")
    lines.append(f"[ERROR] {report['python_message']}")
  return "\n".join(lines)


# ---------------------------------------------------------------------------
# Lazy runtime helpers (import heavy libraries only inside functions)
# ---------------------------------------------------------------------------


def _require_python_312() -> None:
  ok, msg = check_python_version()
  if not ok:
    raise RuntimeError(msg)


def _split_cache_dirs(
    cache_dir: str | os.PathLike[str] | None,
) -> tuple[str | None, str | None]:
  """Splits a shared cache root into `(shape_cache_dir, prediction_cache_dir)`.

  When `cache_dir` is `None`, returns `(None, None)` so GNM uses `GNM_CACHE_DIR`
  and `GNM_PREDICTION_CACHE_DIR` from the environment. When provided, routes
  prediction checkpoints to `<cache_dir>/prediction`, matching GNM's default
  `checkpoint_staging.get_default_prediction_cache_dir()` layout.
  """
  if cache_dir is None:
    return (None, None)
  root = Path(cache_dir).expanduser()
  return (str(root), str(root / "prediction"))


def _resolve_remote_source(source: str) -> Any:
  """Resolves `'auto'|'http'|'huggingface'|'kaggle'` to `GNMRemoteSource`."""
  from gnm.shape import gnm_shape_specs  # pylint: disable=import-outside-toplevel

  normalized = source.strip().lower()
  if normalized == "auto":
    has_token = bool(
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if has_token and importlib.util.find_spec("huggingface_hub") is not None:
      return gnm_shape_specs.GNMRemoteSource.HUGGING_FACE
    return gnm_shape_specs.GNMRemoteSource.HTTP
  mapping = {
      "http": gnm_shape_specs.GNMRemoteSource.HTTP,
      "huggingface": gnm_shape_specs.GNMRemoteSource.HUGGING_FACE,
      "kaggle": gnm_shape_specs.GNMRemoteSource.KAGGLE,
  }
  if normalized not in mapping:
    raise ValueError(
        f"Unsupported remote source {source!r}. Expected one of:"
        " auto, http, huggingface, kaggle."
    )
  return mapping[normalized]


def _configure_mitsuba_variant(render_device: str = "auto") -> str:
  """Selects the best Mitsuba variant without trapping Colab GPUs on LLVM.

  Args:
    render_device: `"auto"`, `"gpu"`, or `"cpu"`.

  Returns:
    The active Mitsuba variant name (`"cuda_ad_rgb"` or `"llvm_ad_rgb"`).
  """
  import mitsuba as mi  # pylint: disable=import-outside-toplevel

  device = render_device.strip().lower()
  if device not in ("auto", "cpu", "gpu"):
    raise ValueError(
        f"render_device must be 'auto', 'cpu', or 'gpu', got {render_device!r}."
    )
  available = set(mi.variants())
  if device == "cpu":
    mi.set_variant("llvm_ad_rgb")
  elif device == "gpu":
    mi.set_variant("cuda_ad_rgb")
  else:
    if "cuda_ad_rgb" in available and detect_nvidia_gpu()["available"]:
      try:
        mi.set_variant("cuda_ad_rgb")
      except Exception:  # pylint: disable=broad-exception-caught
        mi.set_variant("llvm_ad_rgb")
    else:
      mi.set_variant("llvm_ad_rgb")
  return str(mi.variant())


def _resolve_visualizer_render_device(render_device: str = "auto") -> Any:
  """Resolves `render_device` string to `gnm_mesh.RenderDevice`.

  Unlike `GNMMeshVisualizer`'s CPU default, `"auto"` chooses `RenderDevice.GPU`
  when Mitsuba's `cuda_ad_rgb` backend is available on a CUDA GPU runtime.
  """
  from gnm.prediction.fitter.visualization import gnm_mesh  # pylint: disable=import-outside-toplevel

  device = render_device.strip().lower()
  if device == "cpu":
    return gnm_mesh.RenderDevice.CPU
  if device == "gpu":
    return gnm_mesh.RenderDevice.GPU
  if device == "auto":
    active_variant = _configure_mitsuba_variant("auto")
    if active_variant == "cuda_ad_rgb":
      return gnm_mesh.RenderDevice.GPU
    return gnm_mesh.RenderDevice.CPU
  raise ValueError(
      f"render_device must be 'auto', 'cpu', or 'gpu', got {render_device!r}."
  )


def _close_model_backends(*models: Any) -> None:
  """Closes underlying LiteRT/TFLite backends safely to reclaim Colab RAM."""
  seen_ids: set[int] = set()
  for model in models:
    if model is None:
      continue
    backend = getattr(model, "backend", None)
    if backend is None or id(backend) in seen_ids:
      continue
    seen_ids.add(id(backend))
    close_fn = getattr(backend, "close", None)
    if callable(close_fn):
      try:
        close_fn()
      except Exception:  # pylint: disable=broad-exception-caught
        pass
  gc.collect()


def _export_mesh(
    vertices: Any,
    triangles: Any,
    output_dir: Path,
    stem: str,
    export_format: str,
) -> list[Path]:
  """Exports a triangle mesh to `.obj`, `.glb`, or both via `trimesh`."""
  fmt = export_format.strip().lower()
  if fmt == "none":
    return []
  if fmt not in ("obj", "glb", "both"):
    raise ValueError(
        f"export_format must be 'obj', 'glb', 'both', or 'none', got"
        f" {export_format!r}."
    )
  import numpy as np  # pylint: disable=import-outside-toplevel
  import trimesh  # pylint: disable=import-outside-toplevel

  output_dir.mkdir(parents=True, exist_ok=True)
  mesh = trimesh.Trimesh(
      vertices=np.asarray(vertices, dtype=np.float32),
      faces=np.asarray(triangles, dtype=np.int32),
      process=False,
  )
  extensions = ("obj", "glb") if fmt == "both" else (fmt,)
  exported: list[Path] = []
  for ext in extensions:
    out_path = output_dir / f"{stem}.{ext}"
    mesh.export(str(out_path))
    exported.append(out_path)
  return exported


def _float_rgb_to_uint8(image: Any) -> Any:
  """Converts a float `[0, 1]` or uint8 RGB image array to `uint8` `[0, 255]`."""
  import numpy as np  # pylint: disable=import-outside-toplevel

  arr = np.asarray(image)
  if arr.dtype == np.uint8:
    return arr
  return np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)


def _make_side_by_side(left_rgb: Any, right_rgb: Any) -> Any:
  """Concatenates two `(H, W, 3)` RGB images horizontally as `uint8`."""
  import numpy as np  # pylint: disable=import-outside-toplevel

  left = _float_rgb_to_uint8(left_rgb)
  right = _float_rgb_to_uint8(right_rgb)
  if left.shape[0] != right.shape[0]:
    import cv2  # pylint: disable=import-outside-toplevel

    new_w = max(1, int(round(right.shape[1] * (left.shape[0] / right.shape[0]))))
    right = cv2.resize(right, (new_w, left.shape[0]))
  return np.concatenate([left, right], axis=1)


def _save_image_png(path: Path, image_rgb: Any) -> Path:
  """Saves an RGB image array to PNG using `mediapy`, `imageio`, or `PIL`."""
  path.parent.mkdir(parents=True, exist_ok=True)
  img_u8 = _float_rgb_to_uint8(image_rgb)
  if importlib.util.find_spec("mediapy") is not None:
    import mediapy as media  # pylint: disable=import-outside-toplevel

    media.write_image(str(path), img_u8, fmt="png")
  elif importlib.util.find_spec("imageio") is not None:
    import imageio.v2 as imageio  # pylint: disable=import-outside-toplevel

    imageio.imwrite(str(path), img_u8)
  else:
    from PIL import Image  # pylint: disable=import-outside-toplevel

    Image.fromarray(img_u8).save(str(path))
  return path


def _build_tflite_options(accelerator: str) -> Any:
  """Builds `TFLiteOptions` and emits a Colab safety warning on GPU opt-in."""
  from gnm.prediction.predictors.backends import tflite as tflite_backend  # pylint: disable=import-outside-toplevel

  accel = accelerator.strip().lower()
  if accel not in ("cpu", "gpu"):
    raise ValueError(
        f"accelerator must be 'cpu' or 'gpu', got {accelerator!r}."
    )
  if accel == "gpu":
    warnings.warn(
        "Using LiteRT accelerator='gpu'. GNM's TFLiteBackend strictly requires"
        " 100% GPU delegation and raises RuntimeError if unsupported on the"
        " Colab runtime; use --accelerator cpu if this fails.",
        stacklevel=2,
    )
  return tflite_backend.TFLiteOptions(accelerator=accel, enforce_f32=True)


def _convert_pca_to_openxr(
    expression: Any,
    rotations: Any,
    gnm_model: Any,
    *,
    source: Any,
    cache_dir: str | None = None,
    postprocess_sequence: bool = False,
) -> tuple[Any, tuple[str, ...] | None]:
  """Converts GNM v4 PCA expression + eye rotations to 68 OpenXR blendshapes."""
  from gnm import gnm_specs  # pylint: disable=import-outside-toplevel
  from gnm.shape.conversion.openxr import openxr_conversion  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel

  converter = openxr_conversion.OpenXRConversion.from_remote(
      version=gnm_specs.GNMMajorVersion.V4,
      source=source,
      cache_dir=cache_dir,
  )
  joint_names = list(gnm_model.joint_names)
  left_eye_rot = None
  right_eye_rot = None
  if "left_eye" in joint_names and "right_eye" in joint_names:
    rot_arr = np.asarray(rotations, dtype=np.float32)
    left_eye_rot = rot_arr[..., joint_names.index("left_eye"), :]
    right_eye_rot = rot_arr[..., joint_names.index("right_eye"), :]

  openxr_params = converter.pca_to_openxr(
      expression=np.asarray(expression, dtype=np.float32),
      left_eye_rotation=left_eye_rot,
      right_eye_rotation=right_eye_rot,
  )

  if postprocess_sequence and openxr_params.ndim == 2:
    from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import (  # pylint: disable=import-outside-toplevel
        animation_signal_postprocessor as postproc,
    )

    processors = (
        postproc.SelectiveSmoothingPostprocessor(),
        postproc.TonguePostprocessor(),
        postproc.EyeWinkPostprocessor(),
    )
    processed_frames = []
    for frame_params in openxr_params:
      current = np.asarray(frame_params, dtype=np.float32)
      for processor in processors:
        current = processor.postprocess(current)
      processed_frames.append(current)
    openxr_params = np.stack(processed_frames, axis=0)

  return openxr_params, converter.output_expression_names


def _customize_fitter_stages(
    stages: tuple[Any, ...],
    num_steps: int,
) -> tuple[Any, ...]:
  """Adjusts `StageConfig` step counts and schedules cleanly per `presets.py`."""
  if isinstance(num_steps, bool) or num_steps <= 0:
    raise ValueError(f"steps must be a positive integer, got {num_steps!r}.")
  from gnm.prediction.fitter import sampling as sampling_module  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.scenarios import presets  # pylint: disable=import-outside-toplevel

  updated = []
  schedule = presets.warmup_cosine_schedule(num_steps)
  for stage in stages:
    sampler = stage.sampler
    if isinstance(sampler, sampling_module.ChunkSampler):
      sampler = dataclasses.replace(sampler, steps_per_chunk=num_steps)
    updated.append(
        dataclasses.replace(
            stage,
            num_steps=num_steps,
            learning_rate=schedule,
            sampler=sampler,
        )
    )
  return tuple(updated)


# ---------------------------------------------------------------------------
# Subcommand 2: GNM Shape generation & offscreen Mitsuba preview
# ---------------------------------------------------------------------------


def _sample_shape_identity(
    gnm_model: Any,
    *,
    variant: str,
    identity_seed: int | None,
    skeletal_scale: float = 1.0,
    body_residual_scale: float = 0.8,
) -> Any:
  """Samples an identity vector for GNM v4 Head or Body."""
  import numpy as np  # pylint: disable=import-outside-toplevel

  if identity_seed is None:
    return np.zeros(gnm_model.identity_dim, dtype=np.float32)

  rng = np.random.default_rng(identity_seed)
  if variant == "head":
    from gnm.shape import semantic_sampler  # pylint: disable=import-outside-toplevel

    id_sampler = semantic_sampler.IdentitySampler()
    return np.asarray(
        id_sampler.randomize_identities(num_samples=1, rng=rng)[0],
        dtype=np.float32,
    )

  # Body variant: correlated skeletal PCA via `skeletal_pca_mapping` +
  # independent body/face/hand identity residuals (see `gnm/shape/README_BODY.md`).
  from gnm.shape import gnm_utils  # pylint: disable=import-outside-toplevel

  identity_indices = gnm_utils.region_to_component_indices_map(
      gnm_utils.BasisType.IDENTITY, gnm_model
  )
  identity = np.zeros(gnm_model.identity_dim, dtype=np.float32)
  if (
      "skel" in identity_indices
      and getattr(gnm_model, "skeletal_pca_mapping", None) is not None
  ):
    skeletal_indices = identity_indices["skel"]
    z_skeletal = rng.standard_normal(len(skeletal_indices)).astype(np.float32)
    identity[skeletal_indices] = (
        z_skeletal * np.float32(skeletal_scale)
    ) @ gnm_model.skeletal_pca_mapping
  for region in ("body", "face", "hand"):
    if region in identity_indices:
      indices = identity_indices[region]
      identity[indices] = (
          rng.standard_normal(len(indices)).astype(np.float32)
          * np.float32(body_residual_scale)
      )
  return identity


def _sample_shape_expression(
    gnm_model: Any,
    *,
    expression: str,
    expression_seed: int | None = None,
) -> Any:
  """Samples an expression vector (`'neutral'`, `'random'`, or semantic name)."""
  import numpy as np  # pylint: disable=import-outside-toplevel

  expr_key = expression.strip().lower()
  if expr_key == "neutral":
    return np.zeros(gnm_model.expression_dim, dtype=np.float32)

  from gnm.shape import semantic_sampler  # pylint: disable=import-outside-toplevel

  rng = np.random.default_rng(expression_seed)
  expr_sampler = semantic_sampler.ExpressionSampler()
  if expr_key == "random":
    return np.asarray(
        expr_sampler.randomize_expressions(num_samples=1, rng=rng)[0],
        dtype=np.float32,
    )

  enum_name = expr_key.upper()
  try:
    expr_enum = semantic_sampler.Expression[enum_name]
  except KeyError as exc:
    valid_names = ", ".join(
        ["neutral", "random", *(m.name.lower() for m in semantic_sampler.Expression)]
    )
    raise ValueError(
        f"Unknown expression {expression!r}. Valid options: {valid_names}."
    ) from exc
  return np.asarray(
      expr_sampler.sample_expression(expr_enum, num_samples=1, rng=rng)[0],
      dtype=np.float32,
  )


def _build_full_body_camera(
    vertices: Any,
    image_size: tuple[int, int],
    *,
    padding: float = 1.25,
) -> tuple[Any, Any]:
  """Computes full-body OpenCV `(world_to_camera, camera_to_image)` matrices.

  `render_common.resolve_gnm_camera_and_vertices` defaults to framing the
  `'hockey_mask'` facial group, which crops a full-body mesh. This helper frames
  the entire mesh bounding box from `+Z` with `+Y` up and square pixels
  (`fx == fy`, zero skew, as required by Mitsuba's perspective sensor).

  Args:
    vertices: Mesh vertices of shape `(V, 3)` in world space (meters).
    image_size: Output `(width, height)` in pixels.
    padding: Multiplicative framing margin applied to X and Y extents.

  Returns:
    Tuple `(world_to_camera, camera_to_image)` with shapes `(4, 4)` and `(3, 3)`
    in OpenCV camera conventions.
  """
  from gnm.shape.visualization import camera_conversions  # pylint: disable=import-outside-toplevel
  from gnm.shape.visualization import render_common  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel

  verts = np.asarray(vertices, dtype=np.float32)
  min_xyz = np.min(verts, axis=0)
  max_xyz = np.max(verts, axis=0)
  center = (min_xyz + max_xyz) * np.float32(0.5)
  extents = max_xyz - min_xyz
  extent_x = float(extents[0])
  extent_y = float(extents[1])
  extent_z = float(extents[2])

  camera_distance = max(
      2.5, max(extent_x, extent_y) * 2.2 + extent_z * 0.5
  )
  camera_position = np.asarray(
      [float(center[0]), float(center[1]), float(center[2]) + camera_distance],
      dtype=np.float32,
  )
  up_vector = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
  world_to_camera_gl = render_common.right_handed_look_at(
      camera_position, center, up_vector
  )
  world_to_camera = np.asarray(
      camera_conversions.opengl_extrinsics_to_opencv(world_to_camera_gl),
      dtype=np.float32,
  )

  width, height = int(image_size[0]), int(image_size[1])
  front_depth = max(0.1, camera_distance - extent_z * 0.5)
  padded_x = max(extent_x * padding, 1e-3)
  padded_y = max(extent_y * padding, 1e-3)
  focal = float(
      min((width * front_depth) / padded_x, (height * front_depth) / padded_y)
  )
  camera_to_image = np.asarray(
      [
          [focal, 0.0, width / 2.0],
          [0.0, focal, height / 2.0],
          [0.0, 0.0, 1.0],
      ],
      dtype=np.float32,
  )
  return world_to_camera, camera_to_image


def run_shape_demo(
    *,
    variant: str = "head",
    expression: str = "neutral",
    identity_seed: int | None = None,
    expression_seed: int | None = None,
    skeletal_scale: float = 1.0,
    body_residual_scale: float = 0.8,
    export_format: str = "glb",
    render: bool = True,
    render_size: tuple[int, int] = (512, 512),
    render_device: str = "auto",
    save_params: bool = True,
    source: str = "auto",
    cache_dir: str | None = None,
    output_dir: str | os.PathLike[str] = "outputs/shape",
) -> dict[str, Any]:
  """Generates a GNM v4 Head or Body mesh, exports OBJ/GLB, and optionally renders.

  Args:
    variant: `"head"` or `"body"`.
    expression: `"neutral"`, `"random"`, or any semantic `Expression` name
      (e.g., `"happy"`, `"surprise"`, `"smile_wide"`, `"wink_left"`).
    identity_seed: Optional integer RNG seed for sampling identity (Head uses
      `IdentitySampler`; Body uses correlated skeletal PCA via
      `skeletal_pca_mapping` plus body/face/hand residuals).
    expression_seed: Optional RNG seed for expression sampling. Defaults to
      `identity_seed` when omitted.
    skeletal_scale: Multiplier for Body skeletal PCA latent vector `z`.
    body_residual_scale: Multiplier for Body `body`/`face`/`hand` residuals.
    export_format: `"obj"`, `"glb"`, `"both"`, or `"none"`.
    render: Whether to render an offscreen preview PNG with Mitsuba
      (`render_gnm_mitsuba.render_gnm`).
    render_size: `(width, height)` in pixels for the rendered PNG.
    render_device: Mitsuba execution device (`"auto"`, `"cpu"`, or `"gpu"`).
    save_params: Whether to save `.npz` parameters alongside the mesh.
    source: Remote artifact source (`"auto"`, `"http"`, `"huggingface"`,
      `"kaggle"`).
    cache_dir: Optional local cache directory override.
    output_dir: Directory where exported meshes, `.npz`, and PNG are written.

  Returns:
    Dictionary with generated file paths and mesh metadata.
  """
  _require_python_312()
  configure_colab_env()

  variant_key = variant.strip().lower()
  if variant_key not in ("head", "body"):
    raise ValueError(
        f"variant must be 'head' or 'body', got {variant!r}."
    )
  if len(render_size) != 2 or render_size[0] <= 0 or render_size[1] <= 0:
    raise ValueError(
        f"render_size must be a pair of positive integers, got {render_size!r}."
    )

  from gnm.shape import gnm_numpy  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel

  gnm_variant = (
      gnm_numpy.GNMVariant.HEAD
      if variant_key == "head"
      else gnm_numpy.GNMVariant.BODY
  )
  remote_source = _resolve_remote_source(source)

  print(f"[INFO] Loading GNM v4 ({variant_key}) from {remote_source.value}...")
  gnm_model = gnm_numpy.GNM.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_variant,
      source=remote_source,
      cache_dir=cache_dir,
  )

  identity = _sample_shape_identity(
      gnm_model,
      variant=variant_key,
      identity_seed=identity_seed,
      skeletal_scale=skeletal_scale,
      body_residual_scale=body_residual_scale,
  )
  expr_seed = (
      expression_seed if expression_seed is not None else identity_seed
  )
  expression_vec = _sample_shape_expression(
      gnm_model,
      expression=expression,
      expression_seed=expr_seed,
  )
  vertices = np.asarray(
      gnm_model(identity=identity, expression=expression_vec),
      dtype=np.float32,
  )

  out_dir = Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  seed_tag = f"_seed{identity_seed}" if identity_seed is not None else ""
  stem = f"gnm_v4_{variant_key}_{expression.strip().lower()}{seed_tag}"

  mesh_paths = _export_mesh(
      vertices=vertices,
      triangles=gnm_model.triangles,
      output_dir=out_dir,
      stem=stem,
      export_format=export_format,
  )

  params_path: Path | None = None
  if save_params:
    params_path = out_dir / f"{stem}_params.npz"
    np.savez(
        str(params_path),
        identity=identity,
        expression=expression_vec,
        vertices=vertices,
        variant=np.asarray(variant_key),
        version=np.asarray(str(gnm_model.version)),
    )

  render_path: Path | None = None
  if render:
    active_variant = _configure_mitsuba_variant(render_device)
    print(f"[INFO] Rendering {variant_key} mesh with Mitsuba ({active_variant})...")
    from gnm.shape.visualization import render_gnm_mitsuba  # pylint: disable=import-outside-toplevel

    render_kwargs: dict[str, Any] = {
        "gnm_np": gnm_model,
        "vertices": vertices,
        "image_size": render_size,
    }
    if variant_key == "body":
      world_to_camera, camera_to_image = _build_full_body_camera(
          vertices, render_size
      )
      render_kwargs["world_to_camera"] = world_to_camera
      render_kwargs["camera_to_image"] = camera_to_image

    rendered = render_gnm_mitsuba.render_gnm(**render_kwargs)
    render_path = _save_image_png(out_dir / f"{stem}.png", rendered)

  summary = {
      "variant": variant_key,
      "expression": expression.strip().lower(),
      "identity_seed": identity_seed,
      "num_vertices": int(vertices.shape[0]),
      "num_triangles": int(np.asarray(gnm_model.triangles).shape[0]),
      "mesh_paths": [str(p) for p in mesh_paths],
      "params_path": str(params_path) if params_path else None,
      "render_path": str(render_path) if render_path else None,
  }
  print(f"[DONE] Shape outputs saved to {out_dir.resolve()}")
  return summary


# ---------------------------------------------------------------------------
# Subcommand 3: Monocular image prediction (GLR landmarks, GMR, or Fitter)
# ---------------------------------------------------------------------------


def run_predict_image(
    *,
    input_path: str = "single_image/image_01.jpg",
    mode: str = "fit",
    profile: str = "balanced",
    accelerator: str = "cpu",
    steps: int | None = None,
    export_format: str = "glb",
    openxr: bool = False,
    render_device: str = "auto",
    source: str = "auto",
    cache_dir: str | None = None,
    output_dir: str | os.PathLike[str] = "outputs/predict_image",
) -> dict[str, Any]:
  """Runs monocular GNM v4 Head inference on a single RGB image.

  Args:
    input_path: Path to an image file or a bundled sample name from
      `gnm/prediction/fitter/sample_data/` (e.g. `"single_image/image_01.jpg"`).
    mode: `"landmarks"` (729 2D landmarks), `"gmr"` (fast direct 3D regression),
      or `"fit"` (full JAX/Optax `FirstOrderFitter`).
    profile: Colab runtime profile (`"fast-cpu"`, `"balanced"`, `"high-gpu"`).
    accelerator: LiteRT accelerator (`"cpu"` default; `"gpu"` opt-in).
    steps: Optional optimization step count for `mode="fit"`. Defaults to the
      selected profile's `default_image_fit_steps`.
    export_format: `"obj"`, `"glb"`, `"both"`, or `"none"` (for `gmr`/`fit`).
    openxr: If True (in `gmr`/`fit` mode), exports 68 OpenXR blendshape weights.
    render_device: Mitsuba execution device (`"auto"`, `"cpu"`, or `"gpu"`).
    source: Remote model source (`"auto"`, `"http"`, `"huggingface"`, `"kaggle"`).
    cache_dir: Optional local cache directory override.
    output_dir: Directory where predictions, meshes, and previews are written.

  Returns:
    Dictionary summarizing generated artifact paths and metadata.
  """
  _require_python_312()
  configure_colab_env()

  mode_key = mode.strip().lower()
  if mode_key not in ("landmarks", "gmr", "fit"):
    raise ValueError(
        f"mode must be 'landmarks', 'gmr', or 'fit', got {mode!r}."
    )
  prof = resolve_prediction_profile(profile)
  remote_source = _resolve_remote_source(source)
  tflite_options = _build_tflite_options(accelerator)
  shape_cache_dir, prediction_cache_dir = _split_cache_dirs(cache_dir)

  from gnm.prediction.fitter import sample_data_loader  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.scenarios import scenario  # pylint: disable=import-outside-toplevel
  from gnm.prediction.models import catalog  # pylint: disable=import-outside-toplevel
  from gnm.prediction.predictors import landmarks  # pylint: disable=import-outside-toplevel
  from gnm.prediction.predictors.detectors import iterative_detector  # pylint: disable=import-outside-toplevel
  from gnm.shape import gnm_numpy  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel

  sample = sample_data_loader.load_sample(input_path)
  if sample.scenario != scenario.Scenario.SINGLE_PERSON_IMAGE:
    raise ValueError(
        f"Expected a single image input, got scenario {sample.scenario.value!r}."
    )
  image = np.asarray(sample.images, dtype=np.uint8)
  height, width = image.shape[:2]
  out_dir = Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  stem = f"{Path(input_path).stem}_{mode_key}"

  # Mode 1: GLR 729 2D landmarks + overlay.
  if mode_key == "landmarks":
    detector_model = None
    landmark_model = None
    try:
      print(
          f"[INFO] Loading GLR landmark model ({prof.landmark_preset}) "
          f"[profile={prof.name}]..."
      )
      landmark_model = landmarks.LandmarkModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.LandmarkModelPreset(prof.landmark_preset),
          source=remote_source,
          cache_dir=prediction_cache_dir,
          backend_options=tflite_options,
      )
      if prof.detector_preset == prof.landmark_preset:
        detector_model = landmark_model
      else:
        detector_model = landmarks.LandmarkModel.from_remote(
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
            preset=catalog.LandmarkModelPreset(prof.detector_preset),
            source=remote_source,
            cache_dir=prediction_cache_dir,
            backend_options=tflite_options,
        )
      detector = iterative_detector.IterativeDetector(model=detector_model)
      boxes = detector.predict_from_image(image)
      if not boxes:
        raise ValueError("No face detected in image.")
      roi = landmark_model.roi_from_box(boxes[0])
      prediction = landmark_model.predict_from_image(image, roi=roi)
      coordinates = np.asarray(prediction.image_coordinates[0], dtype=np.float32)
      sigmas = (
          np.asarray(prediction.image_sigmas[0], dtype=np.float32)
          if prediction.image_sigmas is not None
          else None
      )
      links = landmark_model.decoder.metadata.connectivity
      connectivity = (
          np.asarray([[link.first, link.second] for link in links], dtype=np.int32)
          if links
          else None
      )
    finally:
      _close_model_backends(detector_model, landmark_model)

    from gnm.prediction.fitter.visualization import landmarks as landmarks_vis  # pylint: disable=import-outside-toplevel

    overlay = landmarks_vis.image_with_landmarks(
        image=image,
        coordinates=coordinates,
        connectivity=connectivity,
    )
    comparison = _make_side_by_side(image, overlay)
    render_path = _save_image_png(out_dir / f"{stem}_comparison.png", comparison)
    params_path = out_dir / f"{stem}_landmarks.npz"
    save_dict: dict[str, Any] = {
        "coordinates": coordinates,
        "box_xyxy": np.asarray(boxes[0].xyxy, dtype=np.float32),
    }
    if sigmas is not None:
      save_dict["sigmas"] = sigmas
    np.savez(str(params_path), **save_dict)
    print(f"[DONE] Saved {coordinates.shape[0]} 2D landmarks to {out_dir.resolve()}")
    return {
        "mode": mode_key,
        "profile": prof.name,
        "num_landmarks": int(coordinates.shape[0]),
        "params_path": str(params_path),
        "render_path": str(render_path),
        "mesh_paths": [],
        "openxr_path": None,
    }

  # Mode 2: Direct feed-forward GMR 3D Head regression.
  if mode_key == "gmr":
    from gnm.prediction.predictors import gmr  # pylint: disable=import-outside-toplevel
    from gnm.prediction.predictors.core import camera as pred_camera  # pylint: disable=import-outside-toplevel

    detector_model = None
    try:
      print(f"[INFO] Detecting face with GLR ({prof.detector_preset})...")
      detector_model = landmarks.LandmarkModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.LandmarkModelPreset(prof.detector_preset),
          source=remote_source,
          cache_dir=prediction_cache_dir,
          backend_options=tflite_options,
      )
      detector = iterative_detector.IterativeDetector(model=detector_model)
      boxes = detector.predict_from_image(image)
      if not boxes:
        raise ValueError("No face detected in image.")
    finally:
      # Close detector before loading 1.87 GB GMR model to keep Colab Free RAM low.
      _close_model_backends(detector_model)

    gmr_model = None
    try:
      print(f"[INFO] Running GMR ({prof.gmr_preset})...")
      gmr_model = gmr.GMRModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.GMRModelPreset(prof.gmr_preset),
          source=remote_source,
          signature="inference_with_camera_to_image",
          cache_dir=prediction_cache_dir,
          backend_options=tflite_options,
      )
      roi = gmr_model.roi_from_box(boxes[0])
      intrinsics = pred_camera.PinholeIntrinsics.from_image_sizes(
          [(width, height)]
      )
      prediction = gmr_model.predict_from_rois(
          [image],
          [roi],
          camera_to_image=intrinsics.crop([roi]),
      )
      identity = np.asarray(prediction.identity[0], dtype=np.float32)
      expression = np.asarray(prediction.expression[0], dtype=np.float32)
      rotations = np.asarray(prediction.rotations[0], dtype=np.float32)
      translation = np.asarray(prediction.translation[0], dtype=np.float32)
    finally:
      _close_model_backends(gmr_model)

    gnm_model = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        source=remote_source,
        cache_dir=shape_cache_dir,
    )
    vertices = np.asarray(
        gnm_model(
            identity=identity,
            expression=expression,
            rotations=rotations,
            translation=translation,
        ),
        dtype=np.float32,
    )
    mesh_paths = _export_mesh(
        vertices=vertices,
        triangles=gnm_model.triangles,
        output_dir=out_dir,
        stem=stem,
        export_format=export_format,
    )
    params_path = out_dir / f"{stem}_params.npz"
    np.savez(
        str(params_path),
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
        camera_to_image=np.asarray(intrinsics.camera_to_image[0], dtype=np.float32),
    )

    openxr_path: Path | None = None
    if openxr:
      openxr_weights, openxr_names = _convert_pca_to_openxr(
          expression=expression,
          rotations=rotations,
          gnm_model=gnm_model,
          source=remote_source,
          cache_dir=shape_cache_dir,
      )
      openxr_path = out_dir / f"{stem}_openxr.npz"
      save_openxr: dict[str, Any] = {"openxr": openxr_weights}
      if openxr_names is not None:
        save_openxr["names"] = np.asarray(openxr_names)
      np.savez(str(openxr_path), **save_openxr)

    active_variant = _configure_mitsuba_variant(render_device)
    print(f"[INFO] Rendering GMR overlay with Mitsuba ({active_variant})...")
    from gnm.shape.visualization import render_gnm_mitsuba  # pylint: disable=import-outside-toplevel

    rendered = render_gnm_mitsuba.render_gnm(
        gnm_np=gnm_model,
        vertices=vertices,
        world_to_camera=np.eye(4, dtype=np.float32),
        camera_to_image=intrinsics.camera_to_image[0],
        image_size=(width, height),
        background_color=image,
    )
    comparison = _make_side_by_side(image, rendered)
    render_path = _save_image_png(out_dir / f"{stem}_comparison.png", comparison)
    print(f"[DONE] GMR outputs saved to {out_dir.resolve()}")
    return {
        "mode": mode_key,
        "profile": prof.name,
        "params_path": str(params_path),
        "render_path": str(render_path),
        "mesh_paths": [str(p) for p in mesh_paths],
        "openxr_path": str(openxr_path) if openxr_path else None,
    }

  # Mode 3: Full JAX/Optax FirstOrderFitter (GMR + PnP + dense landmark fit).
  from gnm.prediction import gnm_loader  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter import collection as collection_module  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter import first_order_fitter  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter import forward  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter import parameters as parameters_module  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.losses import face_losses  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import box as box_processor  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import gmr as gmr_processor  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import intrinsics as intrinsics_processor  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import landmark_weights  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import landmarks as landmarks_processor  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import pipeline as pipeline_module  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import pnp_initializer  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.scenarios import collection_builder  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.scenarios import presets  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.visualization import gnm_mesh  # pylint: disable=import-outside-toplevel
  from gnm.prediction.predictors import gmr  # pylint: disable=import-outside-toplevel
  from gnm.shape import gnm_jax  # pylint: disable=import-outside-toplevel

  fit_steps = steps if steps is not None else prof.default_image_fit_steps
  print(
      f"[INFO] Loading GNM v4 Head + fitter vertex groups "
      f"[profile={prof.name}, steps={fit_steps}]..."
  )
  gnm_np = gnm_loader.load_gnm_from_remote(
      gnm_numpy.GNM,
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      source=remote_source,
      cache_dir=shape_cache_dir,
  )

  # Phase 1a: Run detection & dense 2D landmarks, then close GLR backends
  # BEFORE loading the 1.87 GB GMR model to avoid peak RAM spikes on Colab Free.
  detector_model = None
  landmark_model = None
  try:
    landmark_model = landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset(prof.landmark_preset),
        source=remote_source,
        cache_dir=prediction_cache_dir,
        backend_options=tflite_options,
    )
    if prof.detector_preset == prof.landmark_preset:
      detector_model = landmark_model
    else:
      detector_model = landmarks.LandmarkModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.LandmarkModelPreset(prof.detector_preset),
          source=remote_source,
          cache_dir=prediction_cache_dir,
          backend_options=tflite_options,
      )
    detector = iterative_detector.IterativeDetector(model=detector_model)
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_IMAGE,
        gnm_np=gnm_np,
        image_processor=sample.image_processor,
    )
    landmark_pipeline = pipeline_module.ProcessorPipeline(
        processors=(
            builder.processors[0],
            box_processor.IndependentImageBoxProcessor(detector=detector),
            landmarks_processor.DenseLandmarksProcessor(
                model=landmark_model, refinement_steps=0
            ),
            *builder.processors[1:],
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics_processor.IntrinsicsFromImageSizeProcessor(),
        )
    )
    print("[INFO] Running face detection and dense 2D landmark regression...")
    observations, init_params = landmark_pipeline.process(
        collection_module.Collection(),
        parameters_module.FittingParameters(),
    )
  finally:
    _close_model_backends(detector_model, landmark_model)

  # Phase 1b: Load GMR, run GMR + PnP warm-start, then close GMR before JAX.
  gmr_model = None
  try:
    gmr_model = gmr.GMRModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset(prof.gmr_preset),
        source=remote_source,
        signature="inference_with_camera_to_image",
        cache_dir=prediction_cache_dir,
        backend_options=tflite_options,
    )
    gmr_pnp_pipeline = pipeline_module.ProcessorPipeline(
        processors=(
            gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
            pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
        )
    )
    print("[INFO] Running GMR and PnP 3D warm-start...")
    observations, init_params = gmr_pnp_pipeline.process(
        observations,
        init_params,
    )
  finally:
    _close_model_backends(gmr_model)

  # Phase 2: JAX/Optax FirstOrderFitter.
  gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
  stages = _customize_fitter_stages(presets.single_image_preset(), fit_steps)
  fitter = first_order_fitter.FirstOrderFitter(
      stages=stages,
      forward_fn=lambda parameters, collection: (
          forward.landmark_fitting_forward(
              gnm_jnp=gnm_jnp,
              parameters=parameters,
              collection=collection,
          )
      ),
      losses=face_losses.build_face_loss(gnm_np=gnm_np),
      verbose=True,
  )
  print(f"[INFO] Running JAX FirstOrderFitter ({fit_steps} steps)...")
  observations, fitted_parameters = fitter.process(observations, init_params)

  identity = np.asarray(fitted_parameters.gnm.identity.value, dtype=np.float32)[
      0, 0, 0
  ]
  expression = np.asarray(
      fitted_parameters.gnm.expression.value, dtype=np.float32
  )[0, 0, 0]
  rotations = np.asarray(
      fitted_parameters.gnm.rotations.value, dtype=np.float32
  )[0, 0, 0]
  translation = np.asarray(
      fitted_parameters.gnm.translation.value, dtype=np.float32
  )[0, 0, 0]

  vertices = np.asarray(
      gnm_np(
          identity=identity,
          expression=expression,
          rotations=rotations,
          translation=translation,
      ),
      dtype=np.float32,
  )
  mesh_paths = _export_mesh(
      vertices=vertices,
      triangles=gnm_np.triangles,
      output_dir=out_dir,
      stem=stem,
      export_format=export_format,
  )
  params_path = out_dir / f"{stem}_params.npz"
  np.savez(
      str(params_path),
      identity=identity,
      expression=expression,
      rotations=rotations,
      translation=translation,
  )

  openxr_path = None
  if openxr:
    openxr_weights, openxr_names = _convert_pca_to_openxr(
        expression=expression,
        rotations=rotations,
        gnm_model=gnm_np,
        source=remote_source,
        cache_dir=shape_cache_dir,
    )
    openxr_path = out_dir / f"{stem}_openxr.npz"
    save_openxr = {"openxr": openxr_weights}
    if openxr_names is not None:
      save_openxr["names"] = np.asarray(openxr_names)
    np.savez(str(openxr_path), **save_openxr)

  vis_device = _resolve_visualizer_render_device(render_device)
  print(f"[INFO] Rendering fitted overlay with Mitsuba (device={vis_device.value})...")
  visualizer = gnm_mesh.GNMMeshVisualizer(gnm_np=gnm_np, device=vis_device)
  try:
    rendered = visualizer.visualize(observations, fitted_parameters)
  finally:
    visualizer.close()
  overlay = np.asarray(rendered[0, 0, 0])
  comparison = _make_side_by_side(image, overlay)
  render_path = _save_image_png(out_dir / f"{stem}_comparison.png", comparison)

  print(f"[DONE] Single-image fitting outputs saved to {out_dir.resolve()}")
  return {
      "mode": mode_key,
      "profile": prof.name,
      "steps": fit_steps,
      "params_path": str(params_path),
      "render_path": str(render_path),
      "mesh_paths": [str(p) for p in mesh_paths],
      "openxr_path": str(openxr_path) if openxr_path else None,
  }


# ---------------------------------------------------------------------------
# Subcommand 4: Monocular video tracking + GMR or SINGLE_PERSON_VIDEO fitting
# ---------------------------------------------------------------------------


def _build_video_tracker(
    tracker_type: str,
    *,
    detector_model: Any,
    detector: Any,
) -> Any:
  """Instantiates `LandmarkTracker` or `ConfidenceTracker`."""
  key = tracker_type.strip().lower()
  if key == "landmark":
    from gnm.prediction.predictors.trackers import landmark_tracker  # pylint: disable=import-outside-toplevel

    return landmark_tracker.LandmarkTracker(
        model=detector_model,
        detector=detector,
        verbose=True,
    )
  if key == "confidence":
    from gnm.prediction.predictors.trackers import confidence_tracker  # pylint: disable=import-outside-toplevel

    return confidence_tracker.ConfidenceTracker(
        detector=detector,
        verbose=True,
    )
  raise ValueError(
      f"tracker_type must be 'landmark' or 'confidence', got {tracker_type!r}."
  )


def run_predict_video(
    *,
    input_path: str = "video/set_01/clip_01.mp4",
    mode: str = "gmr",
    tracker_type: str = "landmark",
    profile: str = "fast-cpu",
    accelerator: str = "cpu",
    max_frames: int = 30,
    scale: float = 0.5,
    fps: float = 25.0,
    steps: int | None = None,
    openxr: bool = False,
    postprocess_openxr: bool = False,
    render_device: str = "auto",
    source: str = "auto",
    cache_dir: str | None = None,
    output_dir: str | os.PathLike[str] = "outputs/predict_video",
) -> dict[str, Any]:
  """Runs face tracking + GMR or full `SINGLE_PERSON_VIDEO` fitting on a video.

  Colab-safe defaults (`max_frames=30`, `scale=0.5`, `profile="fast-cpu"`) keep
  memory and runtime manageable on Colab Free while supporting full-quality GPU
  runs via `--profile high-gpu --mode fit --scale 1.0`.

  Args:
    input_path: Path to a video file or a bundled sample name (e.g.,
      `"video/set_01/clip_01.mp4"`).
    mode: `"gmr"` (fast per-frame 3D regression) or `"fit"` (two-stage
      `SINGLE_PERSON_VIDEO` JAX/Optax temporal fitting).
    tracker_type: `"landmark"` (`LandmarkTracker`) or `"confidence"`
      (`ConfidenceTracker`).
    profile: Colab runtime profile (`"fast-cpu"`, `"balanced"`, `"high-gpu"`).
    accelerator: LiteRT accelerator (`"cpu"` default; `"gpu"` opt-in).
    max_frames: Maximum number of frames to load from the video (`> 0`).
    scale: Spatial scaling factor in `(0, 1+]` applied to video frames.
    fps: Output MP4 frame rate (`> 0`).
    steps: Optional per-stage optimization steps for `mode="fit"`.
    openxr: If True, exports `(F, 68)` OpenXR blendshape sequence to `.npz`.
    postprocess_openxr: If True (with `openxr=True`), applies
      `SelectiveSmoothingPostprocessor`, `TonguePostprocessor`, and
      `EyeWinkPostprocessor` sequentially over frames.
    render_device: Mitsuba execution device (`"auto"`, `"cpu"`, or `"gpu"`).
    source: Remote model source (`"auto"`, `"http"`, `"huggingface"`, `"kaggle"`).
    cache_dir: Optional local cache directory override.
    output_dir: Directory where `.npz` parameters and `.mp4` preview are saved.

  Returns:
    Dictionary summarizing output file paths and processed frame count.
  """
  _require_python_312()
  configure_colab_env()

  mode_key = mode.strip().lower()
  if mode_key not in ("gmr", "fit"):
    raise ValueError(f"mode must be 'gmr' or 'fit', got {mode!r}.")
  if max_frames <= 0:
    raise ValueError(f"max_frames must be positive, got {max_frames}.")
  if not math.isfinite(scale) or scale <= 0.0:
    raise ValueError(f"scale must be finite and positive, got {scale}.")
  if not math.isfinite(fps) or fps <= 0.0:
    raise ValueError(f"fps must be finite and positive, got {fps}.")

  prof = resolve_prediction_profile(profile)
  remote_source = _resolve_remote_source(source)
  tflite_options = _build_tflite_options(accelerator)
  shape_cache_dir, prediction_cache_dir = _split_cache_dirs(cache_dir)

  from gnm.prediction.fitter import sample_data_loader  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.scenarios import scenario  # pylint: disable=import-outside-toplevel
  from gnm.prediction.models import catalog  # pylint: disable=import-outside-toplevel
  from gnm.prediction.predictors import gmr  # pylint: disable=import-outside-toplevel
  from gnm.prediction.predictors import landmarks  # pylint: disable=import-outside-toplevel
  from gnm.prediction.predictors.detectors import sliding_window_detector  # pylint: disable=import-outside-toplevel
  from gnm.shape import gnm_numpy  # pylint: disable=import-outside-toplevel
  import mediapy as media  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel

  sample = sample_data_loader.load_sample(
      input_path,
      max_frames=max_frames,
      scale=scale,
  )
  if sample.scenario != scenario.Scenario.SINGLE_PERSON_VIDEO:
    raise ValueError(
        f"Expected a video input, got scenario {sample.scenario.value!r}."
    )
  frames = np.asarray(sample.images, dtype=np.uint8)
  num_frames, height, width = frames.shape[:3]
  out_dir = Path(output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  stem = f"{Path(input_path).stem}_{mode_key}"
  print(
      f"[INFO] Loaded {num_frames} frames ({width}x{height}, scale={scale}) "
      f"[mode={mode_key}, tracker={tracker_type}, profile={prof.name}]"
  )

  # Mode 1: Fast video tracking + GMR regression.
  if mode_key == "gmr":
    from gnm.prediction.predictors.core import camera as pred_camera  # pylint: disable=import-outside-toplevel

    detector_model = None
    try:
      detector_model = landmarks.LandmarkModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.LandmarkModelPreset(prof.detector_preset),
          source=remote_source,
          cache_dir=prediction_cache_dir,
          backend_options=tflite_options,
      )
      detector = sliding_window_detector.SlidingWindowDetector(
          model=detector_model
      )
      tracker = _build_video_tracker(
          tracker_type, detector_model=detector_model, detector=detector
      )
      tubes = tracker.track_in_video(frames)
      if not tubes:
        raise ValueError("No face tracked in any video frame.")
      tracked_frame_boxes = [
          (frame_index, box)
          for frame_index, box in enumerate(tubes[0].boxes)
          if box is not None
      ]
      if not tracked_frame_boxes:
        raise ValueError("No face tracked in any video frame.")
    finally:
      _close_model_backends(detector_model)

    tracked_frame_indices = [idx for idx, _ in tracked_frame_boxes]
    tracked_frames = [frames[idx] for idx in tracked_frame_indices]

    gmr_model = None
    try:
      gmr_model = gmr.GMRModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.GMRModelPreset(prof.gmr_preset),
          source=remote_source,
          signature="inference_with_camera_to_image",
          cache_dir=prediction_cache_dir,
          backend_options=tflite_options,
      )
      rois = [gmr_model.roi_from_box(box) for _, box in tracked_frame_boxes]
      intrinsics = pred_camera.PinholeIntrinsics.from_image_sizes(
          [(width, height)] * len(tracked_frames)
      )
      prediction = gmr_model.predict_from_rois(
          tracked_frames,
          rois,
          camera_to_image=intrinsics.crop(rois),
      )
      identity = np.asarray(prediction.identity, dtype=np.float32)
      expression = np.asarray(prediction.expression, dtype=np.float32)
      rotations = np.asarray(prediction.rotations, dtype=np.float32)
      translation = np.asarray(prediction.translation, dtype=np.float32)
    finally:
      _close_model_backends(gmr_model)

    gnm_model = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        source=remote_source,
        cache_dir=shape_cache_dir,
    )
    params_path = out_dir / f"{stem}_sequence.npz"
    np.savez(
        str(params_path),
        tracked_frame_indices=np.asarray(tracked_frame_indices, dtype=np.int32),
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
    )

    openxr_path: Path | None = None
    if openxr:
      openxr_seq, openxr_names = _convert_pca_to_openxr(
          expression=expression,
          rotations=rotations,
          gnm_model=gnm_model,
          source=remote_source,
          cache_dir=shape_cache_dir,
          postprocess_sequence=postprocess_openxr,
      )
      openxr_path = out_dir / f"{stem}_openxr.npz"
      save_openxr: dict[str, Any] = {
          "openxr": openxr_seq,
          "tracked_frame_indices": np.asarray(
              tracked_frame_indices, dtype=np.int32
          ),
      }
      if openxr_names is not None:
        save_openxr["names"] = np.asarray(openxr_names)
      np.savez(str(openxr_path), **save_openxr)

    active_variant = _configure_mitsuba_variant(render_device)
    print(f"[INFO] Rendering GMR video with Mitsuba ({active_variant})...")
    from gnm.shape.visualization import render_gnm_mitsuba  # pylint: disable=import-outside-toplevel

    vertices = gnm_model(
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
    )
    rendered = render_gnm_mitsuba.render_gnm(
        gnm_np=gnm_model,
        vertices=vertices,
        world_to_camera=np.eye(4, dtype=np.float32),
        camera_to_image=intrinsics.camera_to_image[0],
        image_size=(width, height),
        background_color=np.stack(tracked_frames, axis=0),
        verbose=True,
    )
    rendered_u8 = _float_rgb_to_uint8(rendered)
    output_frames = frames.copy()
    for pred_idx, frame_idx in enumerate(tracked_frame_indices):
      output_frames[frame_idx] = rendered_u8[pred_idx]

    video_path = out_dir / f"{stem}_preview.mp4"
    media.write_video(str(video_path), output_frames, fps=fps)
    print(f"[DONE] Video GMR outputs saved to {out_dir.resolve()}")
    return {
        "mode": mode_key,
        "tracker": tracker_type,
        "profile": prof.name,
        "num_frames": int(num_frames),
        "tracked_frames": len(tracked_frame_indices),
        "params_path": str(params_path),
        "video_path": str(video_path),
        "openxr_path": str(openxr_path) if openxr_path else None,
    }

  # Mode 2: Full SINGLE_PERSON_VIDEO JAX/Optax temporal fitting.
  from gnm.prediction import gnm_loader  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter import collection as collection_module  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter import first_order_fitter  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter import forward  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter import parameters as parameters_module  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.losses import face_losses  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import box as box_processor  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import gmr as gmr_processor  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import intrinsics as intrinsics_processor  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import landmark_weights  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import landmarks as landmarks_processor  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import pipeline as pipeline_module  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.processors import pnp_initializer  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.scenarios import collection_builder  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.scenarios import presets  # pylint: disable=import-outside-toplevel
  from gnm.prediction.fitter.visualization import gnm_mesh  # pylint: disable=import-outside-toplevel
  from gnm.shape import gnm_jax  # pylint: disable=import-outside-toplevel

  fit_steps = steps if steps is not None else prof.default_video_fit_steps
  gnm_np = gnm_loader.load_gnm_from_remote(
      gnm_numpy.GNM,
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      source=remote_source,
      cache_dir=shape_cache_dir,
  )

  # Phase 1a: Run tracking & dense 2D landmarks, then close GLR backends
  # BEFORE loading the 1.87 GB GMR model to avoid peak RAM spikes on Colab Free.
  detector_model = None
  landmark_model = None
  try:
    landmark_model = landmarks.LandmarkModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset(prof.landmark_preset),
        source=remote_source,
        cache_dir=prediction_cache_dir,
        backend_options=tflite_options,
    )
    if prof.detector_preset == prof.landmark_preset:
      detector_model = landmark_model
    else:
      detector_model = landmarks.LandmarkModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.LandmarkModelPreset(prof.detector_preset),
          source=remote_source,
          cache_dir=prediction_cache_dir,
          backend_options=tflite_options,
      )
    detector = sliding_window_detector.SlidingWindowDetector(
        model=detector_model
    )
    tracker = _build_video_tracker(
        tracker_type, detector_model=detector_model, detector=detector
    )
    builder = collection_builder.CollectionBuilder.from_scenario(
        scenario.Scenario.SINGLE_PERSON_VIDEO,
        gnm_np=gnm_np,
        image_processor=sample.image_processor,
    )
    landmark_pipeline = pipeline_module.ProcessorPipeline(
        processors=(
            builder.processors[0],
            box_processor.DetectorTrackerBoxProcessor(tracker=tracker),
            landmarks_processor.DenseLandmarksProcessor(
                model=landmark_model, refinement_steps=1
            ),
            *builder.processors[1:],
            landmark_weights.OutOfFrameWeightsProcessor(),
            intrinsics_processor.IntrinsicsFromImageSizeProcessor(),
        )
    )
    print("[INFO] Running video tracking and dense 2D landmark regression...")
    observations, init_params = landmark_pipeline.process(
        collection_module.Collection(),
        parameters_module.FittingParameters(),
    )
  finally:
    _close_model_backends(detector_model, landmark_model)

  # Phase 1b: Load GMR, run GMR + PnP warm-start, then close GMR before JAX.
  gmr_model = None
  try:
    gmr_model = gmr.GMRModel.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.GMRModelPreset(prof.gmr_preset),
        source=remote_source,
        signature="inference_with_camera_to_image",
        cache_dir=prediction_cache_dir,
        backend_options=tflite_options,
    )
    gmr_pnp_pipeline = pipeline_module.ProcessorPipeline(
        processors=(
            gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
            pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
        )
    )
    print("[INFO] Running video GMR and PnP 3D warm-start...")
    observations, init_params = gmr_pnp_pipeline.process(
        observations,
        init_params,
    )
  finally:
    _close_model_backends(gmr_model)

  gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
  stages = _customize_fitter_stages(presets.video_preset(), fit_steps)
  fitter = first_order_fitter.FirstOrderFitter(
      stages=stages,
      forward_fn=lambda parameters, collection: (
          forward.landmark_fitting_forward(
              gnm_jnp=gnm_jnp,
              parameters=parameters,
              collection=collection,
          )
      ),
      losses=face_losses.build_face_loss(gnm_np=gnm_np),
      verbose=True,
  )
  print(
      f"[INFO] Running SINGLE_PERSON_VIDEO JAX fitter "
      f"({fit_steps} steps/stage)..."
  )
  observations, fitted_parameters = fitter.process(observations, init_params)

  identity = np.asarray(fitted_parameters.gnm.identity.value, dtype=np.float32)[
      0, 0, 0
  ]
  expression = np.asarray(
      fitted_parameters.gnm.expression.value, dtype=np.float32
  )[0, :, 0]
  rotations = np.asarray(
      fitted_parameters.gnm.rotations.value, dtype=np.float32
  )[0, :, 0]
  translation = np.asarray(
      fitted_parameters.gnm.translation.value, dtype=np.float32
  )[0, :, 0]

  params_path = out_dir / f"{stem}_sequence.npz"
  np.savez(
      str(params_path),
      identity=identity,
      expression=expression,
      rotations=rotations,
      translation=translation,
  )

  openxr_path = None
  if openxr:
    openxr_seq, openxr_names = _convert_pca_to_openxr(
        expression=expression,
        rotations=rotations,
        gnm_model=gnm_np,
        source=remote_source,
        cache_dir=shape_cache_dir,
        postprocess_sequence=postprocess_openxr,
    )
    openxr_path = out_dir / f"{stem}_openxr.npz"
    save_openxr = {"openxr": openxr_seq}
    if openxr_names is not None:
      save_openxr["names"] = np.asarray(openxr_names)
    np.savez(str(openxr_path), **save_openxr)

  vis_device = _resolve_visualizer_render_device(render_device)
  print(f"[INFO] Rendering fitted video with Mitsuba (device={vis_device.value})...")
  visualizer = gnm_mesh.GNMMeshVisualizer(gnm_np=gnm_np, device=vis_device)
  try:
    rendered = visualizer.visualize(observations, fitted_parameters)
  finally:
    visualizer.close()

  video_path = out_dir / f"{stem}_preview.mp4"
  media.write_video(str(video_path), np.asarray(rendered[0, :, 0]), fps=fps)
  print(f"[DONE] Video fitting outputs saved to {out_dir.resolve()}")
  return {
      "mode": mode_key,
      "tracker": tracker_type,
      "profile": prof.name,
      "steps": fit_steps,
      "num_frames": int(num_frames),
      "params_path": str(params_path),
      "video_path": str(video_path),
      "openxr_path": str(openxr_path) if openxr_path else None,
  }


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
  """Constructs the CLI argument parser for `scripts/colab_gnm.py`."""
  parser = argparse.ArgumentParser(
      prog="colab_gnm.py",
      description=(
          "Google Colab helper & runner for Google GNM (Shape Head/Body,"
          " Monocular Head Prediction, Fitter, and OpenXR Blendshapes)."
      ),
  )
  subparsers = parser.add_subparsers(dest="command", required=True)

  # 1. setup
  p_setup = subparsers.add_parser(
      "setup",
      help="Configure Colab env vars, optionally install deps, and diagnose environment.",
  )
  p_setup.add_argument(
      "--mode",
      choices=tuple(INSTALL_MODE_EXTRAS),
      default="predict-all",
      help="GNM dependency group to install when --install is set (default: predict-all).",
  )
  p_setup.add_argument(
      "--install",
      action="store_true",
      help="Run pip install for the selected --mode.",
  )
  p_setup.add_argument(
      "--install-system-deps",
      action="store_true",
      help="Install Linux system libraries (libllvm18 for Mitsuba CPU, ffmpeg for video) via apt-get.",
  )
  p_setup.add_argument(
      "--local-repo-dir",
      default=None,
      help="Install from a local GNM repository directory instead of GitHub.",
  )
  p_setup.add_argument(
      "--editable",
      action="store_true",
      help="Use editable (-e) pip install when --local-repo-dir is provided.",
  )
  p_setup.add_argument(
      "--repo-url",
      default=DEFAULT_REPO_URL,
      help=f"Git URL used for remote installation (default: {DEFAULT_REPO_URL}).",
  )
  p_setup.add_argument(
      "--drive-cache-dir",
      default=None,
      help=(
          "Persistent cache directory (e.g. /content/drive/MyDrive/gnm_cache)."
          " Auto-detected when Google Drive is mounted."
      ),
  )
  p_setup.add_argument(
      "--hf-token",
      default=None,
      help="Optional Hugging Face token (never printed) to avoid shared-IP Colab rate limits.",
  )
  p_setup.add_argument(
      "--dry-run",
      action="store_true",
      help="Print planned install commands without executing them.",
  )
  p_setup.add_argument(
      "--json",
      dest="json_output",
      action="store_true",
      help="Output environment diagnostic report as JSON.",
  )

  # 2. shape
  p_shape = subparsers.add_parser(
      "shape",
      help="Generate a GNM v4 Head or Body mesh, export OBJ/GLB, and render with Mitsuba.",
  )
  p_shape.add_argument(
      "--variant",
      choices=("head", "body"),
      default="head",
      help="GNM v4 shape variant to generate (default: head).",
  )
  p_shape.add_argument(
      "--expression",
      default="neutral",
      help="Semantic expression name (e.g. neutral, happy, surprise, smile_wide, random).",
  )
  p_shape.add_argument(
      "--identity-seed",
      type=int,
      default=None,
      help="Optional RNG seed for identity sampling (Head: IdentitySampler; Body: skeletal PCA + residuals).",
  )
  p_shape.add_argument(
      "--expression-seed",
      type=int,
      default=None,
      help="Optional RNG seed for semantic expression sampling.",
  )
  p_shape.add_argument(
      "--skeletal-scale",
      type=float,
      default=1.0,
      help="Scale factor for correlated Body skeletal PCA sampling (default: 1.0).",
  )
  p_shape.add_argument(
      "--body-residual-scale",
      type=float,
      default=0.8,
      help="Scale factor for Body body/face/hand identity residuals (default: 0.8).",
  )
  p_shape.add_argument(
      "--export-format",
      choices=("obj", "glb", "both", "none"),
      default="glb",
      help="3D mesh export format (default: glb).",
  )
  p_shape.add_argument(
      "--render",
      action=argparse.BooleanOptionalAction,
      default=True,
      help="Render an offscreen PNG preview via Mitsuba (default: --render).",
  )
  p_shape.add_argument(
      "--render-width",
      type=int,
      default=512,
      help="Rendered preview width in pixels (default: 512).",
  )
  p_shape.add_argument(
      "--render-height",
      type=int,
      default=512,
      help="Rendered preview height in pixels (default: 512).",
  )
  p_shape.add_argument(
      "--render-device",
      choices=("auto", "cpu", "gpu"),
      default="auto",
      help="Mitsuba render device (default: auto, uses cuda_ad_rgb on CUDA GPUs).",
  )
  p_shape.add_argument(
      "--save-params",
      action=argparse.BooleanOptionalAction,
      default=True,
      help="Save identity/expression/vertex parameters as .npz (default: --save-params).",
  )
  p_shape.add_argument(
      "--source",
      choices=("auto", "http", "huggingface", "kaggle"),
      default="auto",
      help="Remote checkpoint source (default: auto).",
  )
  p_shape.add_argument(
      "--drive-cache-dir",
      default=None,
      help="Optional persistent cache directory override.",
  )
  p_shape.add_argument(
      "--output-dir",
      default="outputs/shape",
      help="Output directory (default: outputs/shape).",
  )

  # 3. predict-image
  p_img = subparsers.add_parser(
      "predict-image",
      help="Run monocular GNM v4 Head inference (landmarks, gmr, or fit) on an image.",
  )
  p_img.add_argument(
      "--input",
      default="single_image/image_01.jpg",
      help="Image path or bundled sample name (default: single_image/image_01.jpg).",
  )
  p_img.add_argument(
      "--mode",
      choices=("landmarks", "gmr", "fit"),
      default="fit",
      help="Inference mode: landmarks (2D), gmr (fast 3D), or fit (JAX FirstOrderFitter).",
  )
  p_img.add_argument(
      "--profile",
      choices=tuple(PREDICTION_PROFILES),
      default="balanced",
      help="Colab performance/RAM profile (default: balanced).",
  )
  p_img.add_argument(
      "--accelerator",
      choices=("cpu", "gpu"),
      default="cpu",
      help="LiteRT accelerator (default: cpu; gpu strictly requires 100%% delegation).",
  )
  p_img.add_argument(
      "--steps",
      type=int,
      default=None,
      help="Optional fitting step count override for --mode fit (default depends on --profile).",
  )
  p_img.add_argument(
      "--export-format",
      choices=("obj", "glb", "both", "none"),
      default="glb",
      help="3D mesh export format for gmr/fit modes (default: glb).",
  )
  p_img.add_argument(
      "--openxr",
      action="store_true",
      help="Also export 68-channel OpenXR blendshape coefficients (gmr/fit modes).",
  )
  p_img.add_argument(
      "--render-device",
      choices=("auto", "cpu", "gpu"),
      default="auto",
      help="Mitsuba render device (default: auto).",
  )
  p_img.add_argument(
      "--source",
      choices=("auto", "http", "huggingface", "kaggle"),
      default="auto",
      help="Remote checkpoint source (default: auto).",
  )
  p_img.add_argument(
      "--drive-cache-dir",
      default=None,
      help="Optional persistent cache directory override.",
  )
  p_img.add_argument(
      "--output-dir",
      default="outputs/predict_image",
      help="Output directory (default: outputs/predict_image).",
  )

  # 4. predict-video
  p_vid = subparsers.add_parser(
      "predict-video",
      help="Run face tracking + GMR or SINGLE_PERSON_VIDEO fitting on a video.",
  )
  p_vid.add_argument(
      "--input",
      default="video/set_01/clip_01.mp4",
      help="Video path or bundled sample name (default: video/set_01/clip_01.mp4).",
  )
  p_vid.add_argument(
      "--mode",
      choices=("gmr", "fit"),
      default="gmr",
      help="Video mode: gmr (fast per-frame 3D) or fit (temporal JAX fitting).",
  )
  p_vid.add_argument(
      "--tracker",
      choices=("landmark", "confidence"),
      default="landmark",
      help="Face tracker: landmark (LandmarkTracker) or confidence (ConfidenceTracker).",
  )
  p_vid.add_argument(
      "--profile",
      choices=tuple(PREDICTION_PROFILES),
      default="fast-cpu",
      help="Colab performance/RAM profile (default: fast-cpu).",
  )
  p_vid.add_argument(
      "--accelerator",
      choices=("cpu", "gpu"),
      default="cpu",
      help="LiteRT accelerator (default: cpu).",
  )
  p_vid.add_argument(
      "--max-frames",
      type=int,
      default=30,
      help="Colab-safe cap on video frames to process (default: 30).",
  )
  p_vid.add_argument(
      "--scale",
      type=float,
      default=0.5,
      help="Spatial downscale factor applied to video frames (default: 0.5).",
  )
  p_vid.add_argument(
      "--fps",
      type=float,
      default=25.0,
      help="Output MP4 frame rate (default: 25.0).",
  )
  p_vid.add_argument(
      "--steps",
      type=int,
      default=None,
      help="Optional per-stage fitting step count override for --mode fit.",
  )
  p_vid.add_argument(
      "--openxr",
      action="store_true",
      help="Export 68-channel OpenXR blendshape sequence to .npz.",
  )
  p_vid.add_argument(
      "--postprocess-openxr",
      action="store_true",
      help=(
          "Apply SelectiveSmoothing, Tongue, and EyeWink OpenXR postprocessors"
          " across frames (used with --openxr)."
      ),
  )
  p_vid.add_argument(
      "--render-device",
      choices=("auto", "cpu", "gpu"),
      default="auto",
      help="Mitsuba render device (default: auto).",
  )
  p_vid.add_argument(
      "--source",
      choices=("auto", "http", "huggingface", "kaggle"),
      default="auto",
      help="Remote checkpoint source (default: auto).",
  )
  p_vid.add_argument(
      "--drive-cache-dir",
      default=None,
      help="Optional persistent cache directory override.",
  )
  p_vid.add_argument(
      "--output-dir",
      default="outputs/predict_video",
      help="Output directory (default: outputs/predict_video).",
  )

  return parser


def main(argv: Sequence[str] | None = None) -> int:
  """CLI entry point for `scripts/colab_gnm.py`."""
  parser = build_arg_parser()
  args = parser.parse_args(argv)

  if args.command == "setup":
    configure_colab_env(
        drive_cache_dir=args.drive_cache_dir,
        hf_token=args.hf_token,
    )
    if args.install or args.install_system_deps or args.dry_run:
      install_res = install_for_colab(
          mode=args.mode,
          install_python_deps=args.install
          or (args.dry_run and not args.install_system_deps),
          install_system_deps=args.install_system_deps,
          repo_url=args.repo_url,
          local_repo_dir=args.local_repo_dir,
          editable=args.editable,
          dry_run=args.dry_run,
      )
      if args.dry_run:
        print(json.dumps(install_res, indent=2))
        return 0
    report = check_environment()
    if args.json_output:
      print(json.dumps(report, indent=2))
    else:
      print(format_environment_report(report))
    return 0 if report["python_supported"] else 1

  if args.drive_cache_dir:
    configure_colab_env(drive_cache_dir=args.drive_cache_dir)
  else:
    configure_colab_env()

  if args.command == "shape":
    summary = run_shape_demo(
        variant=args.variant,
        expression=args.expression,
        identity_seed=args.identity_seed,
        expression_seed=args.expression_seed,
        skeletal_scale=args.skeletal_scale,
        body_residual_scale=args.body_residual_scale,
        export_format=args.export_format,
        render=args.render,
        render_size=(args.render_width, args.render_height),
        render_device=args.render_device,
        save_params=args.save_params,
        source=args.source,
        cache_dir=args.drive_cache_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0

  if args.command == "predict-image":
    summary = run_predict_image(
        input_path=args.input,
        mode=args.mode,
        profile=args.profile,
        accelerator=args.accelerator,
        steps=args.steps,
        export_format=args.export_format,
        openxr=args.openxr,
        render_device=args.render_device,
        source=args.source,
        cache_dir=args.drive_cache_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0

  if args.command == "predict-video":
    summary = run_predict_video(
        input_path=args.input,
        mode=args.mode,
        tracker_type=args.tracker,
        profile=args.profile,
        accelerator=args.accelerator,
        max_frames=args.max_frames,
        scale=args.scale,
        fps=args.fps,
        steps=args.steps,
        openxr=args.openxr,
        postprocess_openxr=args.postprocess_openxr,
        render_device=args.render_device,
        source=args.source,
        cache_dir=args.drive_cache_dir,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0

  parser.error(f"Unknown command: {args.command}")
  return 2


if __name__ == "__main__":
  raise SystemExit(main())

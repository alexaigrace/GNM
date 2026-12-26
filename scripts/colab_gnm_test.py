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

"""Unit tests for `scripts/colab_gnm.py` (no model downloads or GPU needed)."""

from __future__ import annotations

import dataclasses
import enum
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import warnings

# Ensure repo root is importable regardless of test runner working directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from scripts import colab_gnm  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-Python lightweight NumPy stub so tests run even without numpy installed
# ---------------------------------------------------------------------------


class _FakeArray:
  """Minimal array stub supporting shape, indexing, copy, astype, and matmul."""

  def __init__(self, data: list, dtype: str = "float32") -> None:
    self._data = data
    self.dtype = dtype

  @property
  def shape(self) -> tuple[int, ...]:
    dims: list[int] = []
    cur: object = self._data
    while isinstance(cur, list):
      dims.append(len(cur))
      if not cur:
        break
      cur = cur[0]
    return tuple(dims)

  @property
  def ndim(self) -> int:
    return len(self.shape)

  def __len__(self) -> int:
    return len(self._data)

  def __iter__(self):
    for item in self._data:
      if isinstance(item, list):
        yield _FakeArray(item, dtype=self.dtype)
      else:
        yield item

  def __getitem__(self, idx):
    if isinstance(idx, tuple):
      # Handle `(..., joint_idx, :)` style indexing used for eye rotations.
      if idx[0] is Ellipsis:
        if self.ndim == 2:
          return _FakeArray(self._data[idx[1]], dtype=self.dtype)
        if self.ndim == 3:
          return _FakeArray(
              [row[idx[1]] for row in self._data], dtype=self.dtype
          )
      cur = self._data[idx[0]]
      for sub in idx[1:]:
        cur = cur[sub]
      return _FakeArray(cur, dtype=self.dtype) if isinstance(cur, list) else cur
    if isinstance(idx, list):
      return _FakeArray([self._data[i] for i in idx], dtype=self.dtype)
    val = self._data[idx]
    return _FakeArray(val, dtype=self.dtype) if isinstance(val, list) else val

  def __setitem__(self, idx, value) -> None:
    if isinstance(idx, list):
      vals = value._data if isinstance(value, _FakeArray) else list(value)
      for pos, v in zip(idx, vals, strict=True):
        self._data[pos] = v
      return
    self._data[idx] = value._data if isinstance(value, _FakeArray) else value

  def astype(self, dtype) -> "_FakeArray":
    return _FakeArray(self._data, dtype=str(dtype))

  def copy(self) -> "_FakeArray":
    def _deep(x):
      return [_deep(i) for i in x] if isinstance(x, list) else x

    return _FakeArray(_deep(self._data), dtype=self.dtype)

  def __add__(self, other) -> "_FakeArray":
    rhs = other._data if isinstance(other, _FakeArray) else other
    return _FakeArray(
        [float(a) + float(b) for a, b in zip(self._data, rhs, strict=True)],
        dtype=self.dtype,
    )

  def __sub__(self, other) -> "_FakeArray":
    rhs = other._data if isinstance(other, _FakeArray) else other
    return _FakeArray(
        [float(a) - float(b) for a, b in zip(self._data, rhs, strict=True)],
        dtype=self.dtype,
    )

  def __mul__(self, other) -> "_FakeArray":
    scale = float(other)
    def _scale(x):
      return [_scale(i) for i in x] if isinstance(x, list) else x * scale

    return _FakeArray(_scale(self._data), dtype=self.dtype)

  def __matmul__(self, other) -> "_FakeArray":
    mat = other._data if isinstance(other, _FakeArray) else other
    # 1D vector @ 2D matrix
    cols = len(mat[0])
    out = [
        sum(float(self._data[k]) * float(mat[k][j]) for k in range(len(self._data)))
        for j in range(cols)
    ]
    return _FakeArray(out, dtype=self.dtype)

  def tolist(self):
    return self._data


class _FakeRng:
  """Deterministic RNG stub for shape identity/expression unit tests."""

  def __init__(self, seed=None) -> None:
    self.seed = seed

  def standard_normal(self, size: int) -> _FakeArray:
    base = 0.5 if self.seed is None else float((self.seed % 7) + 1) * 0.1
    return _FakeArray([base for _ in range(size)], dtype="float32")


def _build_fake_numpy_module() -> types.ModuleType:
  """Builds a minimal `numpy` stub module for dependency-free unit tests."""
  mod = types.ModuleType("numpy")

  class _Float32(float):
    pass

  class _Int32(int):
    pass

  class _UInt8(int):
    pass

  mod.float32 = _Float32
  mod.int32 = _Int32
  mod.uint8 = _UInt8
  mod.bool_ = bool

  def _asarray(obj, dtype=None):
    if isinstance(obj, _FakeArray):
      return obj.astype(dtype) if dtype is not None else obj
    if isinstance(obj, (list, tuple)):
      return _FakeArray(list(obj), dtype=str(dtype or "float32"))
    return _FakeArray([obj], dtype=str(dtype or "float32"))

  def _zeros(shape, dtype="float32"):
    if isinstance(shape, int):
      return _FakeArray([0.0] * shape, dtype=str(dtype))
    if len(shape) == 2:
      return _FakeArray([[0.0] * shape[1] for _ in range(shape[0])], dtype=str(dtype))
    raise NotImplementedError(shape)

  def _eye(n, dtype="float32"):
    return _FakeArray(
        [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)],
        dtype=str(dtype),
    )

  def _stack(seq, axis=0):
    assert axis == 0
    return _FakeArray(
        [item._data if isinstance(item, _FakeArray) else list(item) for item in seq]
    )

  def _concatenate(seq, axis=1):
    a, b = [s._data if isinstance(s, _FakeArray) else s for s in seq]
    if axis == 1:
      return _FakeArray([row_a + row_b for row_a, row_b in zip(a, b)], dtype="uint8")
    return _FakeArray(a + b, dtype="uint8")

  def _min(arr, axis=0):
    rows = arr._data if isinstance(arr, _FakeArray) else arr
    assert axis == 0
    return _FakeArray(
        [min(float(row[c]) for row in rows) for c in range(len(rows[0]))],
        dtype="float32",
    )

  def _max(arr, axis=0):
    rows = arr._data if isinstance(arr, _FakeArray) else arr
    assert axis == 0
    return _FakeArray(
        [max(float(row[c]) for row in rows) for c in range(len(rows[0]))],
        dtype="float32",
    )

  def _round(arr):
    return arr

  def _clip(arr, lo, hi):
    del lo, hi
    return arr

  saved_archives: dict[str, dict[str, object]] = {}

  def _savez(path, **kwargs):
    Path(path).write_bytes(b"FAKE_NPZ")
    saved_archives[str(path)] = kwargs

  mod.asarray = _asarray
  mod.zeros = _zeros
  mod.eye = _eye
  mod.stack = _stack
  mod.concatenate = _concatenate
  mod.min = _min
  mod.max = _max
  mod.round = _round
  mod.clip = _clip
  mod.savez = _savez
  mod._saved_archives = saved_archives
  mod.random = types.SimpleNamespace(default_rng=lambda seed=None: _FakeRng(seed))
  return mod


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class ZeroHeavyImportsTest(unittest.TestCase):
  """Ensures importing `scripts.colab_gnm` never loads heavy ML/3D packages."""

  def test_no_heavy_modules_imported_at_module_load(self) -> None:
    heavy_modules = (
        "jax",
        "tensorflow",
        "mitsuba",
        "drjit",
        "trimesh",
        "mediapy",
        "gnm",
    )
    for mod_name in heavy_modules:
      self.assertNotIn(
          mod_name,
          sys.modules,
          f"Module {mod_name!r} should not be imported at top level.",
      )


class PythonVersionCheckTest(unittest.TestCase):
  """Tests Python >= 3.12 compatibility validation."""

  def test_supported_versions(self) -> None:
    for version in ((3, 12, 0), (3, 12, 16), (3, 13, 2)):
      ok, msg = colab_gnm.check_python_version(version)
      self.assertTrue(ok)
      self.assertIn(">= 3.12", msg)

  def test_unsupported_versions_give_actionable_colab_message(self) -> None:
    for version in ((3, 10, 12), (3, 11, 9)):
      ok, msg = colab_gnm.check_python_version(version)
      self.assertFalse(ok)
      self.assertIn("3.12", msg)
      self.assertIn("Colab", msg)
      self.assertIn("PEP 695", msg)


class ProfileResolutionTest(unittest.TestCase):
  """Tests Colab prediction profile preset mapping."""

  def test_fast_cpu_profile(self) -> None:
    prof = colab_gnm.resolve_prediction_profile("fast-cpu")
    self.assertEqual(prof.detector_preset, "edge_xxs")
    self.assertEqual(prof.landmark_preset, "edge_xxs")
    self.assertEqual(prof.gmr_preset, "vit_large")
    self.assertLess(prof.default_image_fit_steps, 2000)

  def test_balanced_profile(self) -> None:
    prof = colab_gnm.resolve_prediction_profile("BALANCED")
    self.assertEqual(prof.detector_preset, "edge_xxs")
    self.assertEqual(prof.landmark_preset, "vit_large")
    self.assertEqual(prof.gmr_preset, "vit_large")

  def test_high_gpu_profile(self) -> None:
    prof = colab_gnm.resolve_prediction_profile("high-gpu")
    self.assertEqual(prof.detector_preset, "vit_large")
    self.assertEqual(prof.landmark_preset, "vit_large")
    self.assertEqual(prof.gmr_preset, "vit_large")
    self.assertEqual(prof.default_image_fit_steps, 2000)
    self.assertEqual(prof.default_video_fit_steps, 2000)

  def test_unknown_profile_raises_value_error(self) -> None:
    with self.assertRaises(ValueError):
      colab_gnm.resolve_prediction_profile("ultra-tpu")


class ConfigureColabEnvTest(unittest.TestCase):
  """Tests environment variable configuration and Google Drive cache routing."""

  def test_sets_xla_tf_and_explicit_drive_cache(self) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      cache_root = Path(tmpdir) / "gnm_cache"
      with mock.patch.dict(os.environ, {}, clear=True):
        summary = colab_gnm.configure_colab_env(
            drive_cache_dir=cache_root,
            hf_token="hf_secret_do_not_leak",
        )
        self.assertEqual(os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"], "false")
        self.assertEqual(os.environ["TF_CPP_MIN_LOG_LEVEL"], "3")
        self.assertEqual(os.environ["GNM_CACHE_DIR"], str(cache_root))
        self.assertEqual(
            os.environ["GNM_PREDICTION_CACHE_DIR"],
            str(cache_root / "prediction"),
        )
        self.assertEqual(os.environ["HF_TOKEN"], "hf_secret_do_not_leak")
        self.assertTrue(cache_root.is_dir())
        self.assertTrue((cache_root / "prediction").is_dir())

        # Secret value must NEVER appear in returned summary or formatted report.
        self.assertEqual(summary["hf_token_configured"], "yes")
        self.assertNotIn("hf_secret_do_not_leak", json.dumps(summary))
        report = colab_gnm.check_environment(check_jax=False, check_mitsuba=False)
        formatted = colab_gnm.format_environment_report(report)
        self.assertNotIn("hf_secret_do_not_leak", formatted)
        self.assertIn("HF_TOKEN=configured", formatted)

  def test_auto_detects_mounted_google_drive(self) -> None:
    with tempfile.TemporaryDirectory() as fake_drive_root:
      with mock.patch.dict(os.environ, {}, clear=True):
        summary = colab_gnm.configure_colab_env(
            colab_drive_root=fake_drive_root,
        )
        expected_root = Path(fake_drive_root) / "gnm_cache"
        self.assertEqual(os.environ["GNM_CACHE_DIR"], str(expected_root))
        self.assertEqual(
            os.environ["GNM_PREDICTION_CACHE_DIR"],
            str(expected_root / "prediction"),
        )
        self.assertEqual(summary["GNM_CACHE_DIR"], str(expected_root))
        self.assertTrue(expected_root.is_dir())

  def test_preserves_existing_env_cache_when_no_override(self) -> None:
    with tempfile.TemporaryDirectory() as existing_dir:
      with mock.patch.dict(
          os.environ,
          {
              "GNM_CACHE_DIR": existing_dir,
              "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
          },
          clear=True,
      ):
        colab_gnm.configure_colab_env(
            colab_drive_root="/nonexistent/drive/path",
        )
        self.assertEqual(os.environ["GNM_CACHE_DIR"], existing_dir)
        self.assertEqual(
            os.environ["GNM_PREDICTION_CACHE_DIR"],
            str(Path(existing_dir) / "prediction"),
        )
        # Respects pre-existing XLA_PYTHON_CLIENT_PREALLOCATE via setdefault.
        self.assertEqual(os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"], "true")

  def test_split_cache_dirs(self) -> None:
    self.assertEqual(colab_gnm._split_cache_dirs(None), (None, None))
    shape_dir, pred_dir = colab_gnm._split_cache_dirs(
        "/content/drive/MyDrive/gnm_cache"
    )
    self.assertEqual(shape_dir, "/content/drive/MyDrive/gnm_cache")
    self.assertEqual(pred_dir, "/content/drive/MyDrive/gnm_cache/prediction")


class CliArgParserTest(unittest.TestCase):
  """Tests CLI argument parsing for all four subcommands."""

  def setUp(self) -> None:
    super().setUp()
    self.parser = colab_gnm.build_arg_parser()

  def test_setup_subcommand(self) -> None:
    args = self.parser.parse_args([
        "setup",
        "--mode",
        "shape-mitsuba",
        "--install",
        "--install-system-deps",
        "--drive-cache-dir",
        "/content/drive/MyDrive/gnm_cache",
        "--hf-token",
        "tok",
        "--dry-run",
        "--json",
    ])
    self.assertEqual(args.command, "setup")
    self.assertEqual(args.mode, "shape-mitsuba")
    self.assertTrue(args.install)
    self.assertTrue(args.install_system_deps)
    self.assertEqual(args.drive_cache_dir, "/content/drive/MyDrive/gnm_cache")
    self.assertEqual(args.hf_token, "tok")
    self.assertTrue(args.dry_run)
    self.assertTrue(args.json_output)

  def test_shape_subcommand(self) -> None:
    args = self.parser.parse_args([
        "shape",
        "--variant",
        "body",
        "--expression",
        "happy",
        "--identity-seed",
        "42",
        "--export-format",
        "both",
        "--no-render",
        "--render-device",
        "cpu",
        "--output-dir",
        "out_body",
    ])
    self.assertEqual(args.command, "shape")
    self.assertEqual(args.variant, "body")
    self.assertEqual(args.expression, "happy")
    self.assertEqual(args.identity_seed, 42)
    self.assertEqual(args.export_format, "both")
    self.assertFalse(args.render)
    self.assertEqual(args.render_device, "cpu")
    self.assertEqual(args.output_dir, "out_body")

  def test_predict_image_subcommand(self) -> None:
    args = self.parser.parse_args([
        "predict-image",
        "--input",
        "single_image/image_02.jpg",
        "--mode",
        "fit",
        "--profile",
        "high-gpu",
        "--accelerator",
        "gpu",
        "--steps",
        "500",
        "--export-format",
        "obj",
        "--openxr",
    ])
    self.assertEqual(args.command, "predict-image")
    self.assertEqual(args.input, "single_image/image_02.jpg")
    self.assertEqual(args.mode, "fit")
    self.assertEqual(args.profile, "high-gpu")
    self.assertEqual(args.accelerator, "gpu")
    self.assertEqual(args.steps, 500)
    self.assertEqual(args.export_format, "obj")
    self.assertTrue(args.openxr)

  def test_predict_video_subcommand_defaults_and_flags(self) -> None:
    defaults = self.parser.parse_args(["predict-video"])
    self.assertEqual(defaults.command, "predict-video")
    self.assertEqual(defaults.max_frames, 30)
    self.assertAlmostEqual(defaults.scale, 0.5)
    self.assertEqual(defaults.profile, "fast-cpu")
    self.assertEqual(defaults.tracker, "landmark")
    self.assertEqual(defaults.accelerator, "cpu")

    custom = self.parser.parse_args([
        "predict-video",
        "--input",
        "video/set_02/clip_01.mp4",
        "--mode",
        "fit",
        "--tracker",
        "confidence",
        "--profile",
        "balanced",
        "--max-frames",
        "12",
        "--scale",
        "0.75",
        "--fps",
        "15",
        "--steps",
        "150",
        "--openxr",
        "--postprocess-openxr",
    ])
    self.assertEqual(custom.mode, "fit")
    self.assertEqual(custom.tracker, "confidence")
    self.assertEqual(custom.max_frames, 12)
    self.assertAlmostEqual(custom.scale, 0.75)
    self.assertAlmostEqual(custom.fps, 15.0)
    self.assertEqual(custom.steps, 150)
    self.assertTrue(custom.openxr)
    self.assertTrue(custom.postprocess_openxr)


class InstallAndDeviceHelpersTest(unittest.TestCase):
  """Tests pip command generation, dry-run install, and Mitsuba device logic."""

  def test_build_pip_install_command_all_modes(self) -> None:
    self.assertEqual(
        colab_gnm.build_pip_install_command("shape")[-1],
        f"git+{colab_gnm.DEFAULT_REPO_URL}",
    )
    self.assertEqual(
        colab_gnm.build_pip_install_command("shape-mitsuba")[-1],
        f"google-gnm[mitsuba] @ git+{colab_gnm.DEFAULT_REPO_URL}",
    )
    self.assertEqual(
        colab_gnm.build_pip_install_command("predict")[-1],
        f"google-gnm[predict] @ git+{colab_gnm.DEFAULT_REPO_URL}",
    )
    self.assertEqual(
        colab_gnm.build_pip_install_command("predict-all")[-1],
        f"google-gnm[predict-all] @ git+{colab_gnm.DEFAULT_REPO_URL}",
    )
    local_cmd = colab_gnm.build_pip_install_command(
        "predict-all", local_repo_dir="/repo/GNM", editable=True, quiet=True
    )
    self.assertIn("-q", local_cmd)
    self.assertIn("-e", local_cmd)
    self.assertEqual(local_cmd[-1], "/repo/GNM[predict-all]")

  def test_install_for_colab_dry_run_warns_on_all(self) -> None:
    res = colab_gnm.install_for_colab(
        mode="all", install_system_deps=True, dry_run=True
    )
    self.assertTrue(res["dry_run"])
    self.assertTrue(any("all" in w for w in res["warnings"]))
    self.assertTrue(any("pip" in cmd for cmd in res["commands"]))

  def test_configure_mitsuba_variant_prefers_cuda_on_gpu(self) -> None:
    active = {"variant": None}
    fake_mi = types.ModuleType("mitsuba")
    fake_mi.variants = lambda: ["llvm_ad_rgb", "cuda_ad_rgb"]
    fake_mi.set_variant = lambda v: active.__setitem__("variant", v)
    fake_mi.variant = lambda: active["variant"]

    with (
        mock.patch.dict(sys.modules, {"mitsuba": fake_mi}),
        mock.patch.object(
            colab_gnm,
            "detect_nvidia_gpu",
            return_value={"available": True, "gpus": ["Tesla T4, 15360 MiB"]},
        ),
    ):
      selected = colab_gnm._configure_mitsuba_variant("auto")
      self.assertEqual(selected, "cuda_ad_rgb")

      selected_cpu = colab_gnm._configure_mitsuba_variant("cpu")
      self.assertEqual(selected_cpu, "llvm_ad_rgb")

  def test_close_model_backends_deduplicates_shared_backend(self) -> None:
    close_calls = []

    class _FakeBackend:
      def close(self) -> None:
        close_calls.append(1)

    shared = _FakeBackend()
    m1 = types.SimpleNamespace(backend=shared)
    m2 = types.SimpleNamespace(backend=shared)
    m3 = types.SimpleNamespace(backend=_FakeBackend())
    colab_gnm._close_model_backends(m1, m2, m3, None)
    self.assertEqual(len(close_calls), 2)


class MockedShapePipelineTest(unittest.TestCase):
  """Mocked unit tests for shape export & Head/Body generation pipelines."""

  def _install_shape_stubs(
      self,
      fake_np: types.ModuleType,
      *,
      gnm_model: object,
      exported_paths: list[str],
      render_calls: list[dict[str, object]],
  ) -> dict[str, types.ModuleType]:
    class _MajorVersion(enum.StrEnum):
      V4 = "4"

    class _Variant(enum.StrEnum):
      HEAD = "head"
      BODY = "body"

    class _RemoteSource(enum.StrEnum):
      HTTP = "http"
      HUGGING_FACE = "huggingface"
      KAGGLE = "kaggle"

    class _BasisType(enum.StrEnum):
      IDENTITY = "identity"
      EXPRESSION = "expression"

    class _Expression(enum.IntEnum):
      HAPPY = 5
      SURPRISE = 0

    class _FakeGNM:
      from_remote = staticmethod(lambda **kwargs: gnm_model)

    class _FakeIdentitySampler:
      def randomize_identities(self, num_samples=1, rng=None):
        del num_samples, rng
        return [fake_np.asarray([0.25, -0.25, 0.5, 0.0], dtype="float32")]

    class _FakeExpressionSampler:
      def sample_expression(self, class_label, num_samples=1, rng=None):
        del num_samples, rng
        val = 1.0 if class_label == _Expression.HAPPY else 0.5
        return [fake_np.asarray([val, 0.0, 0.0], dtype="float32")]

      def randomize_expressions(self, num_samples=1, rng=None):
        del num_samples, rng
        return [fake_np.asarray([0.1, 0.2, 0.3], dtype="float32")]

    class _FakeTrimesh:
      def __init__(self, vertices, faces, process=False):
        self.vertices = vertices
        self.faces = faces
        self.process = process

      def export(self, path: str) -> None:
        Path(path).write_text("FAKE_MESH", encoding="utf-8")
        exported_paths.append(path)

    gnm_pkg = types.ModuleType("gnm")
    shape_pkg = types.ModuleType("gnm.shape")
    specs_mod = types.ModuleType("gnm.shape.gnm_shape_specs")
    specs_mod.GNMRemoteSource = _RemoteSource

    gnm_numpy_mod = types.ModuleType("gnm.shape.gnm_numpy")
    gnm_numpy_mod.GNM = _FakeGNM
    gnm_numpy_mod.GNMMajorVersion = _MajorVersion
    gnm_numpy_mod.GNMVariant = _Variant

    semantic_mod = types.ModuleType("gnm.shape.semantic_sampler")
    semantic_mod.IdentitySampler = _FakeIdentitySampler
    semantic_mod.ExpressionSampler = _FakeExpressionSampler
    semantic_mod.Expression = _Expression

    gnm_utils_mod = types.ModuleType("gnm.shape.gnm_utils")
    gnm_utils_mod.BasisType = _BasisType
    gnm_utils_mod.region_to_component_indices_map = lambda basis_type, gnm: {
        "skel": [0, 1],
        "body": [2, 3],
        "face": [4],
    }

    vis_pkg = types.ModuleType("gnm.shape.visualization")
    render_mod = types.ModuleType("gnm.shape.visualization.render_gnm_mitsuba")
    render_common_mod = types.ModuleType("gnm.shape.visualization.render_common")
    cam_conv_mod = types.ModuleType("gnm.shape.visualization.camera_conversions")

    def _fake_look_at(camera_position, look_at, up_vector):
      del up_vector
      cam_z = float(camera_position[2])
      tgt_z = float(look_at[2])
      return fake_np.asarray(
          [
              [1.0, 0.0, 0.0, 0.0],
              [0.0, 1.0, 0.0, -float(look_at[1])],
              [0.0, 0.0, 1.0, -(cam_z - tgt_z)],
              [0.0, 0.0, 0.0, 1.0],
          ],
          dtype="float32",
      )

    render_common_mod.right_handed_look_at = _fake_look_at
    cam_conv_mod.opengl_extrinsics_to_opencv = lambda mat: mat

    def _fake_render_gnm(**kwargs):
      render_calls.append(kwargs)
      return fake_np.asarray([[[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]], dtype="float32")

    render_mod.render_gnm = _fake_render_gnm

    trimesh_mod = types.ModuleType("trimesh")
    trimesh_mod.Trimesh = _FakeTrimesh

    mi_mod = types.ModuleType("mitsuba")
    mi_mod.variants = lambda: ["llvm_ad_rgb"]
    mi_mod.set_variant = lambda v: None
    mi_mod.variant = lambda: "llvm_ad_rgb"

    gnm_pkg.shape = shape_pkg
    shape_pkg.gnm_shape_specs = specs_mod
    shape_pkg.gnm_numpy = gnm_numpy_mod
    shape_pkg.semantic_sampler = semantic_mod
    shape_pkg.gnm_utils = gnm_utils_mod
    shape_pkg.visualization = vis_pkg
    vis_pkg.render_gnm_mitsuba = render_mod
    vis_pkg.render_common = render_common_mod
    vis_pkg.camera_conversions = cam_conv_mod

    return {
        "numpy": fake_np,
        "trimesh": trimesh_mod,
        "mitsuba": mi_mod,
        "gnm": gnm_pkg,
        "gnm.shape": shape_pkg,
        "gnm.shape.gnm_shape_specs": specs_mod,
        "gnm.shape.gnm_numpy": gnm_numpy_mod,
        "gnm.shape.semantic_sampler": semantic_mod,
        "gnm.shape.gnm_utils": gnm_utils_mod,
        "gnm.shape.visualization": vis_pkg,
        "gnm.shape.visualization.render_gnm_mitsuba": render_mod,
        "gnm.shape.visualization.render_common": render_common_mod,
        "gnm.shape.visualization.camera_conversions": cam_conv_mod,
    }

  def test_run_shape_demo_head_exports_both_and_renders(self) -> None:
    fake_np = _build_fake_numpy_module()
    exported_paths: list[str] = []
    render_calls: list[dict[str, object]] = []
    received_inputs: dict[str, object] = {}

    class _MockHeadGNM:
      identity_dim = 4
      expression_dim = 3
      version = "4.0"
      triangles = [[0, 1, 2]]

      def __call__(self, identity=None, expression=None):
        received_inputs["identity"] = identity
        received_inputs["expression"] = expression
        return fake_np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype="float32",
        )

    stubs = self._install_shape_stubs(
        fake_np,
        gnm_model=_MockHeadGNM(),
        exported_paths=exported_paths,
        render_calls=render_calls,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      with (
          mock.patch.dict(sys.modules, stubs),
          mock.patch.object(
              colab_gnm,
              "_save_image_png",
              side_effect=lambda p, img: (Path(p).write_bytes(b"PNG"), Path(p))[1],
          ),
      ):
        summary = colab_gnm.run_shape_demo(
            variant="head",
            expression="happy",
            identity_seed=7,
            export_format="both",
            render=True,
            render_size=(256, 256),
            output_dir=tmpdir,
        )

      self.assertEqual(summary["variant"], "head")
      self.assertEqual(summary["expression"], "happy")
      self.assertEqual(summary["num_vertices"], 3)
      self.assertEqual(len(summary["mesh_paths"]), 2)
      self.assertTrue(summary["mesh_paths"][0].endswith(".obj"))
      self.assertTrue(summary["mesh_paths"][1].endswith(".glb"))
      self.assertTrue(Path(summary["params_path"]).exists())
      self.assertTrue(Path(summary["render_path"]).exists())
      self.assertEqual(len(render_calls), 1)
      self.assertEqual(render_calls[0]["image_size"], (256, 256))
      self.assertNotIn("world_to_camera", render_calls[0])
      # IdentitySampler and ExpressionSampler outputs reached gnm_model(...)
      self.assertEqual(received_inputs["identity"].tolist(), [0.25, -0.25, 0.5, 0.0])
      self.assertEqual(received_inputs["expression"].tolist(), [1.0, 0.0, 0.0])

  def test_run_shape_demo_body_uses_skeletal_pca_mapping(self) -> None:
    fake_np = _build_fake_numpy_module()
    exported_paths: list[str] = []
    render_calls: list[dict[str, object]] = []
    received_inputs: dict[str, object] = {}

    class _MockBodyGNM:
      identity_dim = 5
      expression_dim = 3
      version = "4.0"
      triangles = [[0, 1, 2]]
      skeletal_pca_mapping = fake_np.asarray([[2.0, 0.0], [0.0, 3.0]], dtype="float32")

      def __call__(self, identity=None, expression=None):
        received_inputs["identity"] = identity
        received_inputs["expression"] = expression
        return fake_np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype="float32",
        )

    stubs = self._install_shape_stubs(
        fake_np,
        gnm_model=_MockBodyGNM(),
        exported_paths=exported_paths,
        render_calls=render_calls,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch.dict(sys.modules, stubs):
        summary = colab_gnm.run_shape_demo(
            variant="body",
            expression="neutral",
            identity_seed=1,
            skeletal_scale=1.0,
            body_residual_scale=0.5,
            export_format="glb",
            render=False,
            output_dir=tmpdir,
        )

      self.assertEqual(summary["variant"], "body")
      self.assertEqual(len(summary["mesh_paths"]), 1)
      self.assertIsNone(summary["render_path"])
      # Seed=1 -> _FakeRng standard_normal yields 0.2;
      # skel: [0.2, 0.2] @ [[2, 0], [0, 3]] = [0.4, 0.6]; residuals * 0.5 = 0.1.
      ident = received_inputs["identity"].tolist()
      self.assertAlmostEqual(ident[0], 0.4, places=5)
      self.assertAlmostEqual(ident[1], 0.6, places=5)
      self.assertAlmostEqual(ident[2], 0.1, places=5)
      self.assertAlmostEqual(ident[3], 0.1, places=5)
      self.assertAlmostEqual(ident[4], 0.1, places=5)

  def test_run_shape_demo_body_render_passes_full_body_camera(self) -> None:
    fake_np = _build_fake_numpy_module()
    exported_paths: list[str] = []
    render_calls: list[dict[str, object]] = []

    class _MockTallBodyGNM:
      identity_dim = 5
      expression_dim = 3
      version = "4.0"
      triangles = [[0, 1, 2]]
      skeletal_pca_mapping = None

      def __call__(self, identity=None, expression=None):
        del identity, expression
        # 1.71m tall, 1.60m wide, 0.35m deep body bounding box.
        return fake_np.asarray(
            [
                [-0.80, 0.0, -0.175],
                [0.80, 1.71, 0.175],
                [0.0, 0.85, 0.0],
            ],
            dtype="float32",
        )

    stubs = self._install_shape_stubs(
        fake_np,
        gnm_model=_MockTallBodyGNM(),
        exported_paths=exported_paths,
        render_calls=render_calls,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
      with (
          mock.patch.dict(sys.modules, stubs),
          mock.patch.object(
              colab_gnm,
              "_save_image_png",
              side_effect=lambda p, img: (Path(p).write_bytes(b"PNG"), Path(p))[1],
          ),
      ):
        summary = colab_gnm.run_shape_demo(
            variant="body",
            expression="neutral",
            export_format="none",
            render=True,
            render_size=(360, 640),
            output_dir=tmpdir,
        )

      self.assertTrue(Path(summary["render_path"]).exists())
      self.assertEqual(len(render_calls), 1)
      call_kwargs = render_calls[0]
      self.assertIn("world_to_camera", call_kwargs)
      self.assertIn("camera_to_image", call_kwargs)
      w2c = call_kwargs["world_to_camera"]
      c2i = call_kwargs["camera_to_image"]
      self.assertEqual(w2c.shape, (4, 4))
      self.assertEqual(c2i.shape, (3, 3))
      # Square pixels (fx == fy > 0), zero skew, centered principal point.
      fx = float(c2i[0][0])
      fy = float(c2i[1][1])
      skew = float(c2i[0][1])
      self.assertGreater(fx, 0.0)
      self.assertAlmostEqual(fx, fy, places=5)
      self.assertAlmostEqual(skew, 0.0, places=5)
      self.assertAlmostEqual(float(c2i[0][2]), 180.0, places=5)
      self.assertAlmostEqual(float(c2i[1][2]), 320.0, places=5)

  def test_run_shape_demo_rejects_non_positive_render_size(self) -> None:
    with self.assertRaises(ValueError):
      colab_gnm.run_shape_demo(variant="head", render_size=(0, 512))
    with self.assertRaises(ValueError):
      colab_gnm.run_shape_demo(variant="body", render_size=(512, -10))


class MockedPredictionPipelineTest(unittest.TestCase):
  """Mocked unit tests for prediction helpers, image GMR/landmarks, and video GMR."""

  def test_build_tflite_options_warns_only_on_gpu(self) -> None:
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _FakeTFLiteOptions:
      accelerator: str = "cpu"
      enforce_f32: bool = True

    tflite_mod = types.ModuleType("gnm.prediction.predictors.backends.tflite")
    tflite_mod.TFLiteOptions = _FakeTFLiteOptions
    stubs = {
        "gnm": types.ModuleType("gnm"),
        "gnm.prediction": types.ModuleType("gnm.prediction"),
        "gnm.prediction.predictors": types.ModuleType("gnm.prediction.predictors"),
        "gnm.prediction.predictors.backends": types.ModuleType(
            "gnm.prediction.predictors.backends"
        ),
        "gnm.prediction.predictors.backends.tflite": tflite_mod,
    }
    stubs["gnm"].prediction = stubs["gnm.prediction"]
    stubs["gnm.prediction"].predictors = stubs["gnm.prediction.predictors"]
    stubs["gnm.prediction.predictors"].backends = stubs[
        "gnm.prediction.predictors.backends"
    ]
    stubs["gnm.prediction.predictors.backends"].tflite = tflite_mod

    with mock.patch.dict(sys.modules, stubs):
      with warnings.catch_warnings(record=True) as caught_cpu:
        warnings.simplefilter("always")
        opts_cpu = colab_gnm._build_tflite_options("cpu")
      self.assertEqual(opts_cpu.accelerator, "cpu")
      self.assertEqual(len(caught_cpu), 0)

      with warnings.catch_warnings(record=True) as caught_gpu:
        warnings.simplefilter("always")
        opts_gpu = colab_gnm._build_tflite_options("gpu")
      self.assertEqual(opts_gpu.accelerator, "gpu")
      self.assertEqual(len(caught_gpu), 1)
      self.assertIn("100% GPU delegation", str(caught_gpu[0].message))

  def test_customize_fitter_stages_updates_steps_schedule_and_chunk_sampler(self) -> None:
    @dataclasses.dataclass(frozen=True)
    class _FakeChunkSampler:
      chunk_size: int = 65
      steps_per_chunk: int = 2000

    @dataclasses.dataclass(frozen=True)
    class _FakeStageConfig:
      name: str
      num_steps: int
      learning_rate: object
      sampler: object

    sampling_mod = types.ModuleType("gnm.prediction.fitter.sampling")
    sampling_mod.ChunkSampler = _FakeChunkSampler
    presets_mod = types.ModuleType("gnm.prediction.fitter.scenarios.presets")
    presets_mod.warmup_cosine_schedule = lambda n: f"schedule_{n}"

    stubs = {
        "gnm": types.ModuleType("gnm"),
        "gnm.prediction": types.ModuleType("gnm.prediction"),
        "gnm.prediction.fitter": types.ModuleType("gnm.prediction.fitter"),
        "gnm.prediction.fitter.sampling": sampling_mod,
        "gnm.prediction.fitter.scenarios": types.ModuleType(
            "gnm.prediction.fitter.scenarios"
        ),
        "gnm.prediction.fitter.scenarios.presets": presets_mod,
    }
    stubs["gnm"].prediction = stubs["gnm.prediction"]
    stubs["gnm.prediction"].fitter = stubs["gnm.prediction.fitter"]
    stubs["gnm.prediction.fitter"].sampling = sampling_mod
    stubs["gnm.prediction.fitter"].scenarios = stubs[
        "gnm.prediction.fitter.scenarios"
    ]
    stubs["gnm.prediction.fitter.scenarios"].presets = presets_mod

    stages = (
        _FakeStageConfig("calibration", 2000, "old", "uniform"),
        _FakeStageConfig("temporal", 2000, "old", _FakeChunkSampler()),
    )
    with mock.patch.dict(sys.modules, stubs):
      updated = colab_gnm._customize_fitter_stages(stages, 250)

    self.assertEqual(updated[0].num_steps, 250)
    self.assertEqual(updated[0].learning_rate, "schedule_250")
    self.assertEqual(updated[1].num_steps, 250)
    self.assertEqual(updated[1].sampler.steps_per_chunk, 250)

  def test_run_predict_image_gmr_with_openxr_and_cache_routing(self) -> None:
    fake_np = _build_fake_numpy_module()
    closed_backends: list[str] = []
    cache_dir_calls: dict[str, object] = {}

    class _MajorVersion(enum.StrEnum):
      V4 = "4"

    class _Variant(enum.StrEnum):
      HEAD = "head"

    class _RemoteSource(enum.StrEnum):
      HTTP = "http"
      HUGGING_FACE = "huggingface"
      KAGGLE = "kaggle"

    class _Scenario(enum.StrEnum):
      SINGLE_PERSON_IMAGE = "single_person_image"
      SINGLE_PERSON_VIDEO = "single_person_video"

    class _LandmarkPreset(enum.StrEnum):
      EDGE_XXS = "edge_xxs"
      VIT_LARGE = "vit_large"

    class _GMRPreset(enum.StrEnum):
      VIT_LARGE = "vit_large"

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _FakeTFLiteOptions:
      accelerator: str = "cpu"
      enforce_f32: bool = True

    class _NamedBackend:
      def __init__(self, name: str) -> None:
        self._name = name

      def close(self) -> None:
        closed_backends.append(self._name)

    class _FakeLandmarkModel:
      def __init__(self, name: str) -> None:
        self.backend = _NamedBackend(name)

      @classmethod
      def from_remote(cls, **kwargs):
        cache_dir_calls["landmark"] = kwargs.get("cache_dir")
        return cls("landmark")

    class _FakeGMRModel:
      def __init__(self) -> None:
        self.backend = _NamedBackend("gmr")

      @classmethod
      def from_remote(cls, **kwargs):
        cache_dir_calls["gmr"] = kwargs.get("cache_dir")
        return cls()

      def roi_from_box(self, box):
        return ("roi", box)

      def predict_from_rois(self, images, rois, camera_to_image=None):
        del images, rois, camera_to_image
        return types.SimpleNamespace(
            identity=fake_np.asarray([[0.1, 0.2]], dtype="float32"),
            expression=fake_np.asarray([[0.3, 0.4]], dtype="float32"),
            rotations=fake_np.asarray(
                [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]],
                dtype="float32",
            ),
            translation=fake_np.asarray([[0.0, 0.0, 1.0]], dtype="float32"),
        )

    class _FakeGNM:
      joint_names = ("neck", "head", "left_eye", "right_eye")
      triangles = [[0, 1, 2]]

      @classmethod
      def from_remote(cls, **kwargs):
        cache_dir_calls["gnm"] = kwargs.get("cache_dir")
        return cls()

      def __call__(self, **kwargs):
        del kwargs
        return fake_np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype="float32",
        )

    class _FakeOpenXRConversion:
      output_expression_names = ("jaw_drop", "eyes_look_up_l")

      @classmethod
      def from_remote(cls, **kwargs):
        cache_dir_calls["openxr"] = kwargs.get("cache_dir")
        return cls()

      def pca_to_openxr(self, expression, *, left_eye_rotation=None, right_eye_rotation=None):
        assert left_eye_rotation is not None and right_eye_rotation is not None
        del expression
        return fake_np.asarray([0.5, 0.25], dtype="float32")

    class _FakeTrimesh:
      def __init__(self, vertices, faces, process=False):
        del vertices, faces, process

      def export(self, path: str) -> None:
        Path(path).write_text("GLB", encoding="utf-8")

    # Build package tree stubs.
    gnm_pkg = types.ModuleType("gnm")
    gnm_specs_mod = types.ModuleType("gnm.gnm_specs")
    gnm_specs_mod.GNMMajorVersion = _MajorVersion

    shape_pkg = types.ModuleType("gnm.shape")
    shape_specs_mod = types.ModuleType("gnm.shape.gnm_shape_specs")
    shape_specs_mod.GNMRemoteSource = _RemoteSource
    gnm_numpy_mod = types.ModuleType("gnm.shape.gnm_numpy")
    gnm_numpy_mod.GNM = _FakeGNM
    gnm_numpy_mod.GNMMajorVersion = _MajorVersion
    gnm_numpy_mod.GNMVariant = _Variant

    vis_pkg = types.ModuleType("gnm.shape.visualization")
    render_mod = types.ModuleType("gnm.shape.visualization.render_gnm_mitsuba")
    render_mod.render_gnm = lambda **kwargs: fake_np.asarray(
        [[[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]], dtype="float32"
    )

    conv_pkg = types.ModuleType("gnm.shape.conversion")
    oxr_pkg = types.ModuleType("gnm.shape.conversion.openxr")
    oxr_mod = types.ModuleType("gnm.shape.conversion.openxr.openxr_conversion")
    oxr_mod.OpenXRConversion = _FakeOpenXRConversion

    pred_pkg = types.ModuleType("gnm.prediction")
    fitter_pkg = types.ModuleType("gnm.prediction.fitter")
    loader_mod = types.ModuleType("gnm.prediction.fitter.sample_data_loader")
    fake_img = fake_np.asarray([[[10, 20, 30], [40, 50, 60]]], dtype="uint8")
    loader_mod.load_sample = lambda path: types.SimpleNamespace(
        scenario=_Scenario.SINGLE_PERSON_IMAGE,
        images=fake_img,
    )
    scen_pkg = types.ModuleType("gnm.prediction.fitter.scenarios")
    scen_mod = types.ModuleType("gnm.prediction.fitter.scenarios.scenario")
    scen_mod.Scenario = _Scenario

    models_pkg = types.ModuleType("gnm.prediction.models")
    catalog_mod = types.ModuleType("gnm.prediction.models.catalog")
    catalog_mod.LandmarkModelPreset = _LandmarkPreset
    catalog_mod.GMRModelPreset = _GMRPreset

    predictors_pkg = types.ModuleType("gnm.prediction.predictors")
    landmarks_mod = types.ModuleType("gnm.prediction.predictors.landmarks")
    landmarks_mod.LandmarkModel = _FakeLandmarkModel
    gmr_mod = types.ModuleType("gnm.prediction.predictors.gmr")
    gmr_mod.GMRModel = _FakeGMRModel

    backends_pkg = types.ModuleType("gnm.prediction.predictors.backends")
    tflite_mod = types.ModuleType("gnm.prediction.predictors.backends.tflite")
    tflite_mod.TFLiteOptions = _FakeTFLiteOptions

    core_pkg = types.ModuleType("gnm.prediction.predictors.core")
    cam_mod = types.ModuleType("gnm.prediction.predictors.core.camera")

    class _FakePinhole:
      def __init__(self) -> None:
        self.camera_to_image = fake_np.asarray(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            dtype="float32",
        )

      @classmethod
      def from_image_sizes(cls, sizes):
        del sizes
        return cls()

      def crop(self, rois):
        del rois
        return self.camera_to_image

    cam_mod.PinholeIntrinsics = _FakePinhole

    det_pkg = types.ModuleType("gnm.prediction.predictors.detectors")
    iter_det_mod = types.ModuleType(
        "gnm.prediction.predictors.detectors.iterative_detector"
    )

    class _FakeIterativeDetector:
      def __init__(self, model) -> None:
        self.model = model

      def predict_from_image(self, img):
        del img
        return [types.SimpleNamespace(xyxy=[0.0, 0.0, 10.0, 10.0])]

    iter_det_mod.IterativeDetector = _FakeIterativeDetector

    trimesh_mod = types.ModuleType("trimesh")
    trimesh_mod.Trimesh = _FakeTrimesh
    mi_mod = types.ModuleType("mitsuba")
    mi_mod.variants = lambda: ["llvm_ad_rgb"]
    mi_mod.set_variant = lambda v: None
    mi_mod.variant = lambda: "llvm_ad_rgb"

    stubs = {
        "numpy": fake_np,
        "trimesh": trimesh_mod,
        "mitsuba": mi_mod,
        "gnm": gnm_pkg,
        "gnm.gnm_specs": gnm_specs_mod,
        "gnm.shape": shape_pkg,
        "gnm.shape.gnm_shape_specs": shape_specs_mod,
        "gnm.shape.gnm_numpy": gnm_numpy_mod,
        "gnm.shape.visualization": vis_pkg,
        "gnm.shape.visualization.render_gnm_mitsuba": render_mod,
        "gnm.shape.conversion": conv_pkg,
        "gnm.shape.conversion.openxr": oxr_pkg,
        "gnm.shape.conversion.openxr.openxr_conversion": oxr_mod,
        "gnm.prediction": pred_pkg,
        "gnm.prediction.fitter": fitter_pkg,
        "gnm.prediction.fitter.sample_data_loader": loader_mod,
        "gnm.prediction.fitter.scenarios": scen_pkg,
        "gnm.prediction.fitter.scenarios.scenario": scen_mod,
        "gnm.prediction.models": models_pkg,
        "gnm.prediction.models.catalog": catalog_mod,
        "gnm.prediction.predictors": predictors_pkg,
        "gnm.prediction.predictors.landmarks": landmarks_mod,
        "gnm.prediction.predictors.gmr": gmr_mod,
        "gnm.prediction.predictors.backends": backends_pkg,
        "gnm.prediction.predictors.backends.tflite": tflite_mod,
        "gnm.prediction.predictors.core": core_pkg,
        "gnm.prediction.predictors.core.camera": cam_mod,
        "gnm.prediction.predictors.detectors": det_pkg,
        "gnm.prediction.predictors.detectors.iterative_detector": iter_det_mod,
    }
    # Wire parent attributes for `from a.b import c`.
    gnm_pkg.gnm_specs = gnm_specs_mod
    gnm_pkg.shape = shape_pkg
    gnm_pkg.prediction = pred_pkg
    shape_pkg.gnm_shape_specs = shape_specs_mod
    shape_pkg.gnm_numpy = gnm_numpy_mod
    shape_pkg.visualization = vis_pkg
    shape_pkg.conversion = conv_pkg
    vis_pkg.render_gnm_mitsuba = render_mod
    conv_pkg.openxr = oxr_pkg
    oxr_pkg.openxr_conversion = oxr_mod
    pred_pkg.fitter = fitter_pkg
    pred_pkg.models = models_pkg
    pred_pkg.predictors = predictors_pkg
    fitter_pkg.sample_data_loader = loader_mod
    fitter_pkg.scenarios = scen_pkg
    scen_pkg.scenario = scen_mod
    models_pkg.catalog = catalog_mod
    predictors_pkg.landmarks = landmarks_mod
    predictors_pkg.gmr = gmr_mod
    predictors_pkg.backends = backends_pkg
    predictors_pkg.core = core_pkg
    predictors_pkg.detectors = det_pkg
    backends_pkg.tflite = tflite_mod
    core_pkg.camera = cam_mod
    det_pkg.iterative_detector = iter_det_mod

    with tempfile.TemporaryDirectory() as tmpdir:
      cache_root = str(Path(tmpdir) / "drive_cache")
      with (
          mock.patch.dict(sys.modules, stubs),
          mock.patch.object(
              colab_gnm,
              "_save_image_png",
              side_effect=lambda p, img: (Path(p).write_bytes(b"PNG"), Path(p))[1],
          ),
      ):
        summary = colab_gnm.run_predict_image(
            input_path="single_image/image_01.jpg",
            mode="gmr",
            profile="fast-cpu",
            export_format="glb",
            openxr=True,
            cache_dir=cache_root,
            output_dir=Path(tmpdir) / "out",
        )

      self.assertEqual(summary["mode"], "gmr")
      self.assertEqual(summary["profile"], "fast-cpu")
      self.assertEqual(closed_backends, ["landmark", "gmr"])
      self.assertEqual(cache_dir_calls["landmark"], str(Path(cache_root) / "prediction"))
      self.assertEqual(cache_dir_calls["gmr"], str(Path(cache_root) / "prediction"))
      self.assertEqual(cache_dir_calls["gnm"], cache_root)
      self.assertEqual(cache_dir_calls["openxr"], cache_root)
      self.assertTrue(Path(summary["params_path"]).exists())
      self.assertTrue(Path(summary["render_path"]).exists())
      self.assertTrue(Path(summary["openxr_path"]).exists())
      self.assertEqual(len(summary["mesh_paths"]), 1)

  def test_run_predict_video_gmr_with_confidence_tracker_and_openxr_postproc(self) -> None:
    fake_np = _build_fake_numpy_module()
    closed_backends: list[str] = []
    postproc_log: list[str] = []
    written_videos: list[dict[str, object]] = []

    class _MajorVersion(enum.StrEnum):
      V4 = "4"

    class _Variant(enum.StrEnum):
      HEAD = "head"

    class _RemoteSource(enum.StrEnum):
      HTTP = "http"

    class _Scenario(enum.StrEnum):
      SINGLE_PERSON_VIDEO = "single_person_video"

    class _LandmarkPreset(enum.StrEnum):
      EDGE_XXS = "edge_xxs"
      VIT_LARGE = "vit_large"

    class _GMRPreset(enum.StrEnum):
      VIT_LARGE = "vit_large"

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _FakeTFLiteOptions:
      accelerator: str = "cpu"
      enforce_f32: bool = True

    class _NamedBackend:
      def __init__(self, name: str) -> None:
        self._name = name

      def close(self) -> None:
        closed_backends.append(self._name)

    class _FakeLandmarkModel:
      def __init__(self) -> None:
        self.backend = _NamedBackend("vid_detector")

      @classmethod
      def from_remote(cls, **kwargs):
        del kwargs
        return cls()

    class _FakeGMRModel:
      def __init__(self) -> None:
        self.backend = _NamedBackend("vid_gmr")

      @classmethod
      def from_remote(cls, **kwargs):
        del kwargs
        return cls()

      def roi_from_box(self, box):
        return ("roi", box)

      def predict_from_rois(self, images, rois, camera_to_image=None):
        del images, rois, camera_to_image
        return types.SimpleNamespace(
            identity=fake_np.asarray([[0.1], [0.1]], dtype="float32"),
            expression=fake_np.asarray([[0.2, 0.3], [0.4, 0.5]], dtype="float32"),
            rotations=fake_np.asarray(
                [
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]],
                    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]],
                ],
                dtype="float32",
            ),
            translation=fake_np.asarray([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype="float32"),
        )

    class _FakeGNM:
      joint_names = ("neck", "head", "left_eye", "right_eye")
      triangles = [[0, 1, 2]]

      @classmethod
      def from_remote(cls, **kwargs):
        del kwargs
        return cls()

      def __call__(self, **kwargs):
        del kwargs
        return fake_np.asarray([[[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]], dtype="float32")

    class _FakeOpenXRConversion:
      output_expression_names = ("jaw_drop", "tongue_out")

      @classmethod
      def from_remote(cls, **kwargs):
        del kwargs
        return cls()

      def pca_to_openxr(self, expression, *, left_eye_rotation=None, right_eye_rotation=None):
        del expression, left_eye_rotation, right_eye_rotation
        return fake_np.asarray([[0.5, 0.1], [0.6, 0.2]], dtype="float32")

    def _make_postproc(tag: str):
      class _PP:
        def postprocess(self, params):
          postproc_log.append(tag)
          return params

      return _PP

    gnm_pkg = types.ModuleType("gnm")
    gnm_specs_mod = types.ModuleType("gnm.gnm_specs")
    gnm_specs_mod.GNMMajorVersion = _MajorVersion

    shape_pkg = types.ModuleType("gnm.shape")
    shape_specs_mod = types.ModuleType("gnm.shape.gnm_shape_specs")
    shape_specs_mod.GNMRemoteSource = _RemoteSource
    gnm_numpy_mod = types.ModuleType("gnm.shape.gnm_numpy")
    gnm_numpy_mod.GNM = _FakeGNM
    gnm_numpy_mod.GNMMajorVersion = _MajorVersion
    gnm_numpy_mod.GNMVariant = _Variant

    vis_pkg = types.ModuleType("gnm.shape.visualization")
    render_mod = types.ModuleType("gnm.shape.visualization.render_gnm_mitsuba")
    render_mod.render_gnm = lambda **kwargs: fake_np.asarray(
        [[[[0.5, 0.5, 0.5]]], [[[0.5, 0.5, 0.5]]]], dtype="float32"
    )

    conv_pkg = types.ModuleType("gnm.shape.conversion")
    oxr_pkg = types.ModuleType("gnm.shape.conversion.openxr")
    oxr_mod = types.ModuleType("gnm.shape.conversion.openxr.openxr_conversion")
    oxr_mod.OpenXRConversion = _FakeOpenXRConversion
    p2o_pkg = types.ModuleType("gnm.shape.conversion.openxr.pca_to_openxr")
    pp_pkg = types.ModuleType(
        "gnm.shape.conversion.openxr.pca_to_openxr.postprocessing"
    )
    pp_mod = types.ModuleType(
        "gnm.shape.conversion.openxr.pca_to_openxr.postprocessing.animation_signal_postprocessor"
    )
    pp_mod.SelectiveSmoothingPostprocessor = _make_postproc("smooth")
    pp_mod.TonguePostprocessor = _make_postproc("tongue")
    pp_mod.EyeWinkPostprocessor = _make_postproc("wink")

    pred_pkg = types.ModuleType("gnm.prediction")
    fitter_pkg = types.ModuleType("gnm.prediction.fitter")
    loader_mod = types.ModuleType("gnm.prediction.fitter.sample_data_loader")
    fake_frames = fake_np.asarray(
        [[[[10, 20, 30]]], [[[40, 50, 60]]]], dtype="uint8"
    )
    loader_mod.load_sample = lambda path, max_frames=None, scale=1.0: types.SimpleNamespace(
        scenario=_Scenario.SINGLE_PERSON_VIDEO,
        images=fake_frames,
    )
    scen_pkg = types.ModuleType("gnm.prediction.fitter.scenarios")
    scen_mod = types.ModuleType("gnm.prediction.fitter.scenarios.scenario")
    scen_mod.Scenario = _Scenario

    models_pkg = types.ModuleType("gnm.prediction.models")
    catalog_mod = types.ModuleType("gnm.prediction.models.catalog")
    catalog_mod.LandmarkModelPreset = _LandmarkPreset
    catalog_mod.GMRModelPreset = _GMRPreset

    predictors_pkg = types.ModuleType("gnm.prediction.predictors")
    landmarks_mod = types.ModuleType("gnm.prediction.predictors.landmarks")
    landmarks_mod.LandmarkModel = _FakeLandmarkModel
    gmr_mod = types.ModuleType("gnm.prediction.predictors.gmr")
    gmr_mod.GMRModel = _FakeGMRModel

    backends_pkg = types.ModuleType("gnm.prediction.predictors.backends")
    tflite_mod = types.ModuleType("gnm.prediction.predictors.backends.tflite")
    tflite_mod.TFLiteOptions = _FakeTFLiteOptions

    core_pkg = types.ModuleType("gnm.prediction.predictors.core")
    cam_mod = types.ModuleType("gnm.prediction.predictors.core.camera")

    class _FakePinhole:
      def __init__(self) -> None:
        self.camera_to_image = fake_np.asarray(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            dtype="float32",
        )

      @classmethod
      def from_image_sizes(cls, sizes):
        del sizes
        return cls()

      def crop(self, rois):
        del rois
        return self.camera_to_image

    cam_mod.PinholeIntrinsics = _FakePinhole

    det_pkg = types.ModuleType("gnm.prediction.predictors.detectors")
    sw_mod = types.ModuleType(
        "gnm.prediction.predictors.detectors.sliding_window_detector"
    )
    sw_mod.SlidingWindowDetector = lambda model: types.SimpleNamespace(model=model)

    trk_pkg = types.ModuleType("gnm.prediction.predictors.trackers")
    conf_mod = types.ModuleType(
        "gnm.prediction.predictors.trackers.confidence_tracker"
    )

    class _FakeConfidenceTracker:
      def __init__(self, detector, verbose=False) -> None:
        self.detector = detector
        self.verbose = verbose

      def track_in_video(self, frames):
        del frames
        return [types.SimpleNamespace(boxes=["box0", "box1"])]

    conf_mod.ConfidenceTracker = _FakeConfidenceTracker

    media_mod = types.ModuleType("mediapy")

    def _fake_write_video(path, frames, fps=25.0):
      Path(path).write_bytes(b"MP4")
      written_videos.append({"path": path, "num_frames": len(frames), "fps": fps})

    media_mod.write_video = _fake_write_video

    mi_mod = types.ModuleType("mitsuba")
    mi_mod.variants = lambda: ["llvm_ad_rgb"]
    mi_mod.set_variant = lambda v: None
    mi_mod.variant = lambda: "llvm_ad_rgb"

    stubs = {
        "numpy": fake_np,
        "mediapy": media_mod,
        "mitsuba": mi_mod,
        "gnm": gnm_pkg,
        "gnm.gnm_specs": gnm_specs_mod,
        "gnm.shape": shape_pkg,
        "gnm.shape.gnm_shape_specs": shape_specs_mod,
        "gnm.shape.gnm_numpy": gnm_numpy_mod,
        "gnm.shape.visualization": vis_pkg,
        "gnm.shape.visualization.render_gnm_mitsuba": render_mod,
        "gnm.shape.conversion": conv_pkg,
        "gnm.shape.conversion.openxr": oxr_pkg,
        "gnm.shape.conversion.openxr.openxr_conversion": oxr_mod,
        "gnm.shape.conversion.openxr.pca_to_openxr": p2o_pkg,
        "gnm.shape.conversion.openxr.pca_to_openxr.postprocessing": pp_pkg,
        "gnm.shape.conversion.openxr.pca_to_openxr.postprocessing.animation_signal_postprocessor": pp_mod,
        "gnm.prediction": pred_pkg,
        "gnm.prediction.fitter": fitter_pkg,
        "gnm.prediction.fitter.sample_data_loader": loader_mod,
        "gnm.prediction.fitter.scenarios": scen_pkg,
        "gnm.prediction.fitter.scenarios.scenario": scen_mod,
        "gnm.prediction.models": models_pkg,
        "gnm.prediction.models.catalog": catalog_mod,
        "gnm.prediction.predictors": predictors_pkg,
        "gnm.prediction.predictors.landmarks": landmarks_mod,
        "gnm.prediction.predictors.gmr": gmr_mod,
        "gnm.prediction.predictors.backends": backends_pkg,
        "gnm.prediction.predictors.backends.tflite": tflite_mod,
        "gnm.prediction.predictors.core": core_pkg,
        "gnm.prediction.predictors.core.camera": cam_mod,
        "gnm.prediction.predictors.detectors": det_pkg,
        "gnm.prediction.predictors.detectors.sliding_window_detector": sw_mod,
        "gnm.prediction.predictors.trackers": trk_pkg,
        "gnm.prediction.predictors.trackers.confidence_tracker": conf_mod,
    }
    gnm_pkg.gnm_specs = gnm_specs_mod
    gnm_pkg.shape = shape_pkg
    gnm_pkg.prediction = pred_pkg
    shape_pkg.gnm_shape_specs = shape_specs_mod
    shape_pkg.gnm_numpy = gnm_numpy_mod
    shape_pkg.visualization = vis_pkg
    shape_pkg.conversion = conv_pkg
    vis_pkg.render_gnm_mitsuba = render_mod
    conv_pkg.openxr = oxr_pkg
    oxr_pkg.openxr_conversion = oxr_mod
    oxr_pkg.pca_to_openxr = p2o_pkg
    p2o_pkg.postprocessing = pp_pkg
    pp_pkg.animation_signal_postprocessor = pp_mod
    pred_pkg.fitter = fitter_pkg
    pred_pkg.models = models_pkg
    pred_pkg.predictors = predictors_pkg
    fitter_pkg.sample_data_loader = loader_mod
    fitter_pkg.scenarios = scen_pkg
    scen_pkg.scenario = scen_mod
    models_pkg.catalog = catalog_mod
    predictors_pkg.landmarks = landmarks_mod
    predictors_pkg.gmr = gmr_mod
    predictors_pkg.backends = backends_pkg
    predictors_pkg.core = core_pkg
    predictors_pkg.detectors = det_pkg
    predictors_pkg.trackers = trk_pkg
    backends_pkg.tflite = tflite_mod
    core_pkg.camera = cam_mod
    det_pkg.sliding_window_detector = sw_mod
    trk_pkg.confidence_tracker = conf_mod

    with tempfile.TemporaryDirectory() as tmpdir:
      with mock.patch.dict(sys.modules, stubs):
        summary = colab_gnm.run_predict_video(
            input_path="video/set_01/clip_01.mp4",
            mode="gmr",
            tracker_type="confidence",
            profile="fast-cpu",
            max_frames=2,
            scale=0.5,
            fps=12.0,
            openxr=True,
            postprocess_openxr=True,
            output_dir=tmpdir,
        )

      self.assertEqual(summary["mode"], "gmr")
      self.assertEqual(summary["tracker"], "confidence")
      self.assertEqual(summary["num_frames"], 2)
      self.assertEqual(summary["tracked_frames"], 2)
      self.assertEqual(closed_backends, ["vid_detector", "vid_gmr"])
      # 2 frames * 3 postprocessors (SelectiveSmoothing, Tongue, EyeWink)
      self.assertEqual(
          postproc_log,
          ["smooth", "tongue", "wink", "smooth", "tongue", "wink"],
      )
      self.assertEqual(len(written_videos), 1)
      self.assertAlmostEqual(written_videos[0]["fps"], 12.0)
      self.assertTrue(Path(summary["video_path"]).exists())
      self.assertTrue(Path(summary["params_path"]).exists())
      self.assertTrue(Path(summary["openxr_path"]).exists())

  def test_main_setup_dry_run_exits_zero(self) -> None:
    buf = io.StringIO()
    with mock.patch("sys.stdout", buf):
      rc = colab_gnm.main(["setup", "--mode", "shape", "--dry-run"])
    self.assertEqual(rc, 0)
    payload = json.loads(buf.getvalue())
    self.assertTrue(payload["dry_run"])
    self.assertEqual(payload["mode"], "shape")
    self.assertTrue(any("pip" in cmd for cmd in payload["commands"]))

  def test_main_setup_system_deps_only_dry_run_skips_pip(self) -> None:
    buf = io.StringIO()
    with (
        mock.patch("sys.stdout", buf),
        mock.patch("platform.system", return_value="Linux"),
        mock.patch("shutil.which", side_effect=lambda name: f"/usr/bin/{name}"),
    ):
      rc = colab_gnm.main(["setup", "--install-system-deps", "--dry-run"])
    self.assertEqual(rc, 0)
    payload = json.loads(buf.getvalue())
    self.assertTrue(payload["dry_run"])
    self.assertTrue(any("apt-get" in cmd for cmd in payload["commands"]))
    self.assertFalse(any("pip" in cmd for cmd in payload["commands"]))

  def test_run_predict_image_fit_closes_landmarks_before_loading_gmr(self) -> None:
    fake_np = _build_fake_numpy_module()
    lifecycle: list[str] = []

    class _MajorVersion(enum.StrEnum):
      V4 = "4"

    class _Variant(enum.StrEnum):
      HEAD = "head"

    class _RemoteSource(enum.StrEnum):
      HTTP = "http"

    class _Scenario(enum.StrEnum):
      SINGLE_PERSON_IMAGE = "single_person_image"

    class _LandmarkPreset(enum.StrEnum):
      EDGE_XXS = "edge_xxs"
      VIT_LARGE = "vit_large"

    class _GMRPreset(enum.StrEnum):
      VIT_LARGE = "vit_large"

    class _RenderDevice(enum.StrEnum):
      CPU = "cpu"
      GPU = "gpu"
      AUTO = "auto"

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class _FakeTFLiteOptions:
      accelerator: str = "cpu"
      enforce_f32: bool = True

    @dataclasses.dataclass(frozen=True)
    class _FakeStage:
      name: str
      num_steps: int
      learning_rate: object
      sampler: object

    class _TrackedBackend:
      def __init__(self, tag: str) -> None:
        self._tag = tag

      def close(self) -> None:
        lifecycle.append(f"close_{self._tag}")

    class _FakeLandmarkModel:
      def __init__(self, preset_name: str) -> None:
        self.backend = _TrackedBackend(f"landmark_{preset_name}")

      @classmethod
      def from_remote(cls, **kwargs):
        preset = kwargs["preset"].value
        lifecycle.append(f"load_landmark_{preset}")
        return cls(preset)

    class _FakeGMRModel:
      def __init__(self) -> None:
        self.backend = _TrackedBackend("gmr")

      @classmethod
      def from_remote(cls, **kwargs):
        del kwargs
        lifecycle.append("load_gmr")
        return cls()

    class _FakeGNM:
      joint_names = ("neck", "head", "left_eye", "right_eye")
      triangles = [[0, 1, 2]]

      def __call__(self, **kwargs):
        del kwargs
        return fake_np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype="float32",
        )

    class _FakePipeline:
      def __init__(self, processors=()) -> None:
        self.processors = processors

      def process(self, collection, parameters):
        return collection, parameters

    class _FakeFitter:
      def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

      def process(self, observations, params):
        lifecycle.append("run_fitter")
        del params
        fitted_gnm = types.SimpleNamespace(
            identity=types.SimpleNamespace(
                value=fake_np.asarray([[[[0.1, 0.2]]]], dtype="float32")
            ),
            expression=types.SimpleNamespace(
                value=fake_np.asarray([[[[0.3, 0.4]]]], dtype="float32")
            ),
            rotations=types.SimpleNamespace(
                value=fake_np.asarray([[[[[0.0, 0.0, 0.0]] * 4]]], dtype="float32")
            ),
            translation=types.SimpleNamespace(
                value=fake_np.asarray([[[[0.0, 0.0, 1.0]]]], dtype="float32")
            ),
        )
        return observations, types.SimpleNamespace(gnm=fitted_gnm)

    class _FakeVisualizer:
      def __init__(self, gnm_np, device=None) -> None:
        del gnm_np, device

      def visualize(self, observations, fitted_parameters):
        del observations, fitted_parameters
        frame = [[[10, 20, 30], [40, 50, 60]]]
        return fake_np.asarray([[[frame]]], dtype="uint8")

      def close(self) -> None:
        lifecycle.append("close_visualizer")

    # Build package stubs.
    gnm_pkg = types.ModuleType("gnm")
    shape_pkg = types.ModuleType("gnm.shape")
    shape_specs_mod = types.ModuleType("gnm.shape.gnm_shape_specs")
    shape_specs_mod.GNMRemoteSource = _RemoteSource
    gnm_numpy_mod = types.ModuleType("gnm.shape.gnm_numpy")
    gnm_numpy_mod.GNM = _FakeGNM
    gnm_numpy_mod.GNMMajorVersion = _MajorVersion
    gnm_numpy_mod.GNMVariant = _Variant
    gnm_jax_mod = types.ModuleType("gnm.shape.gnm_jax")
    gnm_jax_mod.GNM = types.SimpleNamespace(from_gnm=lambda m: m)

    pred_pkg = types.ModuleType("gnm.prediction")
    gnm_loader_mod = types.ModuleType("gnm.prediction.gnm_loader")
    gnm_loader_mod.load_gnm_from_remote = lambda cls, **kwargs: cls()

    fitter_pkg = types.ModuleType("gnm.prediction.fitter")
    loader_mod = types.ModuleType("gnm.prediction.fitter.sample_data_loader")
    fake_img = fake_np.asarray([[[10, 20, 30], [40, 50, 60]]], dtype="uint8")
    loader_mod.load_sample = lambda path: types.SimpleNamespace(
        scenario=_Scenario.SINGLE_PERSON_IMAGE,
        images=fake_img,
        image_processor="img_proc",
    )
    coll_mod = types.ModuleType("gnm.prediction.fitter.collection")
    coll_mod.Collection = lambda: {}
    params_mod = types.ModuleType("gnm.prediction.fitter.parameters")
    params_mod.FittingParameters = lambda: {}
    fof_mod = types.ModuleType("gnm.prediction.fitter.first_order_fitter")
    fof_mod.FirstOrderFitter = _FakeFitter
    fwd_mod = types.ModuleType("gnm.prediction.fitter.forward")
    fwd_mod.landmark_fitting_forward = lambda **kwargs: None
    sampling_mod = types.ModuleType("gnm.prediction.fitter.sampling")
    sampling_mod.ChunkSampler = type("ChunkSampler", (), {})

    losses_pkg = types.ModuleType("gnm.prediction.fitter.losses")
    face_losses_mod = types.ModuleType(
        "gnm.prediction.fitter.losses.face_losses"
    )
    face_losses_mod.build_face_loss = lambda **kwargs: ()

    procs_pkg = types.ModuleType("gnm.prediction.fitter.processors")
    box_mod = types.ModuleType("gnm.prediction.fitter.processors.box")
    box_mod.IndependentImageBoxProcessor = lambda **kwargs: "box"
    gmr_proc_mod = types.ModuleType("gnm.prediction.fitter.processors.gmr")
    gmr_proc_mod.GMRProcessor = lambda **kwargs: "gmr_proc"
    intr_mod = types.ModuleType("gnm.prediction.fitter.processors.intrinsics")
    intr_mod.IntrinsicsFromImageSizeProcessor = lambda: "intr"
    lw_mod = types.ModuleType("gnm.prediction.fitter.processors.landmark_weights")
    lw_mod.OutOfFrameWeightsProcessor = lambda: "lw"
    lm_proc_mod = types.ModuleType("gnm.prediction.fitter.processors.landmarks")
    lm_proc_mod.DenseLandmarksProcessor = lambda **kwargs: "lm_proc"
    pipe_mod = types.ModuleType("gnm.prediction.fitter.processors.pipeline")
    pipe_mod.ProcessorPipeline = _FakePipeline
    pnp_mod = types.ModuleType(
        "gnm.prediction.fitter.processors.pnp_initializer"
    )
    pnp_mod.GNMPnPInitializer = lambda **kwargs: "pnp"

    scen_pkg = types.ModuleType("gnm.prediction.fitter.scenarios")
    cb_mod = types.ModuleType(
        "gnm.prediction.fitter.scenarios.collection_builder"
    )
    cb_mod.CollectionBuilder = types.SimpleNamespace(
        from_scenario=lambda *a, **kw: types.SimpleNamespace(
            processors=("img", "seed1", "seed2")
        )
    )
    presets_mod = types.ModuleType("gnm.prediction.fitter.scenarios.presets")
    presets_mod.single_image_preset = lambda: (
        _FakeStage("full", 2000, "lr", "id"),
    )
    presets_mod.warmup_cosine_schedule = lambda n: f"lr_{n}"
    scen_mod = types.ModuleType("gnm.prediction.fitter.scenarios.scenario")
    scen_mod.Scenario = _Scenario

    fvis_pkg = types.ModuleType("gnm.prediction.fitter.visualization")
    gnm_mesh_mod = types.ModuleType(
        "gnm.prediction.fitter.visualization.gnm_mesh"
    )
    gnm_mesh_mod.RenderDevice = _RenderDevice
    gnm_mesh_mod.GNMMeshVisualizer = _FakeVisualizer

    models_pkg = types.ModuleType("gnm.prediction.models")
    catalog_mod = types.ModuleType("gnm.prediction.models.catalog")
    catalog_mod.LandmarkModelPreset = _LandmarkPreset
    catalog_mod.GMRModelPreset = _GMRPreset

    predictors_pkg = types.ModuleType("gnm.prediction.predictors")
    landmarks_mod = types.ModuleType("gnm.prediction.predictors.landmarks")
    landmarks_mod.LandmarkModel = _FakeLandmarkModel
    gmr_mod = types.ModuleType("gnm.prediction.predictors.gmr")
    gmr_mod.GMRModel = _FakeGMRModel
    backends_pkg = types.ModuleType("gnm.prediction.predictors.backends")
    tflite_mod = types.ModuleType("gnm.prediction.predictors.backends.tflite")
    tflite_mod.TFLiteOptions = _FakeTFLiteOptions
    det_pkg = types.ModuleType("gnm.prediction.predictors.detectors")
    iter_det_mod = types.ModuleType(
        "gnm.prediction.predictors.detectors.iterative_detector"
    )
    iter_det_mod.IterativeDetector = lambda model: model

    mi_mod = types.ModuleType("mitsuba")
    mi_mod.variants = lambda: ["llvm_ad_rgb"]
    mi_mod.set_variant = lambda v: None
    mi_mod.variant = lambda: "llvm_ad_rgb"

    stubs = {
        "numpy": fake_np,
        "mitsuba": mi_mod,
        "gnm": gnm_pkg,
        "gnm.shape": shape_pkg,
        "gnm.shape.gnm_shape_specs": shape_specs_mod,
        "gnm.shape.gnm_numpy": gnm_numpy_mod,
        "gnm.shape.gnm_jax": gnm_jax_mod,
        "gnm.prediction": pred_pkg,
        "gnm.prediction.gnm_loader": gnm_loader_mod,
        "gnm.prediction.fitter": fitter_pkg,
        "gnm.prediction.fitter.sample_data_loader": loader_mod,
        "gnm.prediction.fitter.collection": coll_mod,
        "gnm.prediction.fitter.parameters": params_mod,
        "gnm.prediction.fitter.first_order_fitter": fof_mod,
        "gnm.prediction.fitter.forward": fwd_mod,
        "gnm.prediction.fitter.sampling": sampling_mod,
        "gnm.prediction.fitter.losses": losses_pkg,
        "gnm.prediction.fitter.losses.face_losses": face_losses_mod,
        "gnm.prediction.fitter.processors": procs_pkg,
        "gnm.prediction.fitter.processors.box": box_mod,
        "gnm.prediction.fitter.processors.gmr": gmr_proc_mod,
        "gnm.prediction.fitter.processors.intrinsics": intr_mod,
        "gnm.prediction.fitter.processors.landmark_weights": lw_mod,
        "gnm.prediction.fitter.processors.landmarks": lm_proc_mod,
        "gnm.prediction.fitter.processors.pipeline": pipe_mod,
        "gnm.prediction.fitter.processors.pnp_initializer": pnp_mod,
        "gnm.prediction.fitter.scenarios": scen_pkg,
        "gnm.prediction.fitter.scenarios.collection_builder": cb_mod,
        "gnm.prediction.fitter.scenarios.presets": presets_mod,
        "gnm.prediction.fitter.scenarios.scenario": scen_mod,
        "gnm.prediction.fitter.visualization": fvis_pkg,
        "gnm.prediction.fitter.visualization.gnm_mesh": gnm_mesh_mod,
        "gnm.prediction.models": models_pkg,
        "gnm.prediction.models.catalog": catalog_mod,
        "gnm.prediction.predictors": predictors_pkg,
        "gnm.prediction.predictors.landmarks": landmarks_mod,
        "gnm.prediction.predictors.gmr": gmr_mod,
        "gnm.prediction.predictors.backends": backends_pkg,
        "gnm.prediction.predictors.backends.tflite": tflite_mod,
        "gnm.prediction.predictors.detectors": det_pkg,
        "gnm.prediction.predictors.detectors.iterative_detector": iter_det_mod,
    }
    gnm_pkg.shape = shape_pkg
    gnm_pkg.prediction = pred_pkg
    shape_pkg.gnm_shape_specs = shape_specs_mod
    shape_pkg.gnm_numpy = gnm_numpy_mod
    shape_pkg.gnm_jax = gnm_jax_mod
    pred_pkg.gnm_loader = gnm_loader_mod
    pred_pkg.fitter = fitter_pkg
    pred_pkg.models = models_pkg
    pred_pkg.predictors = predictors_pkg
    fitter_pkg.sample_data_loader = loader_mod
    fitter_pkg.collection = coll_mod
    fitter_pkg.parameters = params_mod
    fitter_pkg.first_order_fitter = fof_mod
    fitter_pkg.forward = fwd_mod
    fitter_pkg.sampling = sampling_mod
    fitter_pkg.losses = losses_pkg
    fitter_pkg.processors = procs_pkg
    fitter_pkg.scenarios = scen_pkg
    fitter_pkg.visualization = fvis_pkg
    losses_pkg.face_losses = face_losses_mod
    procs_pkg.box = box_mod
    procs_pkg.gmr = gmr_proc_mod
    procs_pkg.intrinsics = intr_mod
    procs_pkg.landmark_weights = lw_mod
    procs_pkg.landmarks = lm_proc_mod
    procs_pkg.pipeline = pipe_mod
    procs_pkg.pnp_initializer = pnp_mod
    scen_pkg.collection_builder = cb_mod
    scen_pkg.presets = presets_mod
    scen_pkg.scenario = scen_mod
    fvis_pkg.gnm_mesh = gnm_mesh_mod
    models_pkg.catalog = catalog_mod
    predictors_pkg.landmarks = landmarks_mod
    predictors_pkg.gmr = gmr_mod
    predictors_pkg.backends = backends_pkg
    predictors_pkg.detectors = det_pkg
    backends_pkg.tflite = tflite_mod
    det_pkg.iterative_detector = iter_det_mod

    with tempfile.TemporaryDirectory() as tmpdir:
      with (
          mock.patch.dict(sys.modules, stubs),
          mock.patch.object(
              colab_gnm,
              "_save_image_png",
              side_effect=lambda p, img: (Path(p).write_bytes(b"PNG"), Path(p))[1],
          ),
      ):
        summary = colab_gnm.run_predict_image(
            input_path="single_image/image_01.jpg",
            mode="fit",
            profile="balanced",
            steps=50,
            export_format="none",
            output_dir=tmpdir,
        )

      self.assertEqual(summary["mode"], "fit")
      self.assertEqual(summary["steps"], 50)
      # Both GLR backends (vit_large + edge_xxs) must close BEFORE GMR loads,
      # and GMR must close BEFORE JAX FirstOrderFitter runs.
      load_gmr_idx = lifecycle.index("load_gmr")
      close_gmr_idx = lifecycle.index("close_gmr")
      fitter_idx = lifecycle.index("run_fitter")
      self.assertLess(lifecycle.index("close_landmark_vit_large"), load_gmr_idx)
      self.assertLess(lifecycle.index("close_landmark_edge_xxs"), load_gmr_idx)
      self.assertLess(load_gmr_idx, close_gmr_idx)
      self.assertLess(close_gmr_idx, fitter_idx)
      self.assertIn("close_visualizer", lifecycle)


if __name__ == "__main__":
  unittest.main()

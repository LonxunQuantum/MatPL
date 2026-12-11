"""GPU text-model inference must grow neighbor buffers without dropping neighbors."""

import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def write_model(path, radial_capacity, angular_capacity):
    header = [
        "nep5_zbl 1 H", "zbl 0.75 1.5",
        f"cutoff 2.5 1.75 {radial_capacity} {angular_capacity}",
        "n_max 0 0", "basis_size 0 0", "l_max 4 2 1", "ANN 2 0",
    ]
    parameters = [0.05] * 14 + [0.1, 0.2, 1.0, 2.0, 0.0, 0.0, 0.8, 0.5] + [1.0] * 7
    path.write_text("\n".join(header + [str(x) for x in parameters]) + "\n")


def test_gpu_neighbor_growth_preserves_energy_force_and_virial(tmp_path):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires an allocated GPU")
    small = tmp_path / "small.nep.txt"
    ample = tmp_path / "ample.nep.txt"
    write_model(small, 4, 2)
    write_model(ample, 160, 100)
    repo = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ, CUDA_LAUNCH_BLOCKING="1")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (repo, env.get("PYTHONPATH"))))
    proc = subprocess.run(
        [sys.executable, __file__, str(small), str(ample)], env=env,
        text=True, capture_output=True, timeout=90,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]


def worker(small, ample):
    import torch

    extension = os.environ.get("MATPL_NEP_GPU_TEST_EXTENSION")
    if extension:
        spec = importlib.util.spec_from_file_location("nep_gpu", extension)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        backend = "hip" if torch.version.hip else "cuda"
        module = importlib.import_module(f"src.feature.NEP_GPU.build.{backend}.nep_gpu")
    growing, reference = module.NEP(), module.NEP()
    growing.init_from_file(small, False, 0)
    reference.init_from_file(ample, False, 0)
    grid = np.array(list(np.ndindex(4, 4, 4)), dtype=float)
    # Same atom count on the first three calls, then change it and reuse the calculator.
    for spacing, n_atoms in ((3.0, 64), (1.35, 64), (0.9, 64), (0.9, 32), (3.0, 64)):
        positions = grid[:n_atoms] * spacing
        positions[0] += [0.03, 0.05, 0.07]
        box = (np.eye(3) * (4 * spacing)).ravel().tolist()
        args = ([0] * n_atoms, box, positions.T.ravel())
        expected = reference.inference(*args)
        actual = growing.inference(*args)
        for got, want in zip(actual[:3], expected[:3]):
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, want, rtol=2e-6, atol=2e-6)


if __name__ == "__main__":
    worker(*sys.argv[1:])

"""Test the public MatPL test entry point with equivalent ASE-LMDB and extxyz inputs."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zlib

import numpy as np
import pytest

lmdb = pytest.importorskip("lmdb")
REPO = Path(os.environ.get("MATPL_TEST_REPO", Path(__file__).resolve().parents[1]))


@pytest.fixture
def test_inputs(tmp_path):
    model = tmp_path / "nep.txt"
    header = ["nep5 1 H", "cutoff 6.0 5.0 100 100", "n_max 4 4", "basis_size 8 8",
              "l_max 4 2 1", "ANN 30 0"]
    params = [0.05] * (35 * 30) + [0.1] * 30 + [0.2] * 30 + [0.0, 0.0] + [0.02] * 90 + [1.0] * 35
    model.write_text("\n".join(header + [str(x) for x in params]) + "\n")
    data = tmp_path / "shards"
    data.mkdir()
    xyz = tmp_path / "test.xyz"
    rows = []
    # Four frames ensure each GPU gets one; extra frames exercise ordered merging.
    for i in range(7):
        positions = [[0., 0., 0.], [1.1 + 0.1 * i, 0.1, 0.]]
        forces = [[0.2 + i, 0.5, -0.4], [-0.2 - i, -0.5, 0.4]]
        stress = np.array([1, 2, 3, 4, 5, 6]) * (i + 1) * 0.001
        cell = [[9., 0., 0.], [0.3, 8., 0.], [0., 0., 7.]]
        record = dict(numbers=[1, 1], positions=positions, forces=forces,
                      cell=cell, pbc=[True] * 3, energy=float(i - 5), stress=stress.tolist())
        rows.append(record)
        x, y, z, yz, xz, xy = -stress * 504
        virial = [x, xy, xz, xy, y, yz, xz, yz, z]
        with xyz.open("a") as out:
            out.write(f'2\nLattice="9 0 0 0.3 8 0 0 0 7" Properties=species:S:1:pos:R:3:force:R:3 '
                      f'pbc="T T T" energy={record["energy"]} virial="{" ".join(map(str, virial))}"\n')
            for pos, force in zip(positions, forces):
                out.write("H " + " ".join(map(str, pos + force)) + "\n")
    write_shard(data / "data000.aselmdb", rows[:3], deleted=True)
    write_shard(data / "data001.aselmdb", rows[3:])
    return model, data, xyz, rows


def write_shard(path, rows, deleted=False):
    env = lmdb.open(str(path), subdir=False, map_size=1 << 20)
    try:
        with env.begin(write=True) as txn:
            def put(key, value):
                txn.put(str(key).encode(), zlib.compress(json.dumps(value).encode()))

            for i, row in enumerate(rows, 1):
                put(i + int(deleted and i >= 2), row)
            put("nextid", len(rows) + 1 + int(deleted))
            if deleted:
                put("deleted_ids", [2])
    finally:
        env.close()


def run_cli(tmp_path, name, model, fmt, data, *, check=True, draw_diagonal=None):
    folder = tmp_path / name
    folder.mkdir()
    inputs = data if isinstance(data, list) else [data]
    config = dict(model_type="NEP", model_load_file=str(model), format=fmt, test_data=list(map(str, inputs)))
    if draw_diagonal is not None:
        config["draw_diagonal"] = draw_diagonal
    path = folder / "nep.json"
    path.write_text(json.dumps(config))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    proc = subprocess.run([sys.executable, str(REPO / "main.py"), "test", str(path)],
                          cwd=folder, env=env, capture_output=True, text=True, timeout=150)
    if check:
        assert proc.returncode == 0, proc.stdout + proc.stderr
    return folder / "test_result", proc


def test_aselmdb_matches_extxyz_in_order(tmp_path, test_inputs):
    model, data, xyz, _ = test_inputs
    actual, proc = run_cli(tmp_path, "lmdb", model, "lmdb", data)
    expected_gpus = os.environ.get("MATPL_TEST_EXPECT_GPUS")
    if expected_gpus:
        assert f"The GPUs: {expected_gpus}" in proc.stdout
    expected, _ = run_cli(tmp_path, "xyz", model, "extxyz", xyz)
    np.testing.assert_array_equal(np.loadtxt(actual / "dft_total_energy.txt"), np.arange(-5, 2))
    for field in ("dft_total_energy", "inference_total_energy", "dft_force", "inference_force",
                  "dft_virial", "inference_virial"):
        np.testing.assert_allclose(np.loadtxt(actual / (field + ".txt")),
                                   np.loadtxt(expected / (field + ".txt")), atol=1e-7, rtol=1e-7)

    def metrics(folder):
        return re.findall(r'Average RMSE of [^:]+: (\S+) R2: (\S+)',
                          (folder / "inference_summary.txt").read_text())

    assert len(metrics(actual)) == len(metrics(expected)) == 3
    np.testing.assert_allclose(np.asarray(metrics(actual), dtype=float),
                               np.asarray(metrics(expected), dtype=float), atol=1e-8)
    from PIL import Image

    for name in ("Energy.png", "Force.png", "Virial.png"):
        with Image.open(actual / name) as lmdb_plot, Image.open(expected / name) as xyz_plot:
            np.testing.assert_array_equal(np.asarray(lmdb_plot), np.asarray(xyz_plot), err_msg=name)


def test_missing_stress_is_excluded_from_statistics(tmp_path, test_inputs):
    model, _, _, rows = test_inputs
    data = tmp_path / "no_stress.aselmdb"
    write_shard(data, [{k: v for k, v in row.items() if k != "stress"} for row in rows[:1]])
    folder, _ = run_cli(tmp_path, "missing", model, "lmdb", data)
    assert np.loadtxt(folder / "dft_total_energy.txt") == -5
    assert np.all(np.loadtxt(folder / "dft_virial.txt") == -1e6)
    assert not (folder / "Virial.png").exists()


def test_invalid_row_reports_shard_and_frame(tmp_path, test_inputs):
    model, _, _, rows = test_inputs
    data = tmp_path / "invalid.aselmdb"
    write_shard(data, [dict(rows[0], forces=[])])
    folder, proc = run_cli(tmp_path, "bad", model, "lmdb", data, check=False)
    assert proc.returncode != 0
    assert "invalid.aselmdb: frame key 1" in proc.stderr
    assert "forces" in proc.stderr
    assert not (folder / "inference_summary.txt").exists()


def test_explicit_shard_list_keeps_input_order(tmp_path, test_inputs):
    model, directory, _, _ = test_inputs
    data = [directory / "data001.aselmdb", directory / "data000.aselmdb"]
    folder, _ = run_cli(tmp_path, "reordered", model, "lmdb", data)
    np.testing.assert_array_equal(np.loadtxt(folder / "dft_total_energy.txt"), [-2, -1, 0, 1, -5, -4, -3])


@pytest.mark.parametrize("fmt", ["lmdb", "extxyz"])
def test_draw_diagonal_disabled(tmp_path, test_inputs, fmt):
    model, data, xyz, _ = test_inputs
    output, _ = run_cli(tmp_path, fmt, model, fmt, data if fmt == "lmdb" else xyz,
                        draw_diagonal=False)
    assert not list(output.glob("*.png"))
    assert (output / "inference_force.txt").stat().st_size
    assert "Average RMSE of Force" in (output / "inference_summary.txt").read_text()

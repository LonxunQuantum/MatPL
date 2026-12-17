"""NEP prepare / train cache contract, independent of distributed hardware."""
import json
import zlib

import numpy as np
import pytest

lmdb = pytest.importorskip("lmdb")

from src.user.input_param import InputParam
from src.user.nep_prepare import check_training_cache, prepare_cli


def _config(tmp_path, batch):
    for name, count in (("train", 2), ("valid", 3)):
        with lmdb.open(str(tmp_path / (name + ".aselmdb")), subdir=False) as env:
            with env.begin(write=True) as txn:
                txn.put(b"nextid", zlib.compress(b"2"))
                row = json.dumps({"numbers": [1] * count}).encode()
                txn.put(b"1", zlib.compress(row))
    data = dict(model_type="NEP", atom_type=[1], format="lmdb", workers=2,
                train_data=["train.aselmdb"], valid_data=["valid.aselmdb"],
                optimizer={"optimizer": "ADAM", "batch_size": batch})
    (tmp_path / "custom.json").write_text(json.dumps(data))
    return InputParam(data, "TRAIN")


def test_prepare_repair_and_reuse(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    params = _config(tmp_path, "mix:512")
    cache = tmp_path / ".matpl_lmdb_cache"
    with pytest.raises(SystemExit, match="MatPL prepare custom.json"):
        check_training_cache(params, "custom.json")
    assert not cache.exists()
    prepare_cli(["custom.json"])
    files = list(cache.glob("*.natoms.i32"))
    assert sorted(np.fromfile(p, dtype=np.int32).item() for p in files) == [2, 3]
    original = {p: p.stat().st_mtime_ns for p in files}
    check_training_cache(params, "custom.json")
    prepare_cli(["custom.json"])
    assert original == {p: p.stat().st_mtime_ns for p in files}
    files[0].write_bytes(b"")
    with pytest.raises(SystemExit, match="MatPL prepare"):
        check_training_cache(params, "custom.json")
    assert files[0].stat().st_size == 0
    prepare_cli(["custom.json"])
    check_training_cache(params, "custom.json")
    assert files[0].stat().st_size == 4
    assert files[1].stat().st_mtime_ns == original[files[1]]


def test_fixed_batches_skip_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    params = _config(tmp_path, 32)
    check_training_cache(params, "custom.json")
    prepare_cli(["custom.json"])
    assert not (tmp_path / ".matpl_lmdb_cache").exists()


@pytest.mark.parametrize("affinity,allocation,expected", [
    (8, "3", 3), (2, "8", 2), (4, None, 4), (5, "invalid", 5),
])
def test_available_cpus(monkeypatch, affinity, allocation, expected):
    from src.user import nep_prepare
    monkeypatch.setattr(nep_prepare.os, "sched_getaffinity", lambda pid: set(range(affinity)))
    if allocation is None:
        monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    else:
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", allocation)
    assert nep_prepare._available_cpus() == expected


def test_cpu_count_fallback(monkeypatch):
    from src.user import nep_prepare
    monkeypatch.delattr(nep_prepare.os, "sched_getaffinity", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.setattr(nep_prepare.os, "cpu_count", lambda: None)
    assert nep_prepare._available_cpus() == 1


def test_prepare_ignores_loader_workers(tmp_path, monkeypatch, capsys):
    from src.user import nep_prepare
    monkeypatch.chdir(tmp_path)
    params = _config(tmp_path, "mix:512")
    params.workers = 1
    monkeypatch.setattr(nep_prepare, "_available_cpus", lambda: 8)
    nep_prepare.prepare_cache(params)
    assert "using 2 build processes" in capsys.readouterr().out
    assert params.workers == 1

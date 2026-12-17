"""CPU-only cache preparation and read-only preflight for NEP mix batches."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import shlex
import time

from src.pre_data.nep_lmdb_dataset import (
    LmdbNatomsCache, NepLmdbDataset, parse_lmdb_batch_size,
)
from src.utils.nep_model_type import is_nep_model_type


def _cache(params):
    paths = params.file_paths
    if not paths.train_data_path:
        raise ValueError("NEP LMDB training requires train_data")
    dataset = NepLmdbDataset(
        paths.train_data_path + paths.valid_data_path, params.atom_type,
        *params.nep_param.cutoff, strict_shards=True,
        nonperiodic_vacuum_padding=params.nonperiodic_vacuum_padding,
    )
    return LmdbNatomsCache(dataset, Path(paths.json_dir) / ".matpl_lmdb_cache")


def _pending(cache):
    missing, invalid = cache.pending_shards()
    total = len(cache.dataset.shards)
    print(f"[LMDB] {total} shards, {len(cache.dataset):,} frames: "
          f"{total - len(missing) - len(invalid)} valid, "
          f"{len(missing)} missing, {len(invalid)} invalid", flush=True)
    return missing + invalid


def check_training_cache(params, config_name):
    if parse_lmdb_batch_size(params.optimizer_param.batch_size)[0] == "frames":
        return
    cache = _cache(params)
    with closing(cache.dataset):
        pending = _pending(cache)
        if pending:
            raise SystemExit(
                f"LMDB atom-count cache incomplete (first shard: {pending[0].path}). "
                f"Run MatPL prepare {shlex.quote(config_name)} before training."
            )


def _init_worker(cache):
    global _worker_cache
    _worker_cache = cache


def _build(shard):
    started = time.monotonic()
    print(f"[LMDB] Building {shard.path} ({len(shard):,} frames)", flush=True)
    _worker_cache._build_shard(shard)
    return shard.path, time.monotonic() - started


def _available_cpus():
    """Respect both process affinity and the per-task Slurm allocation."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    try:
        allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    except ValueError:
        allocated = 0
    if allocated > 0:
        cpus = min(cpus, allocated)
    return max(1, cpus)


def prepare_cache(params):
    cache = _cache(params)
    cache.cache_dir.mkdir(parents=True, exist_ok=True)
    with closing(cache.dataset), closing(cache), (cache.cache_dir / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pending = _pending(cache)
        if pending:
            pending.sort(key=lambda shard: Path(shard.path).stat().st_size, reverse=True)
            cpus = _available_cpus()
            workers = min(cpus, len(pending))
            print(f"[LMDB] {cpus} available CPUs, {len(pending)} pending shards, "
                  f"using {workers} build processes", flush=True)
            with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cache,)) as pool:
                futures = [pool.submit(_build, shard) for shard in pending]
                for i, future in enumerate(as_completed(futures), 1):
                    path, seconds = future.result()
                    print(f"[LMDB] {i}/{len(pending)} ready: {path} ({seconds:.1f}s)", flush=True)
        cache.load()
        print("[LMDB] All atom-count caches verified.", flush=True)


def prepare_cli(argv):
    from src.user.input_param import InputParam

    parser = argparse.ArgumentParser(prog="MatPL prepare")
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    config = args.config.absolute()
    os.chdir(config.parent)
    data = json.loads(config.read_text(encoding="utf-8"))
    if not is_nep_model_type(data.get("model_type")) or str(data.get("format")).lower() != "lmdb":
        parser.error("prepare requires a NEP model and format lmdb")
    params = InputParam(data, "TRAIN")
    if parse_lmdb_batch_size(params.optimizer_param.batch_size)[0] == "frames":
        print("[LMDB] Fixed frame batches do not require atom-count caches.")
        return
    prepare_cache(params)

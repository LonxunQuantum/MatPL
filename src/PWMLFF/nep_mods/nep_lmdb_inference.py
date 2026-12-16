"""Stream ASE-LMDB frames through the native NEP text-model test interface."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
import multiprocessing as mp
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import torch

from src.PWMLFF.nep_network import _calculate_nep_image_result, _init_nep_txt_calculator
from src.aux.inference_plot import inference_plot
from src.pre_data.nep_lmdb_dataset import NepLmdbDataset, _ase_array


VIRIAL_COMPONENTS = [0, 1, 2, 4, 5, 8]
VIRIAL_HEADER = "xx xy xz yy yz zz"
BEC_HEADER = "xx xy xz yx yy yz zx zy zz"


def _image_from_frame(dataset, frame):
    numbers = dataset.atomic_numbers(frame)
    natoms = int(numbers.size)
    positions, cell, virial = dataset.read_geometry(frame, natoms)
    forces = dataset._finite_array(frame, "forces", (natoms, 3))
    energy = dataset._finite_array(frame, "energy")
    if energy.size != 1:
        raise ValueError("energy must be a scalar")
    ei = next((dataset._finite_array(frame, key, (natoms,))
               for key in ("atomic_energy", "atomic_energies", "energies") if key in frame), None)
    metadata = frame.get("data")
    if not isinstance(metadata, dict):
        metadata = {}
    charge = frame.get("charges", frame.get("charge", metadata.get("charges", metadata.get("charge"))))
    if charge is not None:
        charge = _ase_array(charge, float).reshape(-1)
        if charge.size not in (1, natoms) or not np.isfinite(charge).all():
            raise ValueError("charge must be a finite scalar or a per-atom array")
    total_charge = frame.get("total_charge", metadata.get("total_charge"))
    if total_charge is None:
        total_charge = float(charge.sum()) if charge is not None else 0.0
    else:
        total_charge = _ase_array(total_charge, float).reshape(-1)
        if total_charge.size != 1 or not np.isfinite(total_charge[0]):
            raise ValueError("total_charge must be a finite scalar")
        total_charge = float(total_charge[0])
        if charge is None:
            charge = np.array([total_charge])
    bec = frame.get("bec", metadata.get("bec"))
    if bec is not None:
        bec = _ase_array(bec, float).reshape(natoms, 9)
        if not np.isfinite(bec).all():
            raise ValueError("bec contains non-finite values")
    return SimpleNamespace(
        atom_nums=natoms, atom_types_image=numbers, atom_type=np.unique(numbers),
        cartesian=True, position=positions, lattice=cell, Ep=float(energy.item()),
        force=forces, virial=virial, atomic_energy=ei if ei is not None else np.full(natoms, np.nan),
        charge=charge, total_charge=total_charge, bec=bec,
    )


def _calculate_block(dataset, calculator, kspace_method, start, stop):
    result = []
    for index in range(start, stop):
        frame, context = dataset.read_frame(index)
        try:
            image = _image_from_frame(dataset, frame)
            row = _calculate_nep_image_result(index, image, dataset.atom_types, calculator, kspace_method)
            for key in ("ei_predict", "force_predict", "virial_predict", "charge_predict", "bec_predict"):
                if not np.isfinite(row[key]).all():
                    raise ValueError(f"non-finite {key}")
            if image.charge is None:
                row["charge_label"] = np.nan
            result.append(row)
        except Exception as exc:
            raise ValueError(f"{context}: {exc}") from exc
    return result


def _init_worker(dataset, model, device, gpu_id, kspace_method):
    global _worker_state
    if device == "cpu":
        torch.set_num_threads(1)
    calculator = _init_nep_txt_calculator(model, device, gpu_id, int(gpu_id == 0))
    _worker_state = dataset, calculator, kspace_method


def _worker_block(start, stop):
    return _calculate_block(*_worker_state, start, stop)


def _inference_blocks(dataset, model, device, workers, kspace_method):
    count = len(dataset)
    block_size = min(64, (count + workers - 1) // workers)
    blocks = iter((start, min(start + block_size, count)) for start in range(0, count, block_size))
    if workers == 1:
        calculator = _init_nep_txt_calculator(model, device, 0, 1)
        for start, stop in blocks:
            yield _calculate_block(dataset, calculator, kspace_method, start, stop)
        return

    # One persistent executor per device makes device ownership explicit. Only
    # frame ranges cross into workers, and at most two blocks per worker wait for writing.
    with ExitStack() as stack:
        context = mp.get_context("spawn")
        pools = [stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=context, initializer=_init_worker,
            initargs=(dataset, model, device, worker, kspace_method),
        )) for worker in range(workers)]
        pending = deque()

        def submit(pool):
            block = next(blocks, None)
            if block is not None:
                pending.append((pool, pool.submit(_worker_block, *block)))

        for _ in range(2):
            for pool in pools:
                submit(pool)
        while pending:
            pool, future = pending.popleft()
            rows = future.result()
            submit(pool)
            yield rows


class _Metrics:
    """Accumulate exact squared errors and variance."""

    def __init__(self):
        self.count = 0
        self.mean = self.m2 = self.sse = 0.0

    def add(self, reference, predicted):
        x = np.asarray(reference, dtype=float).ravel()
        y = np.asarray(predicted, dtype=float).ravel()
        if not x.size:
            return
        n = x.size
        mean = x.mean()
        delta = mean - self.mean
        combined = self.count + n
        self.m2 += float(np.square(x - mean).sum()) + delta * delta * self.count * n / combined
        self.mean += delta * n / combined
        self.count = combined
        self.sse += float(np.square(x - y).sum())

    def result(self):
        if not self.count:
            return None
        if self.count < 2:
            r2 = 0.0
        elif self.m2 == 0:
            r2 = float(self.sse == 0)
        else:
            r2 = 1.0 - self.sse / self.m2
        return float(np.sqrt(self.sse / self.count)), r2


def _write_results(output, blocks, total):
    labels = {
        "Energy": "Etot per atom", "Force": "Force", "Virial": "Virial per atom",
        "Charge": "Charge", "BEC": "BEC",
    }
    metrics = {name: _Metrics() for name in labels}
    handles = {}
    charge_error_sum = 0.0
    charge_error_count = 0
    written = 0
    with ExitStack() as stack:
        def save(name, values, width=1, header=None, fmt="%.17g"):
            if name not in handles:
                handles[name] = stack.enter_context((output / (name + ".txt")).open("w"))
                if header:
                    handles[name].write("# " + header + "\n")
            np.savetxt(handles[name], np.asarray(values).reshape(-1, width), fmt=fmt)

        def pair(name, references, predictions, width=1, header=None):
            save("dft_" + name, references, width, header)
            save("inference_" + name, predictions, width, header)

        for rows in blocks:
            counts = np.array([len(row["ei_predict"]) for row in rows])
            energies = np.array([[row["etot_label"], row["etot_predict"]] for row in rows])
            forces = [np.concatenate([row[key] for row in rows]) for key in ("force_label", "force_predict")]
            virials = [np.array([row[key][VIRIAL_COMPONENTS] for row in rows])
                       for key in ("virial_label", "virial_predict")]
            valid_virial = (virials[0] > -1e6).all(axis=1)
            save("image_atom_nums", counts, fmt="%d")
            pair("total_energy", *energies.T)
            pair("force", *forces, width=3)
            pair("virial", *virials, width=6, header=VIRIAL_HEADER)
            pair("atomic_energy", *[np.concatenate([row[key] for row in rows])
                                    for key in ("ei_label", "ei_predict")])
            metrics["Energy"].add(*(energies / counts[:, None]).T)
            metrics["Force"].add(*forces)
            metrics["Virial"].add(*(v[valid_virial] / counts[valid_virial, None] for v in virials))
            for row in rows:
                if row["charge_predict"].size:
                    label = np.asarray(row["charge_label"]).reshape(-1)
                    prediction = row["charge_predict"]
                    if label.size == 1 and prediction.size != 1:
                        prediction = np.array([prediction.sum()])
                    save("dft_charge", label, width=label.size)
                    save("inference_charge", row["charge_predict"], width=row["charge_predict"].size)
                    if np.isfinite(label).all():
                        metrics["Charge"].add(label, prediction)
                        charge_error_sum += row["charge_rmse"]
                        charge_error_count += 1
                if row["bec_predict"].size:
                    label, prediction = row["bec_label"], row["bec_predict"]
                    pair("bec", label, prediction, width=9, header=BEC_HEADER)
                    valid = (label > -1e6).all(axis=1)
                    metrics["BEC"].add(label[valid], prediction[valid])
            written += len(rows)
            if written % 10000 < len(rows) or written == total:
                print(f"ASE-LMDB test: {written}/{total} frames", flush=True)

    summary = [f"For {written} images: \n"]
    for name, metric in metrics.items():
        result = metric.result()
        if result is None:
            if name == "Virial":
                summary.append("Average RMSE of Virial per atom: N/A (no reference stress)\n")
            continue
        rmse, r2 = result
        if name == "Charge" and charge_error_count:
            rmse = charge_error_sum / charge_error_count
        summary.append(f"Average RMSE of {labels[name]}: {rmse} R2: {r2}\n")
    return "".join(summary)


def run_lmdb_nep_test(params, model, device, kspace_method, test_data):
    started = time.monotonic()
    paths = params.file_paths
    reader = NepLmdbDataset(
        test_data if isinstance(test_data, list) else [test_data],
        params.atom_type, *params.nep_param.cutoff, strict_shards=True,
        nonperiodic_vacuum_padding=params.nonperiodic_vacuum_padding, preserve_input_order=True,
    )
    if len(reader) == 0:
        raise ValueError("No images found for NEP ASE-LMDB test")
    workers = torch.cuda.device_count() if device == "cuda" else max(1, params.workers)
    workers = min(workers, len(reader))
    print(f"The {'GPUs' if device == 'cuda' else 'CPUs'}: {workers}")
    output = Path(paths.test_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix=".nep-lmdb-test-", dir=output.parent) as directory:
            working = Path(directory)
            with closing(_inference_blocks(reader, model, device, workers, kspace_method)) as blocks:
                summary = _write_results(working, blocks, len(reader))
            summary += f"\nMore details can be found under the file directory:\n{output.resolve()}\n"
            (working / "inference_summary.txt").write_text(summary, encoding="utf-8")
            if params.draw_diagonal:
                inference_plot(working)
            output.mkdir(exist_ok=True)
            for path in working.iterdir():
                os.replace(path, output / path.name)
    finally:
        reader.close()
    print(summary)
    print(f"The test work finished, cost time {time.monotonic() - started} s")

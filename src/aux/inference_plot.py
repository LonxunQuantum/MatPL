import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import os
from sklearn.metrics import r2_score


_DIAGONAL_STYLE = {
    "Charge": ("e", "%.3f e", 1, 18),
    "BEC": ("e", "%.3f e", 1, 18),
}


def _plot_nep_diagonal(data_dir, name, reference, prediction, rmse, r2):
    unit = "eV/Å" if name == "Force" else "eV/atom"
    scale = 1 if name == "Force" else 1000
    error_unit = unit if scale == 1 else "m" + unit
    x, y = reference.ravel(), prediction.ravel()
    bounds = (min(x.min(), y.min()), max(x.max(), y.max()))

    # Keep the tail in an explicit overflow bin. All components contribute.
    width = (rmse or 1e-3) / 14
    edges = np.arange(15) * width
    counts = np.zeros(15, dtype=np.int64)
    for start in range(0, x.size, 1000000):
        block = slice(start, start + 1000000)
        errors = np.abs(y[block] - x[block])
        counts += np.histogram(errors, bins=np.append(edges, np.inf))[0]

    fig, ax = plt.subplots(figsize=(6.6, 5))
    try:
        fig.subplots_adjust(left=.17, bottom=.16, right=.98, top=.98)
        ax.plot(x, y, "o", ms=3, mew=.7, alpha=.22, color="C0")
        ax.plot(bounds, bounds, "--", lw=2, color="C1")
        ax.set_xlabel(f"DFT {name} ({unit})", fontsize=18, weight="bold")
        ax.set_ylabel(f"MLFF {name} ({unit})", fontsize=18, weight="bold")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(labelsize=14)
        for spine in ax.spines.values():
            spine.set_linewidth(1.8)
        ax.text(.5, .975, f"RMSE = {rmse * 1000:.1f} m{unit}\nR² = {r2:.3f}",
                transform=ax.transAxes, ha="center", va="top", weight="bold", fontsize=18)
        inset = ax.inset_axes([.60, .15, .30, .30])
        inset.bar(edges * scale, counts / x.size, width=width * scale,
                  align="edge", color="C0", linewidth=0)
        inset.set_xlim(0, 15 * width * scale)
        ticks = edges[[0, 7, 14]] * scale
        inset.set_xticks(ticks)
        inset.set_xticklabels(["0", f"{ticks[1]:.3g}", f"≥{ticks[2]:.3g}"])
        inset.yaxis.set_major_locator(MaxNLocator(nbins=3))
        inset.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        inset.set_title("Error Distribution", fontsize=11, weight="bold")
        inset.set_xlabel(f"Error ({error_unit})", fontsize=11, weight="bold")
        inset.tick_params(labelsize=9)
        for panel in (ax, inset):
            for label in panel.get_xticklabels() + panel.get_yticklabels():
                label.set_fontweight("bold")
        fig.savefig(os.path.join(data_dir, f"{name}.png"), dpi=360)
    finally:
        plt.close(fig)


def plot_inference_diagonal(data_dir, name, reference, prediction, rmse, r2, bounds=None):
    """Draw a MatPL test figure with supplied scatter points and full-data metrics."""
    if name in ("Energy", "Force", "Virial"):
        return _plot_nep_diagonal(data_dir, name, reference, prediction, rmse, r2)
    unit, rmse_format, rmse_scale, r2_size = _DIAGONAL_STYLE[name]
    if bounds is None:
        bounds = (min(reference.min(), prediction.min()), max(reference.max(), prediction.max()))
    plt.figure()
    plt.plot(reference, prediction, "o", markersize=3, c="C0")
    plt.plot(bounds, bounds, "--", lw=1.2, c="C1")
    ax = plt.gca()
    plt.text(.4, .125, r"R$^2$ = %.3f" % r2, fontsize=r2_size, transform=ax.transAxes)
    plt.text(.14, .03, f"RMSE of {name} is " + rmse_format % (rmse * rmse_scale),
             fontsize=18, transform=ax.transAxes)
    plt.xticks(size=16)
    plt.yticks(size=16)
    plt.xlabel(f"DFT {name} ({unit})", size=20)
    plt.ylabel(f"MLFF {name} ({unit})", size=20)
    plt.tight_layout()
    plt.savefig(os.path.join(data_dir, f"{name}.png"), dpi=360)
    plt.close()


def _safe_r2(y_true, y_pred):
    if len(y_true) < 2:
        return 0.0
    return r2_score(y_true, y_pred)

def _load_flat_values(file_path):
    values = []
    with open(file_path, "r") as rf:
        for line in rf:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values.extend(float(_) for _ in line.split())
    return np.array(values)

def inference_plot(data_dir:str, return_extra=False, draw_diagonal=True):
    num_atom = np.loadtxt(os.path.join(data_dir, "image_atom_nums.txt"), ndmin=1)
    dft_E   = np.loadtxt(os.path.join(data_dir, "dft_total_energy.txt")) / num_atom
    MLFF_E  = np.loadtxt(os.path.join(data_dir, "inference_total_energy.txt")) / num_atom
    rmse_E = np.sqrt(np.square(dft_E - MLFF_E).mean())

    dft_F   = np.loadtxt(os.path.join(data_dir, "dft_force.txt")).ravel()
    MLFF_F  = np.loadtxt(os.path.join(data_dir, "inference_force.txt")).ravel()
    rmse_F = np.sqrt(np.square(dft_F - MLFF_F).mean())

    if os.path.exists(os.path.join(data_dir, "dft_virial.txt")):
        _dft_V  = np.loadtxt(os.path.join(data_dir, "dft_virial.txt"), ndmin=2)
        _MLFF_V = np.loadtxt(os.path.join(data_dir, "inference_virial.txt"), ndmin=2)

        filtered_indices = (_dft_V > -1e6).all(axis=1)
        dft_V = _dft_V[filtered_indices,:]
        MLFF_V= _MLFF_V[filtered_indices,:]

        if len(dft_V) > 0:
            atom_idx = np.repeat(num_atom, 6).reshape(num_atom.shape[0], 6)[filtered_indices, :]
            dft_V = dft_V/atom_idx
            MLFF_V = MLFF_V/atom_idx
            rmse_V = np.sqrt(np.square(dft_V - MLFF_V).mean())
        else:
            rmse_V = None
            dft_V = []
    else:
        rmse_V = None
        dft_V = []
    e_r2 = _safe_r2(dft_E.flatten(), MLFF_E.flatten())
    if draw_diagonal:
        plot_inference_diagonal(data_dir, "Energy", dft_E.flatten(), MLFF_E.flatten(), rmse_E, e_r2)

    f_r2 = _safe_r2(dft_F, MLFF_F)
    if draw_diagonal:
        plot_inference_diagonal(data_dir, "Force", dft_F, MLFF_F, rmse_F, f_r2)

    if rmse_V is not None and len(dft_V) > 0 :
        v_r2 = _safe_r2(dft_V.flatten(), MLFF_V.flatten())
        if draw_diagonal:
            plot_inference_diagonal(data_dir, "Virial", dft_V, MLFF_V, rmse_V, v_r2)
    else:
        v_r2 = 0.000
        rmse_V = 0.000

    rmse_charge = None
    charge_r2 = None
    charge_dft_path = os.path.join(data_dir, "dft_charge.txt")
    charge_pred_path = os.path.join(data_dir, "inference_charge.txt")
    if os.path.exists(charge_dft_path) and os.path.exists(charge_pred_path):
        dft_charge = _load_flat_values(charge_dft_path)
        MLFF_charge = _load_flat_values(charge_pred_path)
        if len(dft_charge) > 0 and len(dft_charge) == len(MLFF_charge):
            charge_mask = np.isfinite(dft_charge) & np.isfinite(MLFF_charge)
            dft_charge = dft_charge[charge_mask]
            MLFF_charge = MLFF_charge[charge_mask]
        if len(dft_charge) > 0 and len(dft_charge) == len(MLFF_charge):
            rmse_charge = np.sqrt(np.square(dft_charge - MLFF_charge).mean())
            charge_r2 = _safe_r2(dft_charge, MLFF_charge)
            if draw_diagonal:
                plot_inference_diagonal(data_dir, "Charge", dft_charge, MLFF_charge, rmse_charge, charge_r2)

    rmse_bec = None
    bec_r2 = None
    bec_dft_path = os.path.join(data_dir, "dft_bec.txt")
    bec_pred_path = os.path.join(data_dir, "inference_bec.txt")
    if os.path.exists(bec_dft_path) and os.path.exists(bec_pred_path):
        _dft_bec = np.loadtxt(bec_dft_path)
        _MLFF_bec = np.loadtxt(bec_pred_path)
        _dft_bec = np.atleast_2d(_dft_bec)
        _MLFF_bec = np.atleast_2d(_MLFF_bec)
        filtered_indices = (_dft_bec > -1e6).all(axis=1)
        dft_bec = _dft_bec[filtered_indices, :].flatten()
        MLFF_bec = _MLFF_bec[filtered_indices, :].flatten()
        if len(dft_bec) > 0 and len(dft_bec) == len(MLFF_bec):
            rmse_bec = np.sqrt(np.square(dft_bec - MLFF_bec).mean())
            bec_r2 = _safe_r2(dft_bec, MLFF_bec)
            if draw_diagonal:
                plot_inference_diagonal(data_dir, "BEC", dft_bec, MLFF_bec, rmse_bec, bec_r2)

    if return_extra:
        return rmse_E, rmse_F, rmse_V, e_r2, f_r2, v_r2, rmse_charge, charge_r2, rmse_bec, bec_r2
    return rmse_E, rmse_F, rmse_V, e_r2, f_r2, v_r2

if __name__=="__main__":
    inference_plot("/data/home/wuxingxing/datas/pwmat_mlff_workdir/fec/std/test/test_result")

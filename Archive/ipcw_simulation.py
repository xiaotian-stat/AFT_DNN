# ============================================================
# ipcw_simulation.py
# Monte-Carlo comparison of the DNN and Bernstein-sieve partially linear
# AFT models, IPCW approach (paper Section 2, Eq. 5) -- built on
# aft_common.py / aft_ipcw.py. Mirrors bj_simulation.py's structure and
# output format exactly, so results are directly comparable across methods.
#
# Produces: ipcw_cindex_boxplot.png / ipcw_re_boxplot.png,
#           ipcw_summary_table.csv, deepIPCW_results.csv / bernIPCW_results.csv
#
# Requires: numpy, scipy, pandas, matplotlib, torch
# ============================================================
import time
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from aft_common import (data_gen, split_data, para_set, compute_metrics, bernstein_basis,
                         BETA_TRUE, LINEAR_DIM, NONLINEAR_DIM, SIGMA, TRAIN_FRAC, VALID_FRAC,
                         rate_centered_degree_grid)
from aft_ipcw import fit_dnn_ipcw_tuned, fit_bernstein_ipcw_tuned

import torch

COLS = ["Bias", "MeanAbsBias", "Bias_support", "RMSE", "TPR", "FPR", "C_index", "RE_nonpar",
        "Cens_rate", "Lambda_best", "Degree_best"]


def run_comparison(index=3, sim_no=200, seed=2025, criterion="BIC",
                    lambda_seq=None, degree_grid=None,
                    dnn_search_outer_iter=2, dnn_search_epochs=20,
                    dnn_final_outer_iter=5, dnn_final_epochs=100,
                    warm_start_deep=True, device="cpu", verbose=True,
                    deep_csv_path=None, bern_csv_path=None, save_every=1):
    """
    degree_grid : list or None, default None
        If None, defaults to rate_centered_degree_grid(n, NONLINEAR_DIM) --
        a small grid centered on the theory rate m ~ n^(1/(3r)) (see
        aft_common.rate_based_bernstein_degree for the reasoning), computed
        once n is known below. Otherwise the Bernstein polynomial degree m
        is selected jointly with lambda
        via `criterion`, over this grid -- see
        aft_common.select_bernstein_degree_and_lambda. WARNING: the
        tensor-product Bernstein basis has (m+1)^r columns (r =
        NONLINEAR_DIM); this grows combinatorially fast, so keep the grid
        modest unless n is large -- e.g. at r=5, m=4 alone costs tens of
        seconds per replicate. Pass a single-element list, e.g. [3], to
        hold the degree fixed.

    deep_csv_path / bern_csv_path : str or None, default None
        If given, the per-replicate results accumulated SO FAR are written
        to these paths every `save_every` completed replicates (and once
        more at the very end). This is a checkpoint, not a separate
        summary -- for a long run (e.g. sim_no=500) it means a crash, a
        killed process, or a manual Ctrl+C never loses completed
        replicates: whatever finished is already on disk, continuously
        overwritten in place as more replicates complete. Ctrl+C is caught
        below so the function still returns (deep_df, bern_df) with
        whatever completed rather than dying with a traceback.
    """
    if lambda_seq is None:
        lambda_seq = np.linspace(0.05, 2.0, 15)

    cfg = para_set(index)
    g, n, rate = cfg["g"], cfg["n"], cfg["rate"]

    if degree_grid is None:
        degree_grid = rate_centered_degree_grid(n, NONLINEAR_DIM)   # theory-rate-centered, scales with n

    deep_res = np.full((sim_no, len(COLS)), np.nan)
    bern_res = np.full((sim_no, len(COLS)), np.nan)
    rng = np.random.default_rng(seed)

    def _checkpoint():
        if deep_csv_path:
            pd.DataFrame(deep_res, columns=COLS).to_csv(deep_csv_path, index=False)
        if bern_csv_path:
            pd.DataFrame(bern_res, columns=COLS).to_csv(bern_csv_path, index=False)

    it = -1
    try:
        for it in range(sim_no):
            t0 = time.time()
            if verbose:
                print(f"\n== [IPCW] Scenario {index} | Iteration {it + 1}/{sim_no} ==")
            try:
                ds = data_gen(n=n, p=LINEAR_DIM, d=NONLINEAR_DIM, beta=BETA_TRUE, g=g,
                              sig=SIGMA, rate=rate, rng=rng)
                sp = split_data(ds["X"], ds["Z"], ds["Y"], ds["time"], ds["status"],
                                TRAIN_FRAC, VALID_FRAC, rng=rng)
                tr, te = sp["train"], sp["test"]

                deep_out = fit_dnn_ipcw_tuned(tr["X"], tr["Z"], tr["time"], tr["status"], lambda_seq,
                                               criterion=criterion,
                                               search_outer_iter=dnn_search_outer_iter,
                                               search_epochs=dnn_search_epochs,
                                               final_outer_iter=dnn_final_outer_iter,
                                               final_epochs=dnn_final_epochs,
                                               warm_start=warm_start_deep, device=device)
                deep_out["model"].eval()
                with torch.no_grad():
                    Z_te_t = torch.tensor(te["Z"], dtype=torch.float32, device=device)
                    g_deep_test = deep_out["model"](Z_te_t).cpu().numpy().reshape(-1)
                m_deep = compute_metrics(BETA_TRUE, deep_out["beta"], te["X"], te["time"], te["status"],
                                          g_deep_test, g(te["Z"]), threshold=0.001)

                bern_out = fit_bernstein_ipcw_tuned(tr["X"], tr["Z"], tr["time"], tr["status"], lambda_seq,
                                                     degree_grid=degree_grid, criterion=criterion)
                Phi_test = bernstein_basis(te["Z"], bern_out["degree_best"], bern_out["domain"])
                g_bern_test = Phi_test @ bern_out["theta"]
                m_bern = compute_metrics(BETA_TRUE, bern_out["beta"], te["X"], te["time"], te["status"],
                                          g_bern_test, g(te["Z"]), threshold=0.001)

            except Exception as e:
                print("  iteration failed:", repr(e))
                continue

            deep_res[it] = [m_deep["Bias"], m_deep["MeanAbsBias"], m_deep["Bias_support"], m_deep["RMSE"],
                             m_deep["TPR"], m_deep["FPR"], m_deep["C_index"], m_deep["RE_nonpar"],
                             ds["cens_rate"], deep_out["lambda_best"], np.nan]
            bern_res[it] = [m_bern["Bias"], m_bern["MeanAbsBias"], m_bern["Bias_support"], m_bern["RMSE"],
                             m_bern["TPR"], m_bern["FPR"], m_bern["C_index"], m_bern["RE_nonpar"],
                             ds["cens_rate"], bern_out["lambda_best"], bern_out["degree_best"]]
            if verbose:
                dt = time.time() - t0
                print(f"  Deep: lambda={deep_out['lambda_best']:.3f}  Bias={m_deep['Bias']:+.3f}  "
                      f"C={m_deep['C_index']:.3f}  RE={m_deep['RE_nonpar']:.3f}")
                print(f"  Bern: lambda={bern_out['lambda_best']:.3f}  "
                      f"Bias={m_bern['Bias']:+.3f}  "
                      f"C={m_bern['C_index']:.3f}  RE={m_bern['RE_nonpar']:.3f}   ({dt:.1f}s)")
                print(f"  Bern: degree={bern_out['degree_best']}")

            if (deep_csv_path or bern_csv_path) and ((it + 1) % save_every == 0):
                _checkpoint()

    except KeyboardInterrupt:
        print(f"\n  Interrupted after {it + 1}/{sim_no} replicates -- "
              f"results for the {it + 1} completed so far are kept.")

    _checkpoint()   # final save, whether the loop finished normally, hit an interrupt, or every-`save_every` missed the last row

    deep_df = pd.DataFrame(deep_res, columns=COLS)
    bern_df = pd.DataFrame(bern_res, columns=COLS)
    return deep_df, bern_df


def summarize(deep_df, bern_df):
    metric_order = [("Bias", "Bias"), ("MeanAbsBias", "MeanAbsBias"),
                     ("Bias_support", "Bias(support)"), ("RMSE", "RMSE"),
                     ("C_index", "C-index"), ("RE_nonpar", "RE"),
                     ("Lambda_best", "Lambda"), ("Degree_best", "Degree")]
    rows = []
    for name, df in [("DeepIPCW", deep_df), ("BernIPCW", bern_df)]:
        for metric, label in metric_order:
            rows.append(dict(Method=name, Metric=label,
                              Mean=df[metric].mean(skipna=True), SD=df[metric].std(skipna=True)))
    table = (pd.DataFrame(rows)
             .pivot(index="Method", columns="Metric", values=["Mean", "SD"])
             .reindex(["DeepIPCW", "BernIPCW"]))
    table = table.swaplevel(axis=1)
    label_order = [lbl for _, lbl in metric_order]
    return table.reindex(columns=label_order, level=0)


def _boxplot(ax, data, labels, **kwargs):
    try:
        ax.boxplot(data, tick_labels=labels, **kwargs)
    except TypeError:
        ax.boxplot(data, labels=labels, **kwargs)


def plot_comparison(deep_df, bern_df, scenario_label="", out_prefix="ipcw"):
    fig1, ax1 = plt.subplots(figsize=(5, 5))
    _boxplot(ax1, [deep_df["C_index"].dropna(), bern_df["C_index"].dropna()],
             ["DeepIPCW", "BernIPCW"], patch_artist=True, boxprops=dict(facecolor="#a8d0e6"))
    ax1.set_ylabel("C-index")
    ax1.set_title(f"C-index: Deep vs Bernstein (IPCW){scenario_label}")
    fig1.tight_layout()
    fig1.savefig(f"{out_prefix}_cindex_boxplot.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(5, 5))
    _boxplot(ax2, [deep_df["RE_nonpar"].dropna(), bern_df["RE_nonpar"].dropna()],
             ["DeepIPCW", "BernIPCW"], patch_artist=True, boxprops=dict(facecolor="#f4b183"))
    ax2.set_ylabel("Relative Error (nonparametric fit)")
    ax2.set_title(f"RE: Deep vs Bernstein (IPCW){scenario_label}")
    fig2.tight_layout()
    fig2.savefig(f"{out_prefix}_re_boxplot.png", dpi=150)
    return fig1, fig2


def plot_scatter_by_replicate(deep_df, bern_df, deep_label="DeepIPCW", bern_label="BernIPCW",
                               scenario_label="", out_prefix="ipcw"):
    """Figure-2-style scatter (Du, Wu, Tong & Zhao 2024): per-replicate
    metric values plotted against replicate index, one open marker/color
    per method -- complements the boxplot's aggregate view."""
    idx = np.arange(1, len(deep_df) + 1)

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.scatter(idx, deep_df["C_index"], marker="o", s=28, facecolors="none",
                edgecolors="#1f77b4", linewidths=1.2, label=deep_label)
    ax1.scatter(idx, bern_df["C_index"], marker="^", s=28, facecolors="none",
                edgecolors="#d62728", linewidths=1.2, label=bern_label)
    ax1.set_xlabel("Replicate")
    ax1.set_ylabel("C-index")
    ax1.set_title(f"C-index by replicate{scenario_label}")
    ax1.legend(frameon=False)
    fig1.tight_layout()
    fig1.savefig(f"{out_prefix}_cindex_scatter.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.scatter(idx, deep_df["RE_nonpar"], marker="o", s=28, facecolors="none",
                edgecolors="#1f77b4", linewidths=1.2, label=deep_label)
    ax2.scatter(idx, bern_df["RE_nonpar"], marker="^", s=28, facecolors="none",
                edgecolors="#d62728", linewidths=1.2, label=bern_label)
    ax2.set_xlabel("Replicate")
    ax2.set_ylabel("Relative Error (nonparametric fit)")
    ax2.set_title(f"RE by replicate{scenario_label}")
    ax2.legend(frameon=False)
    fig2.tight_layout()
    fig2.savefig(f"{out_prefix}_re_scatter.png", dpi=150)
    return fig1, fig2


def plot_diagnostics_by_replicate(deep_df, bern_df, deep_label="DeepIPCW", bern_label="BernIPCW",
                                   scenario_label="", out_prefix="ipcw"):
    """Per-replicate TUNING CHOICES (selected SCAD lambda, selected
    Bernstein degree) -- shows whether selection was stable or noisy
    run-to-run, which the summary table's mean+-sd alone doesn't make as
    visually obvious. Degree is Bernstein-only (Deep has no degree)."""
    idx = np.arange(1, len(deep_df) + 1)

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.scatter(idx, deep_df["Lambda_best"], marker="o", s=28, facecolors="none",
                edgecolors="#1f77b4", linewidths=1.2, label=deep_label)
    ax1.scatter(idx, bern_df["Lambda_best"], marker="^", s=28, facecolors="none",
                edgecolors="#d62728", linewidths=1.2, label=bern_label)
    ax1.set_xlabel("Replicate")
    ax1.set_ylabel("Selected lambda")
    ax1.set_title(f"Selected SCAD lambda by replicate{scenario_label}")
    ax1.legend(frameon=False)
    fig1.tight_layout()
    fig1.savefig(f"{out_prefix}_lambda_scatter.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(7, 5))
    ax2.scatter(idx, bern_df["Degree_best"], marker="^", s=28, facecolors="none",
                edgecolors="#d62728", linewidths=1.2, label=bern_label)
    ax2.set_xlabel("Replicate")
    ax2.set_ylabel("Selected Bernstein degree")
    ax2.set_title(f"Selected Bernstein degree by replicate{scenario_label}")
    degree_ticks = sorted(bern_df["Degree_best"].dropna().unique())
    if degree_ticks:
        ax2.set_yticks(degree_ticks)
    ax2.legend(frameon=False)
    fig2.tight_layout()
    fig2.savefig(f"{out_prefix}_degree_scatter.png", dpi=150)
    return fig1, fig2


if __name__ == "__main__":
    from aft_common import _SCENARIOS  # for input validation below

    while True:
        try:
            INDEX = int(input(f"Enter the INDEX value (1-{len(_SCENARIOS)}): "))
            if INDEX in _SCENARIOS:
                break
            print(f"  no scenario {INDEX} -- valid indices are {sorted(_SCENARIOS)}")
        except ValueError:
            print("  please enter an integer")

    SIM_NO = 1000
    SEED = 2025
    CRITERION = "BIC"
    WARM_START_DEEP = True
    DEGREE_GRID = [5]     # Bernstein degree FIXED at q=5 (not the default rate-centered
                          # auto-search) -- feasible now via power iteration for the theta
                          # step size (see aft_common._power_iteration_max_eigenvalue); the
                          # old exact-eigenvalue route took >60s for JUST this step alone at
                          # q=5 (p_bern=7776), before a single gradient step even ran. Set
                          # back to None to use the automatic rate-centered grid instead.

    PLOTS_DIR, TABLES_DIR, SUMMARY_DIR = "Plots", "Tables", "Summry"
    for _dir in (PLOTS_DIR, TABLES_DIR, SUMMARY_DIR):
        os.makedirs(_dir, exist_ok=True)

    tag = f"_idx{INDEX}"
    deep_df, bern_df = run_comparison(index=INDEX, sim_no=SIM_NO, seed=SEED, criterion=CRITERION,
                                       warm_start_deep=WARM_START_DEEP, verbose=True, degree_grid=DEGREE_GRID,
                                       deep_csv_path=os.path.join(TABLES_DIR, f"deepIPCW_results{tag}.csv"),
                                       bern_csv_path=os.path.join(TABLES_DIR, f"bernIPCW_results{tag}.csv"),
                                       save_every=1)
    # deep_df/bern_df are ALSO already saved to the paths above, continuously
    # throughout the run (see run_comparison's deep_csv_path/bern_csv_path) --
    # no separate .to_csv() call needed here.

    table = summarize(deep_df, bern_df)
    print(f"\n===== IPCW Summary (scenario {INDEX}) "
          f"(Bias, MeanAbsBias, Bias(support), RMSE, C-index, RE, Lambda, Degree) =====")
    print(table)
    try:
        table.to_csv(os.path.join(SUMMARY_DIR, f"ipcw_summary_table{tag}.csv"))
    except Exception as e:
        print(f"  WARNING: failed to save summary table ({e!r}) -- "
              f"the per-replicate CSVs above are unaffected and already saved.")

    try:
        plot_prefix = os.path.join(PLOTS_DIR, f"ipcw{tag}")
        plot_comparison(deep_df, bern_df, scenario_label=f" (scenario {INDEX})", out_prefix=plot_prefix)
        plot_scatter_by_replicate(deep_df, bern_df, "DeepIPCW", "BernIPCW",
                                   scenario_label=f" (scenario {INDEX})", out_prefix=plot_prefix)
        plot_diagnostics_by_replicate(deep_df, bern_df, "DeepIPCW", "BernIPCW",
                                       scenario_label=f" (scenario {INDEX})", out_prefix=plot_prefix)
    except Exception as e:
        print(f"  WARNING: plotting failed ({e!r}) -- results and summary table above are unaffected.")

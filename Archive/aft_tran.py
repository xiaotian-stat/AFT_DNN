# ============================================================
# aft_tran.py
# PL-deepAFT-Tran: the third censoring-handling approach in the paper
# (Section 2, Eq. 6-9), the unbiased-transformation method of Fan and
# Gijbels (1994).
#
#   check_t_i = delta_i*phi1(t_i) + (1-delta_i)*phi2(t_i)                (6)
#   phi1(t) = (1+alpha) * I(t) - alpha*t/Ghat(t)                        (7a)
#   phi2(t) = (1+alpha) * I(t)                                          (7b)
#   I(t)    = integral_0^t  1/Ghat(s)  ds
#
# where Ghat is the KM estimate of the CENSORING distribution (same as
# IPCW). alpha is chosen (Eq. 8) as
#   alpha_hat = min over {i : delta_i=1} of  [I(t_i) - t_i] / [t_i/Ghat(t_i) - I(t_i)]
#
# This transformation makes E[check_T | Z=z] = E[T_tilde | Z=z], so
# y_check_i = log(check_t_i) can be used as a plain (unweighted) regression
# target -- like IPCW, no re-imputation loop is needed; check_t_i is
# computed once and beta/g are fit by ordinary weighted (weight=1)
# alternation (aft_common.fit_dnn_weighted / fit_bernstein_weighted).
#
# Two special cases used below as correctness checks (paper's own text):
#   alpha = -1  ->  reduces to the traditional IPCW synthetic time,
#                   check_t_i = delta_i * t_i / Ghat(t_i)
#   alpha =  0  ->  Leurgans' unbiased synthetic data,
#                   check_t_i = I(t_i)  for EVERY subject, censored or not
#
# fit_censoring_curve / apply_transform are split apart (rather than one
# combined function) so that when DNN hyperparameter search is used
# (search_hyperparams=True), the VALIDATION split's synthetic times are
# computed by APPLYING the curve (and alpha_hat) fit on the TRAINING
# split -- not by independently re-fitting/re-choosing alpha on the
# (much smaller) validation data alone.
# ============================================================
import numpy as np
from aft_common import km_curve, km_lookup


def _censoring_survival_integral(query_times, fit_time, fit_surv, floor=1e-2):
    """I(t) = integral_0^t 1/Ghat(s) ds for a right-continuous KM step
    function Ghat given by (fit_time, fit_surv). Ghat=1 on [0, fit_time[0]),
    and Ghat=fit_surv[k] on [fit_time[k], fit_time[k+1)) -- i.e. the
    integral is a piecewise-linear function of t with a kink at each
    observed time. `floor` prevents 1/Ghat from blowing up once Ghat has
    decayed to (near) zero.
    """
    query_times = np.asarray(query_times, dtype=float)
    fit_time = np.asarray(fit_time, dtype=float)
    fit_surv = np.maximum(np.asarray(fit_surv, dtype=float), floor)

    breakpoints = np.concatenate(([0.0], fit_time))
    g_on_interval = np.concatenate(([1.0], fit_surv[:-1]))
    widths = np.diff(breakpoints)
    cum_integral = np.concatenate(([0.0], np.cumsum(widths / g_on_interval)))

    pos = np.searchsorted(breakpoints, query_times, side="right") - 1
    pos = np.clip(pos, 0, len(breakpoints) - 1)
    g_active = np.concatenate((g_on_interval, [fit_surv[-1] if len(fit_surv) else 1.0]))[
        np.minimum(pos, len(g_on_interval))
    ]
    base = cum_integral[np.minimum(pos, len(cum_integral) - 1)]
    partial = (query_times - breakpoints[np.minimum(pos, len(breakpoints) - 1)]) / g_active
    return base + partial


def fit_censoring_curve(time, status):
    """Ghat: KM curve of the censoring time, fit on (t, 1-delta)."""
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    return km_curve(time, 1 - status)


def compute_alpha_hat(time, status, fit_time, fit_surv, floor=1e-2):
    """alpha_hat via Eq. 8, minimized over uncensored subjects only, using
    a GIVEN censoring curve (fit_time, fit_surv)."""
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    I_t = _censoring_survival_integral(time, fit_time, fit_surv, floor=floor)
    G_t = km_lookup(time, fit_time, fit_surv, side="right", floor=floor)

    uncensored = status == 1
    numer = I_t[uncensored] - time[uncensored]
    denom = time[uncensored] / G_t[uncensored] - I_t[uncensored]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(np.abs(denom) > 1e-10, numer / denom, np.inf)
    valid = np.isfinite(ratio)
    if not valid.any():
        return 0.0   # fall back to Leurgans' synthetic data if alpha is undefined
    return float(ratio[valid].min())


def apply_transform(time, status, fit_time, fit_surv, alpha, floor=1e-2):
    """check_t via Eq. 6-7, using a GIVEN censoring curve and alpha
    (e.g. both fit on the training split, applied here to
    validation/test data too)."""
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    I_t = _censoring_survival_integral(time, fit_time, fit_surv, floor=floor)
    G_t = km_lookup(time, fit_time, fit_surv, side="right", floor=floor)

    phi1 = (1 + alpha) * I_t - alpha * time / G_t
    phi2 = (1 + alpha) * I_t
    check_t = np.where(status == 1, phi1, phi2)
    return np.maximum(check_t, 1e-8)


def transform_times(time, status, alpha=None, floor=1e-2):
    """Convenience wrapper: fit the censoring curve (and alpha_hat, if not
    given) AND apply the transform to the SAME data in one call (what you
    want for the training split). Returns (check_t, alpha_used, fit_time,
    fit_surv) -- the last two so callers can re-apply the SAME curve/alpha
    to a validation split via apply_transform."""
    fit_time, fit_surv = fit_censoring_curve(time, status)
    if alpha is None:
        alpha = compute_alpha_hat(time, status, fit_time, fit_surv, floor=floor)
    check_t = apply_transform(time, status, fit_time, fit_surv, alpha, floor=floor)
    return check_t, alpha, fit_time, fit_surv


def fit_dnn_tran_tuned(X_train, Z_train, time_train, status_train, lambda_seq, alpha=None,
                        time_valid=None, status_valid=None, X_valid=None, Z_valid=None, **kwargs):
    """Deep (DNN) Transformation fit with lambda selected via aft_common.select_lambda.

    Pass X_valid/Z_valid/time_valid/status_valid (and search_hyperparams=True
    in **kwargs) to also run the Table-1 hyperparameter search: the
    validation synthetic times are computed by applying the TRAINING-fit
    censoring curve and alpha_hat to the validation split.
    """
    from aft_common import fit_dnn_weighted_tuned
    check_t, alpha_used, fit_time, fit_surv = transform_times(time_train, status_train, alpha=alpha)
    y_target = np.log(check_t)
    weight = np.ones(len(time_train))

    if time_valid is not None:
        check_t_valid = apply_transform(time_valid, status_valid, fit_time, fit_surv, alpha_used)
        y_target_valid = np.log(check_t_valid)
        weight_valid = np.ones(len(time_valid))
        kwargs.update(X_valid=X_valid, Z_valid=Z_valid,
                       y_target_valid=y_target_valid, weight_valid=weight_valid)

    out = fit_dnn_weighted_tuned(X_train, Z_train, y_target, weight, lambda_seq, **kwargs)
    out["alpha"] = alpha_used
    return out


def fit_bernstein_tran_tuned(X_train, Z_train, time_train, status_train, lambda_seq, alpha=None, **kwargs):
    """Bernstein-sieve Transformation fit with lambda selected via aft_common.select_lambda."""
    from aft_common import fit_bernstein_weighted_tuned
    check_t, alpha_used, _, _ = transform_times(time_train, status_train, alpha=alpha)
    y_target = np.log(check_t)
    weight = np.ones(len(time_train))
    out = fit_bernstein_weighted_tuned(X_train, Z_train, y_target, weight, lambda_seq, **kwargs)
    out["alpha"] = alpha_used
    return out

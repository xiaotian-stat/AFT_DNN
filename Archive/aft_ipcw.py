# ============================================================
# aft_ipcw.py
# PL-deepAFT-IPCW: the second censoring-handling approach in the paper
# (Section 2, Eq. 5).
#
# LIPCW(beta,g) = 1/(2n) * sum_i [delta_i/Ghat(t_i)] * (y_i - x_i'beta - g(z_i))^2
#
# where Ghat is the Kaplan-Meier estimate of the CENSORING time
# distribution (fit on (t_i, 1-delta_i)) and y_i = log(t_i) is used AS
# OBSERVED -- no imputation. Censored subjects (delta_i=0) get weight 0
# and drop out of the loss entirely; observed failures (delta_i=1) are
# up-weighted by 1/Ghat(t_i) to compensate for the failures "missing" due
# to censoring.
#
# Algorithmically this is simpler than BJ: the (target, weight) pair is
# computed ONCE from the data, then beta and g are fit by a plain
# alternating weighted-least-squares procedure (aft_common.py's
# fit_dnn_weighted / fit_bernstein_weighted) -- there is no re-imputation
# loop, because y_i and the weight never change between alternations.
#
# NOTE on which side of the KM step function is used: Ghat(t_i) is looked
# up as G(t_i-) (the value just BEFORE any drop at t_i), the standard IPCW
# convention -- this matters because if subject i is itself censored and
# ties with another censoring time, we don't want subject i's own drop
# counted against its own weight. See aft_common.km_lookup(side='left').
#
# fit_censoring_curve / apply_ipcw_weights are split apart (rather than one
# combined function) so that when DNN hyperparameter search is used
# (search_hyperparams=True), the VALIDATION split's weights are computed
# by APPLYING the curve fit on the TRAINING split -- not by independently
# re-fitting a KM curve on the (much smaller) validation data alone.
# ============================================================
import numpy as np
from aft_common import km_curve, km_lookup


def fit_censoring_curve(time, status):
    """Ghat: KM curve of the censoring time, fit on (t, 1-delta)."""
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    return km_curve(time, 1 - status)


def apply_ipcw_weights(time, status, fit_time, fit_surv, floor=1e-2):
    """weight_i = delta_i / Ghat(t_i-) for delta_i=1, else 0, using a
    GIVEN censoring curve (fit_time, fit_surv) -- e.g. one fit on the
    training split and applied here to validation/test data too.

    `floor` clips Ghat away from 0 (near the end of follow-up, if the
    longest times are censored, Ghat can approach 0 and 1/Ghat blow up) --
    a standard, necessary safeguard for IPCW in practice, not something
    the paper's one-paragraph description spells out.
    """
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    G_at_t = km_lookup(time, fit_time, fit_surv, side="left", floor=floor)
    return np.where(status == 1, 1.0 / G_at_t, 0.0)


def ipcw_weights(time, status, floor=1e-2):
    """Convenience wrapper: fit the censoring curve AND apply it to the
    SAME data in one call (what you want for the training split)."""
    fit_time, fit_surv = fit_censoring_curve(time, status)
    return apply_ipcw_weights(time, status, fit_time, fit_surv, floor=floor)


def fit_dnn_ipcw_tuned(X_train, Z_train, time_train, status_train, lambda_seq,
                        time_valid=None, status_valid=None, X_valid=None, Z_valid=None, **kwargs):
    """Deep (DNN) IPCW fit with lambda selected via aft_common.select_lambda.

    Pass X_valid/Z_valid/time_valid/status_valid (and search_hyperparams=True
    in **kwargs) to also run the Table-1 hyperparameter search: validation
    weights are computed by applying the TRAINING-fit censoring curve to
    the validation split, not by refitting on it independently.
    """
    from aft_common import fit_dnn_weighted_tuned
    y_target = np.log(np.maximum(time_train, 1e-8))
    fit_time, fit_surv = fit_censoring_curve(time_train, status_train)
    weight = apply_ipcw_weights(time_train, status_train, fit_time, fit_surv)

    if time_valid is not None:
        y_target_valid = np.log(np.maximum(time_valid, 1e-8))
        weight_valid = apply_ipcw_weights(time_valid, status_valid, fit_time, fit_surv)
        kwargs.update(X_valid=X_valid, Z_valid=Z_valid,
                       y_target_valid=y_target_valid, weight_valid=weight_valid)

    return fit_dnn_weighted_tuned(X_train, Z_train, y_target, weight, lambda_seq, **kwargs)


def fit_bernstein_ipcw_tuned(X_train, Z_train, time_train, status_train, lambda_seq, **kwargs):
    """Bernstein-sieve IPCW fit with lambda selected via aft_common.select_lambda."""
    from aft_common import fit_bernstein_weighted_tuned
    y_target = np.log(np.maximum(time_train, 1e-8))
    weight = ipcw_weights(time_train, status_train)
    return fit_bernstein_weighted_tuned(X_train, Z_train, y_target, weight, lambda_seq, **kwargs)

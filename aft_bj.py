# ============================================================
# aft_bj.py
# PL-deepAFT-BJ: the first censoring-handling approach in the paper
# (Section 2, Eq. 2-4), the Buckley-James imputation method.
#
#   t*_i = t_i                                    if delta_i=1 (observed)
#   t*_i = E(T~ | T~ > t_i)                        if delta_i=0 (censored)
#        = sum_{t_j > t_i} t_j dShat(t_j) / Shat(t_i)   (KM estimate, Eq. 3)
#   y*_i = log(t*_i)
#
# Unlike IPCW and Transformation, the target y* is NOT computed once up
# front -- it depends on the CURRENT fit (beta, g) through the KM curve of
# the SCALED residual time, so it has to be re-imputed at every outer
# alternation (Algorithm 3, steps 5-8). This is the one structural way BJ
# differs from aft_ipcw.py / aft_tran.py: those compute a fixed
# (target, weight) once and reuse aft_common.fit_dnn_weighted /
# fit_bernstein_weighted directly; BJ needs its own alternation loop that
# re-imputes each round, so it can't reuse those two functions as-is --
# everything else (the DNN class, the SCAD solver, the Bernstein basis,
# lambda/degree selection, the Lipschitz step-size trick) is imported
# straight from aft_common.py, not duplicated.
#
# km_curve(time, status) (imported from aft_common) is used here with
# status AS-IS (estimating Shat, the FAILURE time survival function) --
# the opposite convention from aft_ipcw.py/aft_tran.py, which call
# km_curve(time, 1-status) to estimate Ghat, the CENSORING time survival
# function. Same shared function, two different uses; see aft_common.py's
# own docstring on km_curve for this.
# ============================================================
import numpy as np
from aft_common import (km_curve, scad_grad_desc, fit_bernstein_domain, bernstein_basis,
                         select_lambda, MAX_OUTER_ITER, BERNSTEIN_DEGREE,
                         DNN_NUM_LAYERS, DNN_NEURONS, DNN_DROPOUT,
                         DNN_LEARNING_RATE, DNN_WEIGHT_DECAY, DNN_EPOCHS,
                         _power_iteration_max_eigenvalue)

try:
    import torch
    from aft_common import DNNRegressor, _weighted_scad_loss_torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

BJ_MAXITER = 10       # inner Buckley-James imputation iterations (Algorithm 3, step 4)
BJ_EPS = 0.01


def impute_km(time, status):
    """Buckley-James imputation of censored times via the KM estimate of
    the FAILURE time distribution (Eq. 2-3)."""
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    n = len(time)
    imput_time = time.copy()

    fit_time, fit_surv = km_curve(time, status)
    m = len(fit_time)
    jump = np.empty(m)
    jump[0] = 1.0 - fit_surv[0]
    jump[1:] = fit_surv[:-1] - fit_surv[1:]

    cum_num = np.cumsum((fit_time * jump)[::-1])[::-1]
    cum_den = np.cumsum(jump[::-1])[::-1]

    event_times = time[status == 1]
    cens_times = time[status == 0]
    d_max = event_times.max() if event_times.size else -np.inf
    c_max = cens_times.max() if cens_times.size else -np.inf

    cens_idx = np.where(status == 0)[0]
    if cens_idx.size:
        tc = time[cens_idx]
        pos = np.searchsorted(fit_time, tc, side="right")
        pos_c = np.clip(pos, 0, m - 1)
        num = np.where(pos < m, cum_num[pos_c], 0.0)
        den = np.where(pos < m, cum_den[pos_c], 0.0)
        ratio = np.where(den > 0, num / np.where(den > 0, den, 1.0), c_max)
        result = np.where(tc < d_max, ratio, c_max)
        imput_time[cens_idx] = result
    return imput_time


def fit_beta_given_g(X, g_pred, time, status, lam, maxiter=BJ_MAXITER, eps=BJ_EPS):
    """Steps 2-8 of Algorithm 3 for a FIXED nonparametric fit g_pred:
    repeatedly re-impute the response with the KM estimator and re-solve
    the SCAD-penalized beta step, until the fitted linear predictor
    stabilizes. Returns (beta, y_star) where y_star is the final imputed
    log-response (needed by the outer alternation to retrain g)."""
    X = np.asarray(X, dtype=float)
    g_pred = np.asarray(g_pred, dtype=float).reshape(-1)
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    n, p = X.shape

    time_star = impute_km(time, status)
    y_star = np.log(np.maximum(time_star, 1e-8))
    beta_prev = np.zeros(p)
    beta = beta_prev.copy()

    it = 0
    delta = np.inf
    while (delta > eps) and (it <= maxiter):
        it += 1
        resid = y_star - g_pred
        beta = scad_grad_desc(X, resid, np.ones(n), lam)

        linear_predictor = X @ beta + g_pred
        exp_lp = np.exp(np.clip(linear_predictor, -20, 20))
        scaled_time = time / exp_lp
        time_star = np.clip(impute_km(scaled_time, status), 1e-8, np.inf)

        delta = np.linalg.norm(X @ beta - X @ beta_prev, 2)
        y_star = np.log(time_star) + linear_predictor
        beta_prev = beta

    return beta, y_star


# ----------------------------------------------------------------------
# Bernstein sieve, BJ approach
# ----------------------------------------------------------------------
def fit_bernstein_bj(X, Z, time, status, lam, m=BERNSTEIN_DEGREE,
                      max_outer_iter=MAX_OUTER_ITER, theta_steps_per_outer=15, domain=None):
    """Algorithm 3 with a Bernstein sieve for g. theta is updated by a
    FIXED, modest number of gradient-descent steps per outer alternation
    (not run to convergence) -- early stopping as regularization, the
    same reasoning as aft_common.fit_bernstein_weighted, just with a
    re-imputed y_star each round instead of a fixed target."""
    if domain is None:
        domain = fit_bernstein_domain(Z)
    Phi = bernstein_basis(Z, m, domain)
    n, p_bern = Phi.shape
    L = _power_iteration_max_eigenvalue(lambda v: Phi.T @ (Phi @ v) / n, p_bern)
    lr_theta = 1.0 / max(L, 1e-8)

    beta = np.zeros(X.shape[1])
    theta = np.zeros(p_bern)
    y_star = None

    for outer in range(max_outer_iter):
        g_pred = Phi @ theta
        beta, y_star = fit_beta_given_g(X, g_pred, time, status, lam)

        r_theta = y_star - X @ beta
        for _ in range(theta_steps_per_outer):
            grad = -(Phi.T @ (r_theta - Phi @ theta)) / n
            theta = theta - lr_theta * grad

    g_pred = Phi @ theta
    return dict(beta=beta, theta=theta, domain=domain, g_pred_train=g_pred, y_star_train=y_star)


def select_bernstein_degree_and_lambda_bj(X_train, Z_train, time_train, status_train, lambda_seq,
                                           degree_grid=None, criterion="BIC",
                                           search_outer_iter=2, final_outer_iter=MAX_OUTER_ITER,
                                           theta_steps_per_outer=15, threshold=1e-4, verbose=False):
    """Joint grid search over the Bernstein degree m and lambda for BJ --
    same rationale and same dn_extra=(m+1)^r adjustment as
    aft_common.select_bernstein_degree_and_lambda (see that function's
    docstring); the only difference is calling fit_bernstein_bj (with
    re-imputation) instead of aft_common.fit_bernstein_weighted."""
    if degree_grid is None:
        degree_grid = [1, 2, 3]

    r = Z_train.shape[1]
    domain = fit_bernstein_domain(Z_train)

    results_by_m = {}
    for m in degree_grid:
        p_bern = (m + 1) ** r

        def fit_fn(lam, _m=m, _domain=domain):
            out = fit_bernstein_bj(X_train, Z_train, time_train, status_train, lam, m=_m,
                                    max_outer_iter=search_outer_iter,
                                    theta_steps_per_outer=theta_steps_per_outer, domain=_domain)
            return out["beta"], out["g_pred_train"], out["y_star_train"]

        sel = select_lambda(fit_fn, X_train, lambda_seq, criterion=criterion,
                             threshold=threshold, dn_extra=p_bern)
        results_by_m[m] = dict(p_bern=p_bern, **sel)
        if verbose:
            best_val = sel["trace"][sel["best_per_criterion"][criterion]][criterion]
            print(f"    degree m={m} (p_bern={p_bern}): lambda={sel['lambda_best']:.4f}  "
                  f"{criterion}={best_val:.2f}")

    def _crit_value(m):
        sel = results_by_m[m]
        return sel["trace"][sel["best_per_criterion"][criterion]][criterion]

    best_m = min(degree_grid, key=_crit_value)
    best_lambda = results_by_m[best_m]["lambda_best"]

    final = fit_bernstein_bj(X_train, Z_train, time_train, status_train, best_lambda, m=best_m,
                              max_outer_iter=final_outer_iter,
                              theta_steps_per_outer=theta_steps_per_outer, domain=domain)
    final["lambda_best"] = best_lambda
    final["degree_best"] = best_m
    final["degree_search_results"] = results_by_m
    return final


def fit_bernstein_bj_tuned(X_train, Z_train, time_train, status_train, lambda_seq,
                            m=None, degree_grid=None, criterion="BIC",
                            search_outer_iter=2, final_outer_iter=MAX_OUTER_ITER,
                            theta_steps_per_outer=15, verbose=False):
    """If degree_grid is given, the Bernstein degree is ALSO selected
    jointly with lambda -- see select_bernstein_degree_and_lambda_bj. If
    degree_grid is None (default) the degree is held FIXED at m
    (defaulting to BERNSTEIN_DEGREE if m is also None) and only lambda is
    selected."""
    if degree_grid is not None:
        return select_bernstein_degree_and_lambda_bj(X_train, Z_train, time_train, status_train, lambda_seq,
                                                       degree_grid=degree_grid, criterion=criterion,
                                                       search_outer_iter=search_outer_iter,
                                                       final_outer_iter=final_outer_iter,
                                                       theta_steps_per_outer=theta_steps_per_outer,
                                                       verbose=verbose)

    if m is None:
        m = BERNSTEIN_DEGREE
    domain = fit_bernstein_domain(Z_train)

    def fit_fn(lam):
        out = fit_bernstein_bj(X_train, Z_train, time_train, status_train, lam, m=m,
                                max_outer_iter=search_outer_iter,
                                theta_steps_per_outer=theta_steps_per_outer, domain=domain)
        return out["beta"], out["g_pred_train"], out["y_star_train"]

    sel = select_lambda(fit_fn, X_train, lambda_seq, criterion=criterion)
    final = fit_bernstein_bj(X_train, Z_train, time_train, status_train, sel["lambda_best"], m=m,
                              max_outer_iter=final_outer_iter,
                              theta_steps_per_outer=theta_steps_per_outer, domain=domain)
    final["lambda_best"] = sel["lambda_best"]
    final["lambda_trace"] = sel["trace"]
    final["degree_best"] = m
    return final


# ----------------------------------------------------------------------
# DNN, BJ approach
# ----------------------------------------------------------------------
if _HAS_TORCH:
    def fit_dnn_bj(X_train, Z_train, time_train, status_train, lam,
                   num_layers=DNN_NUM_LAYERS, neurons=DNN_NEURONS, dropout=DNN_DROPOUT,
                   learning_rate=DNN_LEARNING_RATE, weight_decay=DNN_WEIGHT_DECAY,
                   epochs_per_outer=DNN_EPOCHS, max_outer_iter=MAX_OUTER_ITER,
                   warm_start=True, device="cpu"):
        """Algorithm 3 with a DNN for g: alternate (a) training the network
        for epochs_per_outer epochs against the CURRENT KM-imputed y_star
        with beta held fixed, and (b) re-estimating beta given the
        network's current output (fit_beta_given_g, which does its own
        internal re-imputation loop -- Algorithm 3 steps 5-8)."""
        n = X_train.shape[0]
        X_t = torch.tensor(X_train, dtype=torch.float32, device=device)
        Z_t = torch.tensor(Z_train, dtype=torch.float32, device=device)

        imputed = np.maximum(impute_km(time_train, status_train), 1e-8)
        y_star = np.log(imputed)
        beta = np.zeros(X_train.shape[1])   # start from beta=0, per Algorithm 3 step 1

        model, optimizer, g_pred = None, None, None
        for outer in range(max_outer_iter):
            if (not warm_start) or (model is None):
                model = DNNRegressor(Z_train.shape[1], num_layers, neurons, dropout).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

            beta_t = torch.tensor(beta, dtype=torch.float32, device=device)
            y_t = torch.tensor(y_star, dtype=torch.float32, device=device)
            w_t = torch.ones(n, dtype=torch.float32, device=device)

            for _ in range(epochs_per_outer):
                model.train()
                optimizer.zero_grad()
                g_out = model(Z_t).reshape(-1)
                loss = _weighted_scad_loss_torch(X_t, beta_t, g_out, y_t, w_t, lam)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                g_pred = model(Z_t).cpu().numpy().reshape(-1)

            beta, y_star = fit_beta_given_g(X_train, g_pred, time_train, status_train, lam)

        return dict(model=model, beta=beta, g_pred_train=g_pred, y_star_train=y_star)


    def fit_dnn_bj_tuned(X_train, Z_train, time_train, status_train, lambda_seq,
                          criterion="BIC", search_outer_iter=2, search_epochs=20,
                          final_outer_iter=MAX_OUTER_ITER, final_epochs=DNN_EPOCHS,
                          warm_start=True, device="cpu"):
        """select_lambda (reduced-budget search fits) then a full-budget
        refit. NOTE: unlike aft_common.fit_dnn_weighted_tuned (used by
        IPCW/Transformation), this does not yet support
        search_hyperparams -- BJ's re-imputation coupling means the
        held-out-validation hyperparameter search would need its own
        validation-side re-imputation logic, not just re-applying a fixed
        curve like IPCW/Tran's weight/target. Left as a future extension;
        not currently exercised by bj_simulation.py's default config
        either (search_hyperparams=False is also tran_simulation.py's
        default)."""
        def fit_fn(lam):
            out = fit_dnn_bj(X_train, Z_train, time_train, status_train, lam,
                              epochs_per_outer=search_epochs, max_outer_iter=search_outer_iter,
                              warm_start=warm_start, device=device)
            return out["beta"], out["g_pred_train"], out["y_star_train"]

        sel = select_lambda(fit_fn, X_train, lambda_seq, criterion=criterion)
        final = fit_dnn_bj(X_train, Z_train, time_train, status_train, sel["lambda_best"],
                            epochs_per_outer=final_epochs, max_outer_iter=final_outer_iter,
                            warm_start=warm_start, device=device)
        final["lambda_best"] = sel["lambda_best"]
        final["lambda_trace"] = sel["trace"]
        return final

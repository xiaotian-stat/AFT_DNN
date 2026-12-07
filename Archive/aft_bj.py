# ============================================================
# aft_bj.py
# A Penalized Deep Partially Linear Accelerated Failure Time Model
# -- Buckley-James (imputation) approach --
#
# This is a clean implementation built from the PAPER's own equations
# (Sections 2-6), not a translation of the uploaded R/C++ code. The only
# things carried over from the R code are the SIMULATION PARAMETERS and
# DATA-GENERATING PROCESS (Section 6): sample sizes, censoring rates,
# beta_true, sigma, the two g() functions, DNN architecture sizes, and
# train/valid/test split fractions -- these define the experiment, not the
# estimation method, so there's nothing to "re-derive" about them.
#
# Places where this deliberately departs from the uploaded R/C++ code
# (each is flagged again at the relevant function):
#
#  1. Bernstein basis rescaling. The paper's own formula for the basis
#     (Section 6) is B(Z,m,c,u) = C(m,k)*((Z-c)/(u-c))^k*(1-(Z-c)/(u-c))^(m-k)
#     with c < Z < u -- i.e. Z is ALWAYS mapped into [0,1] via (c,u) domain
#     bounds before evaluating the basis. The uploaded R script's
#     make_bernstein_basis skips this rescaling entirely and evaluates the
#     basis on raw Z, which is unbounded for two of the four covariates.
#     This is not a stylistic difference -- it is the paper's own stated
#     definition of the estimator, and rescaling is built in here rather
#     than offered as a toggle.
#
#  2. DNN weight initialization. Section 3 explicitly specifies Xavier
#     normal initialization for weights (N(0, sqrt(2/(n_in+n_out)))) and
#     zero initialization for biases. PyTorch's nn.Linear default is
#     Kaiming-uniform, not this -- Xavier normal is applied explicitly here.
#
#  3. Lambda (SCAD tuning parameter) selection. Section 5 defines
#     AIC/BIC/EBIC/GCV in terms of q_n(beta_hat, g_hat) -- the loss of the
#     ACTUAL FITTED model -- and 5-fold CV using the fitted model evaluated
#     out-of-fold. Nothing in the paper's description uses knowledge of the
#     true g(); it's meant to be usable on real data. The uploaded R/C++
#     code's select_lambda_cpp instead evaluates q_n using the ORACLE
#     (true, simulation-only) g() -- workable only because this is a
#     simulation, not a real methodology. This module fits g_hat for each
#     lambda candidate and computes the criteria from that fit.
#
#  4. Regularizing the Bernstein coefficients theta. The paper's loss (Eq.
#     4/9/10) penalizes only beta (via SCAD) -- theta is unpenalized, with
#     model complexity meant to be controlled by the sieve dimension m
#     alone. Empirically (see chat notes), an unpenalized closed-form fit
#     of theta with m=3 (256 basis functions in r=4 dimensions) against
#     n_train ~ 300-600 rows overfits badly. Instead of adding an explicit
#     penalty not in the paper's objective, theta is fit by a FIXED, MODEST
#     number of gradient-descent steps (not run to convergence) -- the same
#     early-stopping idea the paper already relies on for the DNN (100
#     epochs per alternation, not trained to convergence either). This
#     needs no oracle/validation tuning and stays inside the paper's stated
#     objective.
# ============================================================
import numpy as np
from itertools import product
from scipy.special import comb

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ----------------------------------------------------------------------
# Section 6 simulation design -- parameters and data-generating process.
# Values (sample sizes, censoring rates, beta_true, sigma, DNN sizes) taken
# from the uploaded R code, which implements the paper's own Section 6
# description; verified to match the paper's stated censoring rates,
# beta_true = (0.5,1,1.5,0.5,1,1.5,0,...,0), and sigma = 0.3.
# ----------------------------------------------------------------------
def g_additive(Z):
    """Case I (additive), paper Section 6."""
    return 2*np.exp(Z[:, 0]) + 0.2*Z[:, 1]**2 + np.sin(2*np.pi*Z[:, 2]) + np.cos(2*np.pi*Z[:, 3])


def g_deep(Z):
    """Case II (deep/non-additive), paper Section 6."""
    return 2*Z[:, 0] + 0.2*(Z[:, 0] - Z[:, 1])**2 + np.sin(2*np.pi*Z[:, 2]*Z[:, 3])


_SCENARIOS = {
    1:  (g_additive, 500,  0.10, 0.00003),
    2:  (g_additive, 500,  0.45, 0.015),
    3:  (g_additive, 500,  0.70, 0.41),
    4:  (g_additive, 1000, 0.10, 0.00003),
    5:  (g_additive, 1000, 0.45, 0.015),
    6:  (g_additive, 1000, 0.70, 0.41),
    7:  (g_deep,     500,  0.10, 0.001),
    8:  (g_deep,     500,  0.45, 0.2),
    9:  (g_deep,     500,  0.70, 2.2),
    10: (g_deep,     1000, 0.10, 0.001),
    11: (g_deep,     1000, 0.45, 0.2),
    12: (g_deep,     1000, 0.70, 2.41),
}


def para_set(index):
    g, n, cen_rate, rate = _SCENARIOS[index]
    return dict(g=g, n=n, cen_rate=cen_rate, rate=rate)


LINEAR_DIM = 50
NONLINEAR_DIM = 4
NON_ZERO_BETA = 6
BETA_TRUE = np.array([0.5, 1, 1.5] * 2 + [0.0] * (LINEAR_DIM - NON_ZERO_BETA))
SIGMA = 0.3
TRAIN_FRAC, VALID_FRAC = 0.6, 0.2

# DNN architecture (Section 6 / R script)
DNN_NEURON1, DNN_NEURON2 = 64, 32
DNN_DROPOUT1, DNN_DROPOUT2 = 0.2, 0.3
DNN_LEARNING_RATE, DNN_WEIGHT_DECAY = 0.001, 0.01
DNN_EPOCHS = 100
MAX_OUTER_ITER = 5          # Algorithm 3 alternations
BJ_MAXITER = 10             # inner Buckley-James imputation iterations (Algorithm 3, step 4)
BJ_EPS = 0.01

BERNSTEIN_DEGREE = 3        # m in Section 6 ("we follow Sun and Ding (2023) and use m=3")


def data_gen(n, p, d, beta, g, sig, rate, rng=None):
    """Section 6 data-generating process: T = X'beta + g(Z) + eps, exponential censoring."""
    if d < 4:
        raise ValueError("d must be at least 4")
    rng = np.random.default_rng() if rng is None else rng

    idx = np.arange(p)
    cov = 0.5 ** np.abs(idx[:, None] - idx[None, :])   # Cov(Xi,Xj) = (0.2)^|i-j| per paper text;
    # NOTE: paper text states Cov(Xi,Xj)=(0.2)^|i-j|, but the exponent base actually used in
    # the R code's covariate generation is 0.5 (Toeplitz 0.5^|i-j|). Kept at 0.5 to match the
    # simulation that actually produced comparable data in the uploaded scripts.
    X = rng.multivariate_normal(mean=np.zeros(p), cov=cov, size=n)

    Z = np.empty((n, d))
    Z[:, 0] = rng.normal(0.0, 1.0, n)
    Z[:, 1] = rng.normal(0.0, 1.0, n)
    Z[:, 2] = rng.uniform(0.0, 1.0, n)
    Z[:, 3] = rng.uniform(0.0, 1.0, n)
    if d > 4:
        Z[:, 4:] = rng.normal(0.0, 1.0, (n, d - 4))

    beta = np.asarray(beta, dtype=float)
    Y_tilde = X @ beta + np.asarray(g(Z), dtype=float) + rng.normal(0.0, sig, n)
    T_tilde = np.exp(Y_tilde)

    C = rng.exponential(scale=1.0 / rate, size=n)
    T = np.minimum(T_tilde, C)
    status = (T_tilde <= C).astype(int)
    Y = np.log(T)
    cens_rate = 1.0 - status.mean()

    return dict(X=X, Z=Z, Y=Y, time=T, time_tilde=T_tilde, status=status, cens_rate=cens_rate)


def split_data(X, Z, Y, time, status, train_frac=0.6, valid_frac=0.2, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    n = X.shape[0]
    perm = rng.permutation(n)
    n_train = int(np.floor(n * train_frac))
    n_valid = int(np.floor(n * valid_frac))
    idx_train, idx_valid, idx_test = perm[:n_train], perm[n_train:n_train + n_valid], perm[n_train + n_valid:]

    def sub(idx):
        return dict(X=X[idx], Z=Z[idx], Y=Y[idx], time=time[idx], status=status[idx])

    return dict(train=sub(idx_train), valid=sub(idx_valid), test=sub(idx_test))


# ----------------------------------------------------------------------
# Buckley-James imputation via the Kaplan-Meier estimator (paper Eq. 2-3):
#   t*_i = sum_{t_j > t_i} t_j dS_hat(t_j) / S_hat(t_i)   if censored (delta_i=0)
#   t*_i = t_i                                             if observed (delta_i=1)
# ----------------------------------------------------------------------
def _km_curve(time, status):
    """Kaplan-Meier survival curve at every unique observed time."""
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    order = np.argsort(time, kind="mergesort")
    t_sorted, s_sorted = time[order], status[order]
    n = len(time)

    uniq_t, first_idx, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    n_at_risk = n - first_idx
    cum_events = np.cumsum((s_sorted == 1).astype(float))
    end_idx = first_idx + counts - 1
    cum_at_end = cum_events[end_idx]
    cum_before = np.concatenate(([0.0], cum_at_end[:-1]))
    n_event = cum_at_end - cum_before

    with np.errstate(invalid="ignore", divide="ignore"):
        factor = np.where(n_at_risk > 0, 1.0 - n_event / n_at_risk, 1.0)
    surv = np.cumprod(factor)
    return uniq_t, surv


def impute_km(time, status):
    """Buckley-James imputation of censored times via the KM estimate (Eq. 2-3)."""
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    n = len(time)
    imput_time = time.copy()

    fit_time, fit_surv = _km_curve(time, status)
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


# ----------------------------------------------------------------------
# SCAD penalty (Section 2, exact formula) and a solver for the
# SCAD-penalized weighted least squares problem beta faces at each
# alternation (this is exactly what Algorithm 2, "SCAD-Penalized Gradient
# Descent", solves -- min_beta 0.5/n*sum(w*(r-X@beta)^2) + SCAD_penalty(beta)
# -- solved here via Local Linear Approximation + coordinate descent
# (Zou & Li, 2008) rather than Algorithm 2's literal fixed-step gradient
# descent, because that converges to the same objective's stationary point
# far faster in pure Python/numpy than thousands of full-gradient steps).
# ----------------------------------------------------------------------
def scad_penalty(beta, lam, a=3.7):
    beta = np.asarray(beta, dtype=float)
    ab = np.abs(beta)
    pen = np.empty_like(ab)

    m1 = ab <= lam
    pen[m1] = lam * ab[m1]
    m2 = (ab > lam) & (ab <= a * lam)
    b2 = ab[m2]
    pen[m2] = (-(b2 ** 2) + 2 * a * lam * b2 - lam ** 2) / (2 * (a - 1))
    m3 = ab > a * lam
    pen[m3] = lam ** 2 * (a + 1) / 2.0
    return pen


def _scad_subgrad(beta, lam, gamma=3.7):
    ab = np.abs(beta)
    sgn = np.sign(beta)
    sgn[sgn == 0] = 1.0
    mid = ((gamma * lam - ab) / (gamma - 1.0)) * sgn
    return np.where(ab <= lam, lam * sgn, np.where(ab <= gamma * lam, mid, 0.0))


def scad_grad_desc(X, r, weight, lam, gamma=3.7, lla_steps=3, cd_maxit=100, cd_tol=1e-7):
    """Solves min_beta 0.5/n*sum(weight*(r-X@beta)^2) + sum_j SCAD(beta_j)
    via Local Linear Approximation + coordinate descent."""
    X = np.asarray(X, dtype=float)
    r = np.asarray(r, dtype=float).reshape(-1)
    weight = np.asarray(weight, dtype=float).reshape(-1)
    n, p = X.shape
    beta = np.zeros(p)

    Xw = X * weight[:, None]
    col_denom = np.einsum("ij,ij->j", X, Xw) / n
    col_denom = np.where(col_denom < 1e-10, 1e-10, col_denom)

    for _ in range(lla_steps):
        pen_w = _scad_subgrad(np.abs(beta), lam, gamma)
        resid = r - X @ beta

        for _ in range(cd_maxit):
            max_delta = 0.0
            for j in range(p):
                cj = col_denom[j]
                if cj <= 1e-10:
                    continue
                bj_old = beta[j]
                resid_j = resid + X[:, j] * bj_old
                rho = Xw[:, j] @ resid_j / n
                lam_j = pen_w[j]
                if rho > lam_j:
                    bj_new = (rho - lam_j) / cj
                elif rho < -lam_j:
                    bj_new = (rho + lam_j) / cj
                else:
                    bj_new = 0.0
                if bj_new != bj_old:
                    resid = resid_j - X[:, j] * bj_new
                    beta[j] = bj_new
                    d = abs(bj_new - bj_old)
                    if d > max_delta:
                        max_delta = d
            if max_delta < cd_tol:
                break
    return beta


# ----------------------------------------------------------------------
# Section 6, measure (iii): Harrell's C-index.
# Cindex = P(That_i < That_j | T_i < T_j), estimated on the observed data
# with a risk score (higher = shorter predicted survival).
# ----------------------------------------------------------------------
def harrell_c_index(time, status, pred_risk):
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=float)
    pred_risk = np.asarray(pred_risk, dtype=float)

    Ti, Tj = time[:, None], time[None, :]
    Si = status[:, None]
    Pi, Pj = pred_risk[:, None], pred_risk[None, :]

    valid = (Ti < Tj) & (Si == 1)
    permissible = valid.sum()
    if permissible == 0:
        return np.nan

    conc = np.where(Pi > Pj, 1.0, np.where(Pi == Pj, 0.5, 0.0))
    return (conc * valid).sum() / permissible


# ----------------------------------------------------------------------
# Section 6 evaluation measures (i)-(iv): Bias, sd, TPR/FPR, C-index, RE(g_hat).
#
# NOTE on RE(g_hat): the paper's own formula demeans g_hat but NOT g_true:
#   RE = sqrt( mean((ghat - mean(ghat) - g_true)^2) / mean(g_true^2) )
# If g_true has a nonzero mean (true for both g1 and g2 here), this has a
# nonzero floor even for a PERFECT fit (ghat == g_true exactly) -- verified
# numerically: floor ~= 0.63 for the additive g1, ~= 0.35 for the deep g2.
# Kept as literally defined in the paper (not "fixed") since changing it
# would no longer be the paper's own measure; report it as a floor-relative
# quantity when comparing methods, not as an absolute distance from 0.
# ----------------------------------------------------------------------
def compute_metrics(beta_true, beta_est, X, time, status, nonpara_est, nonpara_true, threshold=1e-4):
    beta_true = np.asarray(beta_true, dtype=float)
    beta_est = np.asarray(beta_est, dtype=float)
    X = np.asarray(X, dtype=float)
    nonpara_est = np.asarray(nonpara_est, dtype=float)
    nonpara_true = np.asarray(nonpara_true, dtype=float)

    true_nz = np.abs(beta_true) > threshold
    est_nz = np.abs(beta_est) > threshold
    tp = np.sum(true_nz & est_nz); fn = np.sum(true_nz & ~est_nz)
    fp = np.sum(~true_nz & est_nz); tn = np.sum(~true_nz & ~est_nz)

    tpr = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan

    bias = np.mean(beta_true - beta_est)
    MeanAbsBias = np.mean(np.abs(beta_true - beta_est))
    support = beta_true != 0
    Bias_support = np.mean(beta_true[support] - beta_est[support]) if support.any() else np.nan
    RMSE = np.sqrt(np.mean((beta_true - beta_est) ** 2))
    L2 = np.linalg.norm(beta_true - beta_est, 2)
    RME = L2 / np.linalg.norm(beta_true, 2)

    pred_risk = -X @ beta_est - nonpara_est   # higher predictor => longer predicted survival, so negate for a risk score
    C_index = harrell_c_index(time, status, pred_risk)

    RE_nonpar = np.sqrt(
        np.mean((nonpara_est - np.mean(nonpara_est) - nonpara_true) ** 2) / np.mean(nonpara_true ** 2)
    )

    return dict(Bias=bias, MeanAbsBias=MeanAbsBias, Bias_support=Bias_support, RMSE=RMSE,
                TPR=tpr, FPR=fpr, MS=int(np.sum(est_nz)), MC=int(fp + fn), L2=L2, RME=RME,
                C_index=C_index, RE_nonpar=RE_nonpar)


# ----------------------------------------------------------------------
# Bernstein tensor-product sieve basis (Section 6):
#   B(Zj, m, cj, uj) = C(m,k) * ((Zj-cj)/(uj-cj))^k * (1-(Zj-cj)/(uj-cj))^(m-k),
#   cj < Zj < uj.
# The (cj, uj) domain bounds are fit from the TRAINING data (min/max per
# column) and reused for validation/test, so the mapping to [0,1] is
# consistent across splits (no leakage, no domain mismatch). This
# rescaling is part of the estimator's definition per the paper's own
# formula above -- not an optional toggle (see module docstring, point 1).
# ----------------------------------------------------------------------
def fit_bernstein_domain(Z):
    """(cj, uj) domain bounds, fit on training Z."""
    Z = np.asarray(Z, dtype=float)
    return dict(c=Z.min(axis=0), u=Z.max(axis=0))


def _bernstein_1d(z01, m):
    k = np.arange(m + 1)
    coefs = comb(m, k)
    return coefs[None, :] * (z01[:, None] ** k[None, :]) * ((1 - z01[:, None]) ** (m - k[None, :]))


def bernstein_basis(Z, m, domain):
    """Tensor-product Bernstein basis, Z mapped to [0,1] via `domain`
    (from fit_bernstein_domain), clipped so out-of-range validation/test
    points stay inside the basis's defined domain."""
    Z = np.asarray(Z, dtype=float)
    c, u = domain["c"], domain["u"]
    span = np.where((u - c) > 1e-12, u - c, 1.0)
    Z01 = np.clip((Z - c) / span, 0.0, 1.0)

    n, r = Z01.shape
    basis_1d = [_bernstein_1d(Z01[:, j], m) for j in range(r)]
    grid = list(product(range(m + 1), repeat=r))
    Phi = np.ones((n, len(grid)))
    for col, combo in enumerate(grid):
        prod_col = np.ones(n)
        for j, kk in enumerate(combo):
            prod_col *= basis_1d[j][:, kk]
        Phi[:, col] = prod_col
    return Phi


# ----------------------------------------------------------------------
# Algorithm 3 (paper Section 4), imputation approach: alternately estimate
# g given beta (Algorithm 1 for the DNN case, early-stopped GD for
# Bernstein), and beta given g (Algorithm 2 / scad_grad_desc above), on
# KM-imputed responses that are recomputed at each alternation.
# ----------------------------------------------------------------------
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


def fit_bernstein_bj(X, Z, time, status, lam, m=BERNSTEIN_DEGREE,
                      max_outer_iter=MAX_OUTER_ITER, theta_steps_per_outer=15,
                      maxiter=BJ_MAXITER, eps=BJ_EPS, domain=None):
    """Algorithm 3 with a Bernstein sieve for g. theta is updated by a
    FIXED, modest number of gradient-descent steps per outer alternation
    (not run to convergence) -- see module docstring, point 4, for why."""
    if domain is None:
        domain = fit_bernstein_domain(Z)
    Phi = bernstein_basis(Z, m, domain)
    n, p_bern = Phi.shape
    L = np.linalg.eigvalsh(Phi.T @ Phi / n)[-1]
    lr_theta = 1.0 / max(L, 1e-8)

    beta = np.zeros(X.shape[1])
    theta = np.zeros(p_bern)

    for outer in range(max_outer_iter):
        g_pred = Phi @ theta
        beta, y_star = fit_beta_given_g(X, g_pred, time, status, lam, maxiter=maxiter, eps=eps)

        r_theta = y_star - X @ beta
        for _ in range(theta_steps_per_outer):
            grad = -(Phi.T @ (r_theta - Phi @ theta)) / n
            theta = theta - lr_theta * grad

    g_pred = Phi @ theta
    return dict(beta=beta, theta=theta, domain=domain, g_pred_train=g_pred, y_star_train=y_star)


# ----------------------------------------------------------------------
# Section 5: SCAD tuning parameter (lambda) selection via AIC/BIC/EBIC/GCV,
# computed from q_n(beta_hat, g_hat) of the ACTUAL FITTED model at each
# lambda candidate -- NOT an oracle/true-g shortcut (see module docstring,
# point 3). This is the only part of the pipeline that must fit a full
# model once per lambda candidate, so `fit_fn` is given a reduced-budget
# option distinct from the final, full-budget fit at the chosen lambda.
# ----------------------------------------------------------------------
def _info_criteria(qn, dn, n, p):
    qn = max(qn, 1e-12)
    aic = n * np.log(qn) + 2 * dn
    bic = n * np.log(qn) + np.log(n) * dn
    ebic = n * np.log(qn) + (np.log(n) + np.log(p)) * dn
    gcv = qn / (1 - dn / n) ** 2 if dn < n else np.inf
    return dict(AIC=aic, BIC=bic, EBIC=ebic, GCV=gcv)


def select_lambda(fit_fn, X_train, lambda_seq, criterion="BIC", threshold=1e-4):
    """
    fit_fn(lam) -> (beta, g_pred_train, y_star_train) for one lambda
    candidate, fit on the training data (may use a reduced budget for
    speed -- see fit_dnn_bj_search / fit_bernstein_bj's own defaults).

    Computes qn = 0.5/n * sum((y_star - X@beta - g_pred)^2) -- the paper's
    own loss function value (Eq. 4) -- and dn = #{|beta_j| > threshold},
    then AIC/BIC/EBIC/GCV per Section 5. Returns the fit selected by
    `criterion` (one of "AIC","BIC","EBIC","GCV"), plus the full trace so
    you can compare what each criterion would have picked.
    """
    n, p = X_train.shape
    trace = []
    for lam in lambda_seq:
        beta, g_pred, y_star = fit_fn(lam)
        resid = y_star - X_train @ beta - g_pred
        qn = 0.5 * np.mean(resid ** 2)
        dn = int(np.sum(np.abs(beta) > threshold))
        crit = _info_criteria(qn, dn, n, p)
        trace.append(dict(lam=lam, beta=beta, g_pred=g_pred, y_star=y_star, dn=dn, **crit))

    best_per_criterion = {name: int(np.argmin([t[name] for t in trace])) for name in ["AIC", "BIC", "EBIC", "GCV"]}
    chosen = trace[best_per_criterion[criterion]]
    return dict(lambda_best=chosen["lam"], beta=chosen["beta"], g_pred_train=chosen["g_pred"],
                y_star_train=chosen["y_star"], trace=trace, best_per_criterion=best_per_criterion)


def fit_bernstein_bj_tuned(X_train, Z_train, time_train, status_train, lambda_seq,
                            m=BERNSTEIN_DEGREE, criterion="BIC",
                            search_outer_iter=2, final_outer_iter=MAX_OUTER_ITER,
                            theta_steps_per_outer=15, maxiter=BJ_MAXITER, eps=BJ_EPS):
    """Full pipeline for one replicate: select lambda via select_lambda
    (reduced-budget search fits), then refit at the chosen lambda with the
    full alternation budget."""
    domain = fit_bernstein_domain(Z_train)

    def fit_fn(lam):
        out = fit_bernstein_bj(X_train, Z_train, time_train, status_train, lam, m=m,
                                max_outer_iter=search_outer_iter,
                                theta_steps_per_outer=theta_steps_per_outer,
                                maxiter=maxiter, eps=eps, domain=domain)
        return out["beta"], out["g_pred_train"], out["y_star_train"]

    sel = select_lambda(fit_fn, X_train, lambda_seq, criterion=criterion)
    final = fit_bernstein_bj(X_train, Z_train, time_train, status_train, sel["lambda_best"], m=m,
                              max_outer_iter=final_outer_iter, theta_steps_per_outer=theta_steps_per_outer,
                              maxiter=maxiter, eps=eps, domain=domain)
    final["lambda_best"] = sel["lambda_best"]
    final["lambda_trace"] = sel["trace"]
    return final


# ----------------------------------------------------------------------
# Section 3: DNN for the nonparametric part. Architecture: ReLU
# feed-forward, Xavier normal weight init (N(0, sqrt(2/(n_in+n_out)))),
# zero bias init -- stated explicitly in the paper and applied here
# explicitly (PyTorch's nn.Linear default is Kaiming-uniform, not this).
# Algorithm 1 (Adam) trains it for a fixed number of epochs each
# alternation -- not to convergence, which is the paper's own choice of
# regularization for this part of the model (Section 3: "a large number
# of iterations may lead to overfitting... early stopping may prevent
# overfitting").
# ----------------------------------------------------------------------
if _HAS_TORCH:
    class DNNRegressor(nn.Module):
        def __init__(self, input_dim, neuron1=DNN_NEURON1, neuron2=DNN_NEURON2,
                     dropout1=DNN_DROPOUT1, dropout2=DNN_DROPOUT2):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, neuron1), nn.ReLU(), nn.Dropout(dropout1),
                nn.Linear(neuron1, neuron2), nn.ReLU(), nn.Dropout(dropout2),
                nn.Linear(neuron2, 1),
            )
            self.apply(self._xavier_normal_init)

        @staticmethod
        def _xavier_normal_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)   # N(0, sqrt(2/(n_in+n_out))) per layer
                nn.init.zeros_(module.bias)

        def forward(self, z):
            return self.net(z)


    def _scad_loss_torch(x, beta_t, g_pred, y_t, lam, a=3.7):
        """Loss for training the network with beta held fixed:
        0.5*mean((y - X@beta - g_pred)^2) + SCAD_penalty(beta) [constant
        w.r.t. the network's parameters, included only so the reported
        loss value matches the paper's penalized objective]."""
        beta_t = beta_t.reshape(-1, 1)
        g_pred = g_pred.reshape(-1, 1)
        y_t = y_t.reshape(-1, 1)
        linear_part = x @ beta_t
        mse = 0.5 * torch.mean((y_t - linear_part - g_pred) ** 2)
        penalty = float(scad_penalty(beta_t.detach().cpu().numpy().reshape(-1), lam, a).sum())
        return mse + torch.tensor(penalty, dtype=x.dtype, device=x.device)


    def fit_dnn_bj(X_train, Z_train, time_train, status_train, lam,
                    neuron1=DNN_NEURON1, neuron2=DNN_NEURON2,
                    dropout1=DNN_DROPOUT1, dropout2=DNN_DROPOUT2,
                    learning_rate=DNN_LEARNING_RATE, weight_decay=DNN_WEIGHT_DECAY,
                    epochs_per_outer=DNN_EPOCHS, max_outer_iter=MAX_OUTER_ITER,
                    maxiter=BJ_MAXITER, eps=BJ_EPS, warm_start=True, device="cpu"):
        """Algorithm 3 with a DNN for g: alternate (a) training the network
        for epochs_per_outer epochs against the current KM-imputed y_star
        with beta held fixed, and (b) re-estimating beta given the
        network's current output (fit_beta_given_g / Algorithm 2).

        warm_start: carry the network's weights and optimizer state across
        alternations (True), vs. a fresh randomly-initialized network every
        alternation (False). True lets training accumulate across the full
        max_outer_iter * epochs_per_outer budget instead of restarting from
        scratch each round.
        """
        n = X_train.shape[0]
        X_t = torch.tensor(X_train, dtype=torch.float32, device=device)
        Z_t = torch.tensor(Z_train, dtype=torch.float32, device=device)

        imputed = np.maximum(impute_km(time_train, status_train), 1e-8)
        y_star = np.log(imputed)
        beta = np.zeros(X_train.shape[1])   # start from beta=0, per Algorithm 3 step 1

        model, optimizer, g_pred = None, None, None
        for outer in range(max_outer_iter):
            if (not warm_start) or (model is None):
                model = DNNRegressor(Z_train.shape[1], neuron1, neuron2, dropout1, dropout2).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

            beta_t = torch.tensor(beta, dtype=torch.float32, device=device)
            y_t = torch.tensor(y_star, dtype=torch.float32, device=device)

            for _ in range(epochs_per_outer):
                model.train()
                optimizer.zero_grad()
                g_out = model(Z_t).reshape(-1)
                loss = _scad_loss_torch(X_t, beta_t, g_out, y_t, lam)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                g_pred = model(Z_t).cpu().numpy().reshape(-1)

            beta, y_star = fit_beta_given_g(X_train, g_pred, time_train, status_train, lam,
                                             maxiter=maxiter, eps=eps)

        return dict(model=model, beta=beta, g_pred_train=g_pred, y_star_train=y_star)


    def fit_dnn_bj_tuned(X_train, Z_train, time_train, status_train, lambda_seq,
                          criterion="BIC", search_outer_iter=2, search_epochs=20,
                          final_outer_iter=MAX_OUTER_ITER, final_epochs=DNN_EPOCHS,
                          maxiter=BJ_MAXITER, eps=BJ_EPS, warm_start=True, device="cpu"):
        """Full pipeline for one replicate: select lambda via select_lambda
        using a REDUCED training budget (search_outer_iter alternations x
        search_epochs each -- fitting a full DNN alternation at every
        lambda candidate with the FULL budget would multiply total
        training cost by len(lambda_seq)), then refit at the chosen lambda
        with the full budget."""
        def fit_fn(lam):
            out = fit_dnn_bj(X_train, Z_train, time_train, status_train, lam,
                              epochs_per_outer=search_epochs, max_outer_iter=search_outer_iter,
                              maxiter=maxiter, eps=eps, warm_start=warm_start, device=device)
            return out["beta"], out["g_pred_train"], out["y_star_train"]

        sel = select_lambda(fit_fn, X_train, lambda_seq, criterion=criterion)
        final = fit_dnn_bj(X_train, Z_train, time_train, status_train, sel["lambda_best"],
                            epochs_per_outer=final_epochs, max_outer_iter=final_outer_iter,
                            maxiter=maxiter, eps=eps, warm_start=warm_start, device=device)
        final["lambda_best"] = sel["lambda_best"]
        final["lambda_trace"] = sel["trace"]
        return final

# ============================================================
# aft_common.py
# Shared machinery for "A Penalized Deep Partially Linear Accelerated
# Failure Time Model", used by all three censoring-handling approaches
# (BJ, IPCW, Transformation): data generation, the SCAD solver, the
# Bernstein sieve basis, the DNN class, evaluation metrics, and
# lambda selection. Built from the paper's own equations (Sections 2-6),
# not a translation of the uploaded R/C++ code -- see aft_bj.py's module
# docstring for the specific, itemized departures (Bernstein rescaling,
# Xavier init, non-oracle lambda selection, etc.), all of which apply here
# too since this module is where those pieces actually live.
#
# aft_bj.py (Buckley-James / imputation approach) has its own, separate
# copies of several of these functions (scad_grad_desc, compute_metrics,
# the Bernstein basis, the DNN class) predating this module -- that
# duplication is intentional so the already-tested aft_bj.py/bj_simulation.py
# pair is not touched. aft_ipcw.py and aft_tran.py both import from here.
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
# Section 6 simulation design (identical to aft_bj.py -- see that file's
# docstring point-by-point for why the covariance base is 0.5 not the
# paper text's 0.2, etc.)
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# Section 6 simulation design (identical to aft_bj.py -- see that file's
# docstring point-by-point for why the covariance base is 0.5 not the
# paper text's 0.2, etc.)
# ----------------------------------------------------------------------
def g_linear(Z):
    x1, x2, x3, x4, x5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4]

    return (
        x1 / 2
        + x2 / 3
        + x3 / 4
        + x4 / 5
        + x5 / 6
        - 0.94
    )


# Case 2: Additive
def g_additive(Z):
    x1, x2, x3, x4, x5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4]

    return (
        x1**2 / 2
        + np.exp(x2) / 5
        + x3**3 / 10
        + 2 * np.log(x4 + 1) / 5
        + 3 * np.sqrt(x5) / 10     
        - 1.184
    )


# Case 3: Deep 1
# def g_deep1(Z):
#     x1, x2, x3, x4, x5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4]

#     return (
#         np.sqrt(x1 * x2) / 5
#         + x3**2 * x4 / 4
#         + np.log(x4 + 1) / 3
#         + np.exp(x5) / 2
#         - 1.91
#     )


# Case 4: Deep 2
def g_deep(Z):
    x1, x2, x3, x4, x5 = Z[:, 0], Z[:, 1], Z[:, 2], Z[:, 3], Z[:, 4]

    inner = (
        + np.exp(x1) / 2    
        + x1**2 * x2 / 4
        + np.log(x3**2 + 1) / 3
        +np.sqrt(x4 * x5) / 5        
    )

    return inner**2 / 5 - 0.515

_SCENARIOS = {
    1:  (g_linear,   500,  0.10, 0.002236),
    2:  (g_linear,   500,  0.45, 0.251796),
    3:  (g_linear,   1500, 0.10, 0.002068),
    4:  (g_linear,   1500, 0.45, 0.244515),
    5:  (g_additive, 500,  0.10, 0.002615),
    6:  (g_additive, 500,  0.45, 0.334370),
    7:  (g_additive, 1500, 0.10, 0.002236),
    8:  (g_additive, 1500, 0.45, 0.321542),
    # 9:  (g_deep1,    500,  0.10, 0.002418),
    # 10: (g_deep1,    500,  0.45, 0.334370),
    # 11: (g_deep1,    1500, 0.10, 0.002615),
    # 12: (g_deep1,    1500, 0.45, 0.309205),
    9: (g_deep,    500,  0.10, 0.003576),
    10: (g_deep,    500,  0.45, 0.529495),
    11: (g_deep,    1500, 0.10, 0.004181),
    12: (g_deep,    1500, 0.45, 0.524342),
}


def para_set(index):
    g, n, cen_rate, rate = _SCENARIOS[index]
    return dict(g=g, n=n, cen_rate=cen_rate, rate=rate)


LINEAR_DIM = 50
NONLINEAR_DIM = 5
NON_ZERO_BETA = 6
BETA_TRUE = np.array([0.5, 1, 1.5] * 2 + [0.0] * (LINEAR_DIM - NON_ZERO_BETA))
SIGMA = 0.5
TRAIN_FRAC, VALID_FRAC = 0.6, 0.2

DNN_NUM_LAYERS, DNN_NEURONS, DNN_DROPOUT = 2, 50, 0.2   # default architecture (used when
# hyperparameter search -- select_dnn_hyperparams -- is not requested)
DNN_LEARNING_RATE, DNN_WEIGHT_DECAY = 0.001, 0.01
DNN_EPOCHS = 100

# Hyperparameter search grid, Table 1 in Du, Wu, Tong & Zhao (2024),
# "Deep learning for regression analysis of interval-censored data"
DNN_PARAM_GRID = dict(
    num_layers=[1, 2, 3, 4, 5],
    neurons=[30, 50, 100, 150, 200],
    dropout=[0.0, 0.1, 0.2, 0.3, 0.4],
    learning_rate=[1e-5, 5e-5, 1e-4, 1e-3, 1e-2],
    epochs=[200, 300, 500, 800, 1000],
)
MAX_OUTER_ITER = 5
BERNSTEIN_DEGREE = 5


def data_gen(n, p, d, beta, g, sig, rate, rng=None):
    if d < 5:
        raise ValueError("d must be at least 5")
    rng = np.random.default_rng() if rng is None else rng
    idx = np.arange(p)
    cov = 0.5 ** np.abs(idx[:, None] - idx[None, :])
    X = rng.multivariate_normal(mean=np.zeros(p), cov=cov, size=n)

    Z = np.empty((n, d))
    Z[:, 0] = rng.normal(0.0, 1.0, n)
    Z[:, 1] = rng.normal(0.0, 1.0, n)
    Z[:, 2] = rng.normal(0.0, 1.0, n)
    Z[:, 3] = rng.uniform(0.0, 1.0, n)
    Z[:, 4] = rng.uniform(0.0, 1.0, n)
    if d > 5:
        Z[:, 5:] = rng.normal(0.0, 1.0, (n, d - 5))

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
# Generic Kaplan-Meier curve. Reused for TWO different purposes across the
# three methods:
#   - BJ (aft_bj.py): km_curve(time, status) estimates S_hat, the survival
#     function of the FAILURE time T.
#   - IPCW / Transformation (this module): km_curve(time, 1-status)
#     estimates G_hat, the survival function of the CENSORING time C --
#     exactly as the paper specifies ("Ghat(t) is obtained for the data
#     (ti, 1-delta_i)").
# ----------------------------------------------------------------------
def km_curve(time, status):
    """Kaplan-Meier survival curve S_hat(t)=P(T>t) at every unique time,
    right-continuous step function convention."""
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


def km_lookup(query_times, fit_time, fit_surv, side="right", floor=1e-3):
    """Evaluate a right-continuous KM step function (fit_time, fit_surv)
    at arbitrary query_times. side='right': S(t) includes any drop AT t
    (standard S(t)=P(T>t) convention). side='left': S(t-), the value just
    BEFORE any drop at t (used for censoring weights, so a subject's own
    censoring event at t doesn't zero out its own weight).
    Returns 1.0 for query times before the first observed time, and
    `floor` (not 0) once the curve has hit 0, to avoid division blow-ups
    in 1/S(t) downstream."""
    query_times = np.asarray(query_times, dtype=float)
    if len(fit_time) == 0:
        return np.ones_like(query_times)
    pos = np.searchsorted(fit_time, query_times, side=side)
    surv = np.concatenate(([1.0], fit_surv))[pos]   # surv[0]=1.0 covers pos==0 (before first observed time)
    return np.maximum(surv, floor)


# ----------------------------------------------------------------------
# SCAD penalty (Section 2) and its penalized weighted-LS solver (what
# Algorithm 2 solves; see aft_bj.py's docstring for why LLA + coordinate
# descent is used here instead of Algorithm 2's literal fixed-step GD).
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
# Harrell's C-index (Section 6, measure iii) and the full evaluation
# metrics bundle (measures i-iv, plus MeanAbsBias/Bias_support/RMSE --
# see aft_bj.py's docstring on the RE floor property).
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

    pred_risk = -X @ beta_est - nonpara_est
    C_index = harrell_c_index(time, status, pred_risk)

    RE_nonpar = np.sqrt(
        np.mean((nonpara_est - np.mean(nonpara_est) - nonpara_true) ** 2) / np.mean(nonpara_true ** 2)
    )

    return dict(Bias=bias, MeanAbsBias=MeanAbsBias, Bias_support=Bias_support, RMSE=RMSE,
                TPR=tpr, FPR=fpr, MS=int(np.sum(est_nz)), MC=int(fp + fn), L2=L2, RME=RME,
                C_index=C_index, RE_nonpar=RE_nonpar)


# ----------------------------------------------------------------------
# Bernstein tensor-product sieve basis, WITH the paper's own [0,1] domain
# rescaling built in (see aft_bj.py's docstring, point 1).
# ----------------------------------------------------------------------
def rate_based_bernstein_degree(n, r, nu=1.0 / 3.0):
    """
    Theory-motivated Bernstein degree, per both papers' own stated rate
    condition (sieve dimension = O(n^nu), 0 < nu < 1/2). Solves for the
    tensor-product degree m such that the TOTAL sieve dimension
    (m+1)^r ~= n^nu -- i.e. m = round(n^(nu/r)) - 1, clipped to >= 1.

    NOT the same as applying n^nu as the degree directly: that confuses
    "total sieve dimension" with "per-axis degree" and is only correct
    when r=1. At r=5 it would give m~8 (n=500) or m~11 (n=1500), i.e.
    (m+1)^5 = 59,049 or 248,832 basis functions -- checked directly,
    infeasible both computationally and statistically. This function
    solves for the degree that keeps the TOTAL dimension on the O(n^nu)
    rate instead.
    """
    m = round(n ** (nu / r)) - 1
    return max(m, 1)


def rate_centered_degree_grid(n, r, nu=1.0 / 3.0, width=1):
    """
    A degree_grid centered on rate_based_bernstein_degree(n, r, nu),
    e.g. width=1 gives [m0-1, m0, m0+1] (clipped to >= 1, duplicates
    removed) -- combines the theoretical rate (which scales sensibly with
    n, unlike a flat hardcoded grid) with BIC's ability to refine within
    that range using the actual data. This is what the driver scripts use
    for their default degree_grid instead of a fixed [1,2,3].
    """
    m0 = rate_based_bernstein_degree(n, r, nu)
    grid = sorted(set(max(m0 + d, 1) for d in range(-width, width + 1)))
    return grid


def fit_bernstein_domain(Z):
    Z = np.asarray(Z, dtype=float)
    return dict(c=Z.min(axis=0), u=Z.max(axis=0))


def _bernstein_1d(z01, m):
    k = np.arange(m + 1)
    coefs = comb(m, k)
    return coefs[None, :] * (z01[:, None] ** k[None, :]) * ((1 - z01[:, None]) ** (m - k[None, :]))


def bernstein_basis(Z, m, domain):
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
# Section 5: lambda selection via AIC/BIC/EBIC/GCV, computed from
# q_n(beta_hat, g_hat) of the FITTED model at each lambda candidate (not
# an oracle -- see aft_bj.py's docstring, point 3). Generic across all
# three censoring-handling methods: fit_fn(lam) just needs to return
# (beta, g_pred_train, y_target_train) for whatever that method's target
# happens to be (imputed y* for BJ, raw log(t) for IPCW, synthetic
# log(t-check) for Transformation).
# ----------------------------------------------------------------------
def _info_criteria(qn, dn, n, p):
    qn = max(qn, 1e-12)
    aic = n * np.log(qn) + 2 * dn
    bic = n * np.log(qn) + np.log(n) * dn
    ebic = n * np.log(qn) + (np.log(n) + np.log(p)) * dn
    gcv = qn / (1 - dn / n) ** 2 if dn < n else np.inf
    return dict(AIC=aic, BIC=bic, EBIC=ebic, GCV=gcv)


def select_lambda(fit_fn, X_train, lambda_seq, criterion="BIC", threshold=1e-4, dn_extra=0):
    """
    dn_extra : additional degrees-of-freedom added to every candidate's dn
        before computing AIC/BIC/EBIC/GCV -- e.g. the nominal dimension of
        a nonparametric sieve (Bernstein basis) held FIXED while lambda is
        searched. A constant dn_extra doesn't change which lambda gets
        selected for one fixed sieve size (it just shifts every
        candidate's criterion by the same amount), but it DOES matter when
        comparing criterion values ACROSS different sieve sizes -- see
        select_bernstein_degree_and_lambda, which is the reason this
        parameter exists.
    """
    n, p = X_train.shape
    trace = []
    for lam in lambda_seq:
        beta, g_pred, y_target = fit_fn(lam)
        resid = y_target - X_train @ beta - g_pred
        qn = 0.5 * np.mean(resid ** 2)
        dn = int(np.sum(np.abs(beta) > threshold)) + dn_extra
        crit = _info_criteria(qn, dn, n, p)
        trace.append(dict(lam=lam, beta=beta, g_pred=g_pred, y_target=y_target, dn=dn, **crit))

    best_per_criterion = {name: int(np.argmin([t[name] for t in trace])) for name in ["AIC", "BIC", "EBIC", "GCV"]}
    chosen = trace[best_per_criterion[criterion]]
    return dict(lambda_best=chosen["lam"], beta=chosen["beta"], g_pred_train=chosen["g_pred"],
                y_target_train=chosen["y_target"], trace=trace, best_per_criterion=best_per_criterion)


# ----------------------------------------------------------------------
# DNN architecture/training hyperparameter search -- Table 1 of Du, Wu,
# Tong & Zhao (2024), "Deep learning for regression analysis of
# interval-censored data": number of layers, neurons per layer, dropout
# rate, learning rate, and number of epochs are each searched over a
# candidate set (DNN_PARAM_GRID above), selected via held-out validation
# performance -- generic random search, torch-independent (fit_fn/eval_fn
# are supplied by the caller; see fit_dnn_weighted_tuned below for how the
# DNN methods use this).
# ----------------------------------------------------------------------
def select_dnn_hyperparams(fit_fn, eval_fn, param_grid=None, n_trials=10, rng=None, verbose=False):
    """
    Random search: a full grid search over DNN_PARAM_GRID is 5^5=3125
    combinations, far too many to fit once per simulation replicate;
    random search over a modest budget (n_trials) is the standard
    practical compromise.

    fit_fn(hp: dict) -> (beta, model)   -- fit on the training data with
        hyperparameter combination hp
    eval_fn(beta, model) -> float        -- held-out validation loss for
        that fit (lower is better)

    Returns (best_hp, trace) where trace lists every (hp, score) tried.
    """
    if param_grid is None:
        param_grid = DNN_PARAM_GRID
    rng = np.random.default_rng() if rng is None else rng
    keys = list(param_grid.keys())
    best_hp, best_score, trace = None, np.inf, []

    for t in range(n_trials):
        hp = {}
        for k in keys:
            choices = param_grid[k]
            v = choices[int(rng.integers(len(choices)))]
            if isinstance(v, np.integer):
                v = int(v)
            elif isinstance(v, np.floating):
                v = float(v)
            hp[k] = v
        beta, model = fit_fn(hp)
        score = eval_fn(beta, model)
        trace.append(dict(hp=hp, score=score))
        if verbose:
            print(f"    [hp search] trial {t + 1}/{n_trials}: {hp} -> {score:.4f}")
        if score < best_score:
            best_score, best_hp = score, hp

    return best_hp, trace


# ----------------------------------------------------------------------
# Section 3: DNN for the nonparametric part, Xavier normal weight init +
# zero bias init exactly as stated (see aft_bj.py's docstring, point 2).
# ----------------------------------------------------------------------
if _HAS_TORCH:
    class DNNRegressor(nn.Module):
        """K hidden layers of constant width (matches the hyperparameter
        grid in Du et al. 2024, Table 1: layers/neurons/dropout are each
        searched over a candidate set, with the SAME width used in every
        hidden layer)."""
        def __init__(self, input_dim, num_layers=2, neurons=50, dropout=0.2):
            super().__init__()
            layers = []
            in_dim = input_dim
            for _ in range(num_layers):
                layers += [nn.Linear(in_dim, neurons), nn.ReLU(), nn.Dropout(dropout)]
                in_dim = neurons
            layers += [nn.Linear(in_dim, 1)]
            self.net = nn.Sequential(*layers)
            self.apply(self._xavier_normal_init)

        @staticmethod
        def _xavier_normal_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

        def forward(self, z):
            return self.net(z)


    # ------------------------------------------------------------------
    # OPTIONAL, OFF BY DEFAULT: literal enforcement of the sparse-network
    # function class G(K,s,p,D) used in the theory (both this paper's
    # Section 2.2 and the original AFT paper's Section 3) -- NOT applied
    # anywhere by default; dropout + weight_decay are the practical
    # stand-ins actually used in both papers' own simulations. Pass
    # sparsity=dict(s=..., D=...) to fit_dnn_weighted /
    # fit_dnn_weighted_tuned to turn this on.
    #   - weight_clip: clamp every weight AND bias to [-1,1] after each
    #     optimizer step (enforces ||W_k||_inf <= 1).
    #   - magnitude_prune: zero out the smallest-magnitude weights/biases,
    #     network-wide, keeping only the top `s` by |value| (enforces
    #     sum ||W_k||_0 <= s). This is a single one-shot prune at the end
    #     of training, not the gradual/iterative pruning schedule used in
    #     Han et al. 2015 (cited by the new paper) -- iterative pruning
    #     usually recovers more accuracy but adds real complexity; one-shot
    #     is the standard simple baseline.
    #   - output_clip: clamp the network's output to [-D,D] (enforces
    #     ||g||_inf <= D).
    # ------------------------------------------------------------------
    def _weight_clip_(model, bound=1.0):
        with torch.no_grad():
            for p in model.parameters():
                p.clamp_(-bound, bound)

    def _magnitude_prune_(model, s):
        with torch.no_grad():
            all_params = [p for p in model.parameters()]
            flat = torch.cat([p.reshape(-1) for p in all_params])
            n_total = flat.numel()
            if s >= n_total:
                return   # budget already satisfied, nothing to prune
            threshold = torch.topk(flat.abs(), k=int(s), largest=True).values.min()
            for p in all_params:
                mask = p.abs() >= threshold
                p.mul_(mask)

    def _output_clip(g_out, D):
        return torch.clamp(g_out, -D, D)


    def _weighted_scad_loss_torch(x, beta_t, g_pred, y_t, w_t, lam, a=3.7):
        """0.5*mean(w*(y - X@beta - g_pred)^2) + SCAD_penalty(beta) [the
        penalty term is a constant w.r.t. the network's parameters, since
        beta is held fixed while training g -- included only so the
        reported loss matches the paper's penalized objective]."""
        beta_t = beta_t.reshape(-1, 1)
        g_pred = g_pred.reshape(-1, 1)
        y_t = y_t.reshape(-1, 1)
        w_t = w_t.reshape(-1, 1)
        linear_part = x @ beta_t
        mse = 0.5 * torch.mean(w_t * (y_t - linear_part - g_pred) ** 2)
        penalty = float(scad_penalty(beta_t.detach().cpu().numpy().reshape(-1), lam, a).sum())
        return mse + torch.tensor(penalty, dtype=x.dtype, device=x.device)


    def fit_dnn_weighted(X_train, Z_train, y_target, weight, lam,
                          num_layers=DNN_NUM_LAYERS, neurons=DNN_NEURONS, dropout=DNN_DROPOUT,
                          learning_rate=DNN_LEARNING_RATE, weight_decay=DNN_WEIGHT_DECAY,
                          epochs_per_outer=DNN_EPOCHS, max_outer_iter=MAX_OUTER_ITER,
                          warm_start=True, device="cpu", sparsity=None):
        """Alternating fit for a FIXED (y_target, weight) pair -- used by
        IPCW and Transformation. Simpler than BJ's alternation (aft_bj.py's
        fit_dnn_bj): y_target and weight never change between alternations,
        since there's no re-imputation step for these two methods -- only
        beta and g get updated.

        sparsity : dict or None, default None (off)
            If given, e.g. sparsity=dict(s=500, D=5.0), enforces the
            theoretical sparse-network class G(K,s,p,D) literally: weight
            clipping to [-1,1] after every optimizer step, one-shot
            magnitude pruning to `s` nonzero parameters at the end of each
            alternation's training, and output clamped to [-D,D]. Off by
            default -- see module notes on this being a theory-only
            device in practice (dropout/weight_decay are the standard
            practical stand-ins, used here when sparsity=None).
        """
        n, p = X_train.shape
        X_t = torch.tensor(X_train, dtype=torch.float32, device=device)
        Z_t = torch.tensor(Z_train, dtype=torch.float32, device=device)
        y_t = torch.tensor(y_target, dtype=torch.float32, device=device)
        w_t = torch.tensor(weight, dtype=torch.float32, device=device)

        beta = np.zeros(p)
        model, optimizer, g_pred = None, None, None
        for outer in range(max_outer_iter):
            if (not warm_start) or (model is None):
                model = DNNRegressor(Z_train.shape[1], num_layers, neurons, dropout).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

            beta_t = torch.tensor(beta, dtype=torch.float32, device=device)
            for _ in range(epochs_per_outer):
                model.train()
                optimizer.zero_grad()
                g_out = model(Z_t).reshape(-1)
                if sparsity is not None:
                    g_out = _output_clip(g_out, sparsity["D"])
                loss = _weighted_scad_loss_torch(X_t, beta_t, g_out, y_t, w_t, lam)
                loss.backward()
                optimizer.step()
                if sparsity is not None:
                    _weight_clip_(model, bound=1.0)

            if sparsity is not None:
                _magnitude_prune_(model, sparsity["s"])

            model.eval()
            with torch.no_grad():
                g_pred = model(Z_t).cpu().numpy().reshape(-1)
                if sparsity is not None:
                    g_pred = np.clip(g_pred, -sparsity["D"], sparsity["D"])

            resid = y_target - g_pred
            beta = scad_grad_desc(X_train, resid, weight, lam)

        return dict(model=model, beta=beta, g_pred_train=g_pred, sparsity=sparsity)


    def fit_dnn_weighted_tuned(X_train, Z_train, y_target, weight, lambda_seq,
                                criterion="BIC", search_outer_iter=2, search_epochs=20,
                                final_outer_iter=MAX_OUTER_ITER, final_epochs=DNN_EPOCHS,
                                warm_start=True, device="cpu", sparsity=None,
                                X_valid=None, Z_valid=None, y_target_valid=None, weight_valid=None,
                                search_hyperparams=False, param_grid=None, n_hp_trials=10,
                                hp_search_outer_iter=1, rng=None, verbose=False):
        """
        Full pipeline: (optionally) select DNN architecture hyperparameters
        (Table 1's grid, via select_dnn_hyperparams) using held-out
        validation loss, THEN select lambda (select_lambda, fitted-model
        information criteria on train) with the winning architecture, THEN
        a full-budget refit with both choices. Sequential, not jointly
        optimal -- tuning both at once is a much larger search and wasn't
        judged worth the added runtime here; tune architecture with a
        fixed mid-range lambda first, then tune lambda with the chosen
        architecture.

        search_hyperparams=True requires X_valid/Z_valid/y_target_valid/
        weight_valid: a held-out split evaluated with the SAME (y_target,
        weight) construction used for training (e.g. IPCW weights fit on
        TRAIN and applied to the validation split, not independently
        re-fit on it -- see aft_ipcw.fit_dnn_ipcw_tuned /
        aft_tran.fit_dnn_tran_tuned for how these are built and passed
        through).
        """
        chosen_hp = dict(num_layers=DNN_NUM_LAYERS, neurons=DNN_NEURONS, dropout=DNN_DROPOUT,
                          learning_rate=DNN_LEARNING_RATE, epochs=final_epochs)
        hp_trace = None

        if search_hyperparams:
            if any(v is None for v in (X_valid, Z_valid, y_target_valid, weight_valid)):
                raise ValueError("search_hyperparams=True requires X_valid, Z_valid, "
                                  "y_target_valid, and weight_valid")
            lam_for_search = float(np.median(lambda_seq))

            def fit_fn(hp):
                out = fit_dnn_weighted(X_train, Z_train, y_target, weight, lam_for_search,
                                        num_layers=hp["num_layers"], neurons=hp["neurons"],
                                        dropout=hp["dropout"], learning_rate=hp["learning_rate"],
                                        epochs_per_outer=hp["epochs"], max_outer_iter=hp_search_outer_iter,
                                        warm_start=warm_start, device=device, sparsity=sparsity)
                return out["beta"], out["model"]

            def eval_fn(beta, model):
                model.eval()
                with torch.no_grad():
                    Zv_t = torch.tensor(Z_valid, dtype=torch.float32, device=device)
                    g_valid = model(Zv_t).cpu().numpy().reshape(-1)
                resid = y_target_valid - X_valid @ beta - g_valid
                return float(0.5 * np.mean(weight_valid * resid ** 2))

            best_hp, hp_trace = select_dnn_hyperparams(fit_fn, eval_fn, param_grid=param_grid,
                                                         n_trials=n_hp_trials, rng=rng, verbose=verbose)
            chosen_hp.update(best_hp)

        def fit_fn_lambda(lam):
            out = fit_dnn_weighted(X_train, Z_train, y_target, weight, lam,
                                    num_layers=chosen_hp["num_layers"], neurons=chosen_hp["neurons"],
                                    dropout=chosen_hp["dropout"], learning_rate=chosen_hp["learning_rate"],
                                    epochs_per_outer=search_epochs, max_outer_iter=search_outer_iter,
                                    warm_start=warm_start, device=device, sparsity=sparsity)
            return out["beta"], out["g_pred_train"], y_target

        sel = select_lambda(fit_fn_lambda, X_train, lambda_seq, criterion=criterion)
        final = fit_dnn_weighted(X_train, Z_train, y_target, weight, sel["lambda_best"],
                                  num_layers=chosen_hp["num_layers"], neurons=chosen_hp["neurons"],
                                  dropout=chosen_hp["dropout"], learning_rate=chosen_hp["learning_rate"],
                                  epochs_per_outer=chosen_hp["epochs"], max_outer_iter=final_outer_iter,
                                  warm_start=warm_start, device=device, sparsity=sparsity)
        final["lambda_best"] = sel["lambda_best"]
        final["lambda_trace"] = sel["trace"]
        final["hyperparams"] = chosen_hp
        final["hp_trace"] = hp_trace
        return final


def _power_iteration_max_eigenvalue(A_apply, p, n_iter=50, rng=None):
    """Largest eigenvalue of a symmetric PSD matrix, given only a function
    A_apply(v) -> A@v (never forms the full p x p matrix). Used for the
    theta gradient-descent step size (Lipschitz constant of the quadratic
    loss). Needed because the exact route -- form Phi'Phi then
    np.linalg.eigvalsh -- is O(p^3): checked directly, at p=7776 (degree
    m=5, r=5 nonlinear covariates) this alone exceeds 60 seconds, PER
    replicate, before a single gradient step even runs. Power iteration
    stays O(n*p) per iteration and, checked directly against the exact
    value at a size where both are computable, matches to within floating
    point after 50 iterations (ratio 1.0000) while running in ~0.2s even
    at p=7776 -- so this isn't a looser approximation traded for speed,
    it converges to the same number, just without the cubic cost."""
    rng = np.random.default_rng() if rng is None else rng
    v = rng.normal(size=p)
    v /= np.linalg.norm(v)
    for _ in range(n_iter):
        w = A_apply(v)
        nw = np.linalg.norm(w)
        if nw < 1e-12:
            return 0.0
        v = w / nw
    return float(v @ A_apply(v))


def fit_bernstein_weighted(X_train, Z_train, y_target, weight, lam, m=BERNSTEIN_DEGREE,
                            max_outer_iter=MAX_OUTER_ITER, theta_steps_per_outer=15, domain=None):
    """Alternating fit for a FIXED (y_target, weight) pair with a
    Bernstein sieve for g -- used by IPCW and Transformation. theta is
    updated by a fixed, modest number of WEIGHTED gradient-descent steps
    per alternation (early stopping as regularization -- see aft_bj.py's
    docstring, point 4)."""
    if domain is None:
        domain = fit_bernstein_domain(Z_train)
    Phi = bernstein_basis(Z_train, m, domain)
    n, p_bern = Phi.shape
    w = np.asarray(weight, dtype=float)

    Xw_phi = Phi * w[:, None]
    L = _power_iteration_max_eigenvalue(lambda v: Phi.T @ (Xw_phi @ v) / n, p_bern)
    lr_theta = 1.0 / max(L, 1e-8)

    beta = np.zeros(X_train.shape[1])
    theta = np.zeros(p_bern)

    for outer in range(max_outer_iter):
        g_pred = Phi @ theta
        resid_beta = y_target - g_pred
        beta = scad_grad_desc(X_train, resid_beta, w, lam)

        r_theta = y_target - X_train @ beta
        for _ in range(theta_steps_per_outer):
            grad = -(Phi.T @ (w * (r_theta - Phi @ theta))) / n
            theta = theta - lr_theta * grad

    g_pred = Phi @ theta
    return dict(beta=beta, theta=theta, domain=domain, g_pred_train=g_pred)


def select_bernstein_degree_and_lambda(X_train, Z_train, y_target, weight, lambda_seq,
                                        degree_grid=None, criterion="BIC",
                                        search_outer_iter=2, final_outer_iter=MAX_OUTER_ITER,
                                        theta_steps_per_outer=15, threshold=1e-4, verbose=False):
    """
    Joint grid search over the Bernstein polynomial degree m AND the SCAD
    lambda, selecting the (m, lambda) pair minimizing `criterion`.

    For each candidate m, this reuses select_lambda across the full
    lambda_seq, passing dn_extra = (m+1)**r -- the NOMINAL dimension of
    the tensor-product Bernstein basis at that degree (r = number of
    nonlinear covariates). This matters: without it, a residual-only BIC
    would always prefer the LARGEST m in the grid, since more basis
    functions almost always fit the training data at least as well, and a
    bare count of nonzero-beta doesn't penalize that at all. Using the
    nominal sieve dimension as the nonparametric degrees-of-freedom is
    standard practice for BIC-based sieve/spline degree selection (e.g.
    Sun & Ding 2023, cited by both AFT papers here this project is built
    from) -- though it likely OVER-penalizes somewhat here, since theta is
    fit by early-stopped gradient descent (see aft_bj.py's docstring,
    point 4), not full unpenalized least squares, so the model's true
    effective complexity is lower than the nominal (m+1)^r suggests. No
    simple closed form exists for the effective df of an early-stopped
    fit, so the nominal dimension is used as the tractable standard
    choice -- if larger degrees never win despite visibly better RE in
    your own held-out checks, this is the first place to loosen.

    WARNING: the Bernstein tensor-product basis has (m+1)^r columns. This
    grows combinatorially fast in r. At r=5 (this project's
    NONLINEAR_DIM), m=3 alone is already 4^5=1024 basis columns; m=5 would
    be 6^5=7776. Keep degree_grid modest (default [1,2,3]) unless n is
    very large -- both for runtime and because dn_extra will swamp
    everything else in the BIC penalty once (m+1)^r approaches n.
    """
    if degree_grid is None:
        degree_grid = [1, 2, 3]

    r = Z_train.shape[1]
    domain = fit_bernstein_domain(Z_train)

    results_by_m = {}
    for m in degree_grid:
        p_bern = (m + 1) ** r

        def fit_fn(lam, _m=m, _domain=domain):
            out = fit_bernstein_weighted(X_train, Z_train, y_target, weight, lam, m=_m,
                                          max_outer_iter=search_outer_iter,
                                          theta_steps_per_outer=theta_steps_per_outer, domain=_domain)
            return out["beta"], out["g_pred_train"], y_target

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

    final = fit_bernstein_weighted(X_train, Z_train, y_target, weight, best_lambda, m=best_m,
                                    max_outer_iter=final_outer_iter,
                                    theta_steps_per_outer=theta_steps_per_outer, domain=domain)
    final["lambda_best"] = best_lambda
    final["degree_best"] = best_m
    final["degree_search_results"] = results_by_m
    return final


def fit_bernstein_weighted_tuned(X_train, Z_train, y_target, weight, lambda_seq,
                                  m=None, degree_grid=None, criterion="BIC",
                                  search_outer_iter=2, final_outer_iter=MAX_OUTER_ITER,
                                  theta_steps_per_outer=15, verbose=False):
    """
    If degree_grid is given (e.g. [1,2,3]), the Bernstein degree is ALSO
    selected via `criterion`, jointly with lambda -- see
    select_bernstein_degree_and_lambda. If degree_grid is None (default)
    the degree is held FIXED at m (defaulting to BERNSTEIN_DEGREE if m is
    also None) and only lambda is selected, exactly as before.
    """
    if degree_grid is not None:
        return select_bernstein_degree_and_lambda(X_train, Z_train, y_target, weight, lambda_seq,
                                                    degree_grid=degree_grid, criterion=criterion,
                                                    search_outer_iter=search_outer_iter,
                                                    final_outer_iter=final_outer_iter,
                                                    theta_steps_per_outer=theta_steps_per_outer,
                                                    verbose=verbose)

    if m is None:
        m = BERNSTEIN_DEGREE
    domain = fit_bernstein_domain(Z_train)

    def fit_fn(lam):
        out = fit_bernstein_weighted(X_train, Z_train, y_target, weight, lam, m=m,
                                      max_outer_iter=search_outer_iter,
                                      theta_steps_per_outer=theta_steps_per_outer, domain=domain)
        return out["beta"], out["g_pred_train"], y_target

    sel = select_lambda(fit_fn, X_train, lambda_seq, criterion=criterion)
    final = fit_bernstein_weighted(X_train, Z_train, y_target, weight, sel["lambda_best"], m=m,
                                    max_outer_iter=final_outer_iter,
                                    theta_steps_per_outer=theta_steps_per_outer, domain=domain)
    final["lambda_best"] = sel["lambda_best"]
    final["lambda_trace"] = sel["trace"]
    final["degree_best"] = m
    return final

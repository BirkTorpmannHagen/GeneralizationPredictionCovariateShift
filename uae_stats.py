"""Batch-level unsupervised-accuracy-estimation statistics on a softmax matrix.

Dependency-free (numpy/scipy only) so that both the GPU-side collector
(collect_softmax_stats.py) and offline analyses (experiments/label_shift.py) can use it.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def nuclear_norm(P):
    N, C = P.shape
    G = P.T @ P  # C x C, cheaper than an SVD of N x C
    eig = np.clip(np.linalg.eigvalsh(G), 0, None)
    return float(np.sqrt(eig).sum() / np.sqrt(min(N, C) * N))


def _labels_from_marginal(pi, n, rng):
    """n one-hot labels whose empirical distribution matches pi as closely as possible."""
    raw = pi * n
    counts = np.floor(raw).astype(int)
    rem = n - counts.sum()
    if rem > 0:
        frac = raw - counts
        # break ties randomly so no class is systematically favoured
        order = np.lexsort((rng.random(len(pi)), -frac))
        counts[order[:rem]] += 1
    return np.repeat(np.arange(len(pi)), counts)


def cot_costs(P, pi, rng):
    """Per-sample transport costs of the optimal plan between the confidence vectors P and one-hot labels drawn to
    match the source label marginal pi, with cost ||p - e_y||_inf (Lu et al., 2023)."""
    N, C = P.shape
    labels = _labels_from_marginal(pi, N, rng)
    order = np.argsort(-P, axis=1)
    top1 = order[:, 0]
    m1 = P[np.arange(N), top1]
    m2 = P[np.arange(N), order[:, 1]] if C > 1 else np.zeros(N)
    # ||p - e_y||_inf = max(1 - p_y, max_{c != y} p_c)
    other_max = np.where(top1[:, None] == np.arange(C)[None, :], m2[:, None], m1[:, None])
    cost_by_class = np.maximum(1.0 - P, other_max)  # N x C
    cost = cost_by_class[:, labels]                  # N x N
    r, c = linear_sum_assignment(cost)
    return cost[r, c]


def cot_error(P, pi, rng):
    """COT predicted error: W(P_pred, P_source_labels) with cost ||p - e_y||_inf (mean transport cost)."""
    return float(cot_costs(P, pi, rng).mean())


def cott_threshold(P_val, y_val, pi, rng):
    """COTT threshold (Lu et al., 2023, Sec. 3.2): the transport cost t on the labeled validation set such that the
    fraction of validation samples with cost >= t equals the validation error."""
    err = float((P_val.argmax(1) != y_val).mean())
    return float(np.quantile(cot_costs(P_val, pi, rng), 1.0 - err))


def cott_error(P, pi, t, rng):
    """COTT predicted error: fraction of samples whose transport cost is at least the validation threshold t."""
    return float((cot_costs(P, pi, rng) >= t).mean())


# ----------------------------------------------------------------------------
# Temperature scaling (Guo et al., 2017), fitted on labeled in-distribution validation logits
# ----------------------------------------------------------------------------
def softmax_t(Z, T=1.0):
    Z = np.asarray(Z, dtype=np.float64) / T
    Z = Z - Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def fit_temperature(Z, y):
    """Scalar temperature minimising the negative log-likelihood of labels y under softmax(Z / T)."""
    from scipy.optimize import minimize_scalar
    Z = np.asarray(Z, dtype=np.float64)
    y = np.asarray(y, dtype=int)

    def nll(log_t):
        z = Z / np.exp(log_t)
        m = z.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(z - m).sum(1))
        return float((lse - z[np.arange(len(y)), y]).mean())
    res = minimize_scalar(nll, bounds=(-3.0, 4.0), method="bounded")
    return float(np.exp(res.x))


# ----------------------------------------------------------------------------
# MaNo (Xie et al., NeurIPS 2024): entry-wise L_p norm of the normalized logit matrix
# ----------------------------------------------------------------------------
MANO_P = 4
MANO_ETA = 5.0


def mano_phi(Z):
    """Selection criterion: mean negative log-softmax over all N*K entries (proportional, up to a
    constant, to the average KL divergence from the uniform distribution to the predictions)."""
    Z = np.asarray(Z, dtype=np.float64)
    m = Z.max(1, keepdims=True)
    lse = m + np.log(np.exp(Z - m).sum(1, keepdims=True))
    return float(-(Z - lse).mean())


def mano(Z, p=MANO_P, eta=MANO_ETA, mode="auto"):
    """MaNo score of a batch of logits Z [N, K]; higher => higher accuracy.

    S = ( 1/(N K) * sum_{i,k} sigma(z_i)_k^p )^(1/p), with sigma(z) = v(z) / ||v(z)||_1 and
    v = exp (softmax) if Phi(Z) > eta, else the 2nd-order Taylor polynomial v(z) = 1 + z + z^2/2
    (always positive). mode = "auto" (paper default, chosen per batch), "softmax" or "taylor".
    """
    Z = np.asarray(Z, dtype=np.float64)
    if mode == "auto":
        mode = "taylor" if mano_phi(Z) <= eta else "softmax"
    if mode == "taylor":
        v = 1.0 + Z + 0.5 * Z ** 2
    elif mode == "softmax":
        v = np.exp(Z - Z.max(1, keepdims=True))
    else:
        raise ValueError(mode)
    Q = v / v.sum(1, keepdims=True)
    return float(np.mean(Q ** p) ** (1.0 / p))


# ----------------------------------------------------------------------------
# Dispersion score (Xie et al., NeurIPS 2023): inter-class dispersion of penultimate features
# ----------------------------------------------------------------------------
def dispersion(H, yhat, K=None):
    """Dispersion score of a batch: log( sum_j m_j ||mu_bar - mu_j||^2 / (k - 1) ), where the
    clusters j are the predicted classes yhat, mu_j their feature centroids, m_j their sizes and
    mu_bar the mean feature of the batch (Eq. 4 of Xie et al. 2023; raw features, as in their
    Algorithm 1). k is the number of classes of the model (K) if given, else the number of
    predicted classes present. Higher => higher accuracy."""
    H = np.asarray(H, dtype=np.float64)
    yhat = np.asarray(yhat)
    mu = H.mean(0)
    cls, inv, m = np.unique(yhat, return_inverse=True, return_counts=True)
    sums = np.zeros((len(cls), H.shape[1]))
    np.add.at(sums, inv, H)
    cent = sums / m[:, None]
    k = K if K is not None else len(cls)
    num = float((m * ((cent - mu) ** 2).sum(1)).sum())
    return float(np.log(max(num, 1e-12) / max(k - 1, 1)))


def projection_matrix(d, k=256, seed=0):
    """Seeded Gaussian random projection R [d, k] with E||xR||^2 = ||x||^2 (Johnson-Lindenstrauss),
    used to store compact per-sample features for offline re-batching. Squared distances, and
    hence the Dispersion score's between-class term, are preserved in expectation."""
    return np.random.default_rng(seed).standard_normal((d, k)) / np.sqrt(k)


def mlls_weights(P, pi, pi_pred=None, iters=200, tol=1e-7):
    """Label marginal of a batch under the label-shift assumption, by maximum likelihood (EM of Saerens et al., 2002;
    MLLS in Alexandari et al., 2020; Garg et al., 2020). P: calibrated source posteriors [N, C] of the batch; pi: source
    label marginal; pi_pred: mean posterior on source data. Returns the estimated target marginal [C]. The EM runs
    against pi_pred, as Alexandari et al. prescribe: with the label frequencies in its place the source data are not a
    fixed point unless the posteriors are calibrated per class, and the estimate collapses onto a rare class that the
    classifier over-predicts. The importance weights it finds are then applied to pi. Unlike BBSE it needs no inverse of
    a confusion matrix and stays defined on batches that are smaller than the number of classes."""
    true_pi = np.asarray(pi, dtype=np.float64)
    pi = true_pi if pi_pred is None else np.asarray(pi_pred, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    sup = pi > 0   # classes without source mass have no defined importance weight and keep zero mass
    ratio_den = np.where(sup, pi, 1.0)
    w = pi / pi.sum()
    for _ in range(iters):
        q = P * np.where(sup, w / ratio_den, 0.0)[None, :]
        q /= np.clip(q.sum(1, keepdims=True), 1e-300, None)
        new = q.mean(0)
        new /= max(new.sum(), 1e-300)
        if np.abs(new - w).sum() < tol:
            w = new
            break
        w = new
    w = np.where(sup, w / ratio_den, 0.0) * true_pi   # importance weights applied to the source label marginal
    return w / max(w.sum(), 1e-300)


BBSE_LAMBDA = 1e-4   # ridge weight of the regularised estimator, fixed in advance


def bbse_fit(P_val, y_val, lam=BBSE_LAMBDA):
    """Black-box shift estimation (Lipton et al., 2018) in its regularised form (Azizzadenesheli et al., 2019): the
    importance weights w solve C w = mu, with C[i, j] = P(prediction = i, label = j) on source validation data and mu
    the distribution of the predictions on the batch. The ridge term pulls w towards 1 (no label shift), which keeps
    the solution defined when C is singular (classes without validation inputs) and stable on small batches.
    Returns (A, c) with w = A mu + c."""
    K = P_val.shape[1]
    C = np.zeros((K, K))
    np.add.at(C, (P_val.argmax(1), np.asarray(y_val, dtype=int)), 1.0 / len(y_val))
    G = np.linalg.pinv(C.T @ C + lam * np.eye(K))
    return G @ C.T, lam * G.sum(1)


def bbse_weights(P, fit, pi):
    """Label marginal of a batch estimated by regularised BBSE: clipped importance weights times the source marginal."""
    A, c = fit
    mu = np.bincount(P.argmax(1), minlength=len(pi)) / len(P)
    q = np.clip(A @ mu + c, 0.0, None) * pi
    return q / q.sum() if q.sum() > 0 else np.asarray(pi, dtype=float)


GDSCORE_T, GDSCORE_P = 0.5, 0.3   # defaults of the reference implementation (confidence threshold, norm type)


def gdscore(P, H, rng, t=GDSCORE_T, p=GDSCORE_P):
    """GdScore (Xie et al., TMLR 2025): norm of the gradient of the cross-entropy loss with respect to the weights of
    the classification layer, on a batch with pseudo-labels (the predicted class where the confidence is at least t,
    a uniformly random class otherwise). For a linear head the gradient is (P - Y)^T H / N with Y the one-hot
    pseudo-labels and H the head inputs. H here is the stored random projection of the head inputs, which preserves the
    Frobenius norm of the gradient in expectation but not its L_p norm for p < 1, so this is an approximation of the
    published score; the model is also kept in evaluation mode."""
    P = np.asarray(P, dtype=np.float64)
    N, C = P.shape
    pseudo = P.argmax(1)
    low = P.max(1) < t
    pseudo[low] = rng.integers(0, C, int(low.sum()))
    R = P.copy()
    R[np.arange(N), pseudo] -= 1.0
    G = np.abs(R.T @ np.asarray(H, dtype=np.float64)) / N
    return float((G ** p).sum() ** (1.0 / p))

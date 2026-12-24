import numpy as np
from scipy import stats


def two_means_explained(s):
    """Share of variance explained when N(0, 1) is cut at s into two groups:
    h(s) = phi(s)^2 / (Phi(s) (1 - Phi(s)))   (theory.md, eq. 1.4)."""
    s = np.asarray(s, dtype=float)
    return stats.norm.pdf(s) ** 2 / (stats.norm.cdf(s) * stats.norm.sf(s))


def lloyd_max(K, tol=1e-13, max_iter=100000):
    """Best K-level quantiser of N(0, 1), found with Lloyd's iteration.
    Returns the centres, the thresholds and the distortion E (X - c(X))^2
    (so the explained share is 1 - distortion)."""
    # Start from the quantiles. The centre of a cell (a, b) is
    # E[X | a < X < b] = (phi(a) - phi(b)) / (Phi(b) - Phi(a)).
    centres = stats.norm.ppf((np.arange(K) + 0.5) / K)
    for _ in range(max_iter):
        cuts = np.concatenate([[-np.inf], (centres[:-1] + centres[1:]) / 2, [np.inf]])
        mass = stats.norm.cdf(cuts[1:]) - stats.norm.cdf(cuts[:-1])
        new_centres = (stats.norm.pdf(cuts[:-1]) - stats.norm.pdf(cuts[1:])) / mass
        converged = np.max(np.abs(new_centres - centres)) < tol
        centres = new_centres
        if converged:
            break

    cuts = np.concatenate([[-np.inf], (centres[:-1] + centres[1:]) / 2, [np.inf]])
    mass = stats.norm.cdf(cuts[1:]) - stats.norm.cdf(cuts[:-1])
    distortion = 1.0 - float(np.sum(mass * centres ** 2))
    return centres, cuts[1:-1], distortion


def equicorr(d, rho):
    """d x d correlation matrix with rho everywhere off the diagonal."""
    return (1 - rho) * np.eye(d) + rho * np.ones((d, d))

class Population:
    """One population without clusters (Gaussian, Student or lognormal),
    with a sampler and its exact log-density."""
    def __init__(self, kind, d, rho=0.5, nu=4.0):
        self.kind = kind
        self.d = d
        self.nu = nu
        self.S = equicorr(d, rho)
        self.L = np.linalg.cholesky(self.S)

    def sample(self, n, rng):
        z = rng.standard_normal((n, self.d)) @ self.L.T
        if self.kind == "gaussian":
            return z
        if self.kind == "student":
            w = rng.chisquare(self.nu, size=(n, 1)) / self.nu
            return z / np.sqrt(w)
        if self.kind == "lognormal":
            return np.exp(z)
        raise ValueError(self.kind)

    def logpdf(self, x):
        zero = np.zeros(self.d)
        if self.kind == "gaussian":
            return stats.multivariate_normal(zero, self.S).logpdf(x)
        if self.kind == "student":
            return stats.multivariate_t(zero, self.S, df=self.nu).logpdf(x)
        if self.kind == "lognormal":
            y = np.log(x)
            return stats.multivariate_normal(zero, self.S).logpdf(y) - y.sum(axis=1)
        raise ValueError(self.kind)

def n_params_full(K, d):
    """Number of parameters of a K-component full-covariance GMM in dimension d."""
    return (K - 1) + K * d + K * d * (d + 1) // 2

def standardise(x):
    """z-scores, and sum_j log(sd_j) which is needed to correct log-densities:
    log g_z(z) = log g(x) + sum_j log(sd_j)."""
    m, s = x.mean(axis=0), x.std(axis=0)
    return (x - m) / s, float(np.log(s).sum())

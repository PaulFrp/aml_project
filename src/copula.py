import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression


def spearman_midrank(X):
    ranks = np.apply_along_axis(stats.rankdata, 0, X)
    return np.corrcoef(ranks.T)


def nearest_correlation(R, floor=1e-6):
    values, vectors = np.linalg.eigh((R + R.T) / 2)
    R = (vectors * np.maximum(values, floor)) @ vectors.T
    d = np.sqrt(np.diag(R))
    return R / np.outer(d, d)


def assign_by_rank(sorted_columns, z):
    out = np.empty(z.shape)
    for j, values in enumerate(sorted_columns):
        order = np.argsort(z[:, j], kind="stable")
        out[order, j] = values
    return out


def count_modes(x, h, grid=2048):
    edges = np.linspace(x.min() - 4 * h, x.max() + 4 * h, grid + 1)
    counts, _ = np.histogram(x, edges)
    dx = edges[1] - edges[0]
    half = int(np.ceil(4 * h / dx))
    kernel = stats.norm.pdf(np.arange(-half, half + 1) * dx / h)
    density = np.convolve(counts, kernel, mode="same")
    slope = np.diff(density)
    signs = np.sign(slope[np.abs(slope) > 1e-12 * density.max()])
    return int(np.sum((signs[:-1] > 0) & (signs[1:] < 0)))


def critical_bandwidth(x, tol=1e-3):
    x = np.asarray(x, dtype=float)
    low, high = 1e-4 * x.std(), 2.0 * x.std()
    while count_modes(x, high) > 1:
        high *= 2
    while high - low > tol * x.std():
        mid = (low + high) / 2
        if count_modes(x, mid) > 1:
            low = mid
        else:
            high = mid
    return high


def smoothed_sample(x, h, n, rng, low=-np.inf, high=np.inf):
    x = np.asarray(x, dtype=float)
    m, var = x.mean(), x.var()
    y = rng.choice(x, n) + h * rng.standard_normal(n)
    y = m + (y - m) / np.sqrt(1 + h ** 2 / var)
    for _ in range(5):
        y = np.where(y < low, 2 * low - y, y)
        y = np.where(y > high, 2 * high - y, y)
    return y


def silverman_test(x, B=99, seed=None):
    rng = np.random.default_rng(seed)
    h = critical_bandwidth(x)
    h_boot = [critical_bandwidth(smoothed_sample(x, h, len(x), rng)) for _ in range(B)]
    return h, float((1 + np.sum(np.array(h_boot) >= h)) / (B + 1))


def monotone_pmf(counts):
    k = np.arange(1, int(counts.index.max()) + 1)
    p = counts.reindex(k, fill_value=0).to_numpy(dtype=float)
    p = p / p.sum()
    q = IsotonicRegression(increasing=False, y_min=0).fit_transform(k, p)
    return pd.Series(q / q.sum(), index=k)


def to_log_scale(col, x):
    if col == "recency":
        return np.log(x + 7.0)
    return np.log(x)


def from_log_scale(col, z):
    if col == "recency":
        return np.exp(z) - 7.0
    return np.exp(z)


def log_scale_bounds(col):
    if col == "recency":
        return np.log(7.0), np.log(372.0)
    return -np.inf, np.inf


class GaussianCopula:
    def __init__(self, version="E"):
        self.version = version

    def fit(self, df, calibrate=True, M=40, tol=0.002, max_iter=30, seed=12345):
        self.columns = list(df.columns)
        self.n = len(df)
        self.sorted_values = {c: np.sort(df[c].to_numpy()) for c in self.columns}
        if self.version == "S":
            self.fit_smooth_marginals()

        self.rho_ = spearman_midrank(df.to_numpy(dtype=float))
        R = nearest_correlation(2 * np.sin(np.pi * self.rho_ / 6))

        self.calib_ = []
        if calibrate:
            rng = np.random.default_rng(seed)
            eps = rng.standard_normal((M, self.n, len(self.columns)))
            values = []
            for m in range(M):
                values.append([self.marginal_values(c, np.random.default_rng([seed, m, j]))
                               for j, c in enumerate(self.columns)])
            for _ in range(max_iter):
                L = np.linalg.cholesky(R)
                rho_fake = np.mean([spearman_midrank(assign_by_rank(values[m], eps[m] @ L.T))
                                    for m in range(M)], axis=0)
                error = self.rho_ - rho_fake
                self.calib_.append(float(np.abs(error).max()))
                if self.calib_[-1] < tol:
                    break
                R = nearest_correlation(R + error)
        self.R_ = R
        return self

    def fit_smooth_marginals(self):
        self.bandwidth = {}
        self.pmf = {}
        for c in self.columns:
            x = self.sorted_values[c]
            if c == "frequency":
                self.pmf[c] = monotone_pmf(pd.Series(x).value_counts())
            else:
                self.bandwidth[c] = critical_bandwidth(to_log_scale(c, x))

    def marginal_values(self, col, rng):
        x = self.sorted_values[col]
        if self.version == "E":
            return x
        if col == "frequency":
            pmf = self.pmf[col]
            return np.sort(rng.choice(pmf.index.to_numpy(), size=self.n, p=pmf.to_numpy()))
        low, high = log_scale_bounds(col)
        z = smoothed_sample(to_log_scale(col, x), self.bandwidth[col], self.n, rng, low, high)
        return np.sort(from_log_scale(col, z))

    def latent(self, n, rng):
        return rng.multivariate_normal(np.zeros(len(self.columns)), self.R_, size=n)

    def sample(self, rng, z=None):
        if z is None:
            z = self.latent(self.n, rng)
        values = [self.marginal_values(c, rng) for c in self.columns]
        fake = pd.DataFrame(assign_by_rank(values, z), columns=self.columns)
        # Integer columns (frequency) stay integers
        for c in self.columns:
            if np.issubdtype(self.sorted_values[c].dtype, np.integer):
                fake[c] = fake[c].round().astype(np.int64)
        return fake

    def planted_latent(self, n, rng, delta, pi):
        values, vectors = np.linalg.eigh(self.R_)
        shift = delta * np.sqrt(values[-1]) * vectors[:, -1]
        z = self.latent(n, rng)
        in_group = rng.random(n) < pi
        z[in_group] += shift
        return z, in_group

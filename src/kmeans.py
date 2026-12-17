# kmeans.py - k-means: serial NumPy, MPI (same idea as Lab 2) and scikit-learn.
import numpy as np


def init_plus_plus(x, k, seed=42):
    """k-means++ start, done once on rank 0, so every version starts the same."""
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d2 = np.min(((x[:, None, :] - np.array(c)[None]) ** 2).sum(2), axis=1)
        c.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    return np.array(c)


def local_step(x, c):
    """Nearest centroid for each point -> per cluster [sum of x (3 values), count]."""
    label = ((x[:, None, :] - c[None]) ** 2).sum(2).argmin(1)
    k, d = c.shape
    s = np.zeros((k, d + 1))
    for j in range(k):
        m = x[label == j]
        s[j, :d], s[j, d] = m.sum(0), len(m)
    return s, label


def update(c, s):
    d = c.shape[1]
    new = c.copy()
    ok = s[:, d] > 0
    new[ok] = s[ok, :d] / s[ok, d:d + 1]
    return new


def serial_kmeans(x, c0, max_iter=100, tol=1e-8):
    c = c0.copy()
    for it in range(1, max_iter + 1):
        s, _ = local_step(x, c)
        new = update(c, s)
        moved = np.abs(new - c).max()
        c = new
        if moved < tol:
            break
    _, label = local_step(x, c)
    return c, label, it


def mpi_kmeans(comm, x_local, c0, max_iter=100, tol=1e-8):
    """Each rank has some points. Only K x 4 numbers are exchanged per iteration."""
    from mpi4py import MPI
    c = c0.copy()
    t_comm = 0.0
    for it in range(1, max_iter + 1):
        s, _ = local_step(x_local, c)
        t = MPI.Wtime()
        comm.Allreduce(MPI.IN_PLACE, s, op=MPI.SUM)     # every rank needs the new centroids
        t_comm += MPI.Wtime() - t
        new = update(c, s)
        moved = np.abs(new - c).max()                   # same value on every rank
        c = new
        if moved < tol:
            break
    _, label = local_step(x_local, c)
    return c, label, it, t_comm


def sklearn_kmeans(x, c0, max_iter=100):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=len(c0), init=c0, n_init=1, max_iter=max_iter,
                tol=0.0, algorithm="lloyd").fit(x)
    return km.cluster_centers_, km.labels_, km.n_iter_


def checksum(c):
    """Short fingerprint of the centroids (rounded), used to compare versions."""
    import hashlib
    rows = sorted(tuple(np.round(r, 4) + 0.0) for r in c)
    return hashlib.sha256(repr(rows).encode()).hexdigest()[:10]

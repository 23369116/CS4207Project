"""Worker functions for Task 5: non-determinism in the parallel solution (rubric criterion 5).

Same maths as workers.shard_gradient / bench_workers.shard_gradient_timed, with two changes
needed to *demonstrate* and *fix* non-determinism:

* the number of maths-library (BLAS) threads is a parameter instead of being fixed;
* the result carries its shard id, so results collected in completion order can be put
  back in shard order before they are added up.

Only NumPy and threadpoolctl are imported, so worker processes start quickly.
"""
import numpy as np
from threadpoolctl import threadpool_limits


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def shard_gradient(shard_id, out_dir, w, b, blas_threads=1):
    """Gradient sums of one shard's training rows, computed with `blas_threads` maths threads.

    Returns (shard_id, (G_w, G_b, loss_sum, n_k)).
    """
    with threadpool_limits(limits=blas_threads):
        X = np.load(f"{out_dir}/s{shard_id:02d}_train_X.npy")
        y = np.load(f"{out_dir}/s{shard_id:02d}_train_y.npy")
        p = sigmoid(X @ w + b)
        err = p - y
        p = np.clip(p, 1e-9, 1 - 1e-9)
        loss_sum = -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
        return shard_id, (X.T @ err, err.sum(), loss_sum, len(y))

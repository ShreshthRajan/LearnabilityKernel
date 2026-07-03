"""
Numerical verification of the Step-1 theory (T1, T2, Section-4 kernels).
Pure numpy. Each check prints PASS/FAIL with the numeric residual.
"""
import numpy as np

rng = np.random.default_rng(0)


def psd_sqrt(C):
    w, U = np.linalg.eigh(C)
    w = np.clip(w, 0, None)
    return (U * np.sqrt(w)) @ U.T


def svals(M):
    return np.sort(np.linalg.svd(M, compute_uv=False))[::-1]


# ---------- T1: weight-space isotropy != function-space isotropy ----------
def check_t1_square(n=8):
    A = rng.standard_normal((n, n)); C = A @ A.T          # random PSD
    Ch = psd_sqrt(C)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))      # orthogonal "Muon" update
    B = Q @ Ch
    err = np.max(np.abs(svals(B) - svals(Ch)))
    spread_Q = svals(Q)[0] / svals(Q)[-1]
    spread_C = svals(Ch)[0] / svals(Ch)[-1]
    ok = err < 1e-10
    print(f"[T1 square]   max|sigma(Q C^1/2) - sigma(C^1/2)| = {err:.2e}  "
          f"(cond(Q)={spread_Q:.2f}, cond(C^1/2)={spread_C:.2f})  -> {'PASS' if ok else 'FAIL'}")
    return ok


def check_t1_rect(m=5, n=8):
    A = rng.standard_normal((n, n)); C = A @ A.T
    Ch = psd_sqrt(C)
    U, _ = np.linalg.qr(rng.standard_normal((m, m)))
    Vfull, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V = Vfull[:, :m]
    Q = U @ V.T
    B = Q @ Ch
    fs = svals(B)[:m] ** 2
    eigC = np.sort(np.linalg.eigvalsh(C))[::-1]
    interlaces = (fs.max() <= eigC.max() + 1e-9) and (fs.min() >= eigC.min() - 1e-9)
    err = np.max(np.abs(np.sort(fs)[::-1] - np.sort(np.linalg.eigvalsh(V.T @ C @ V))[::-1]))
    ok = interlaces and err < 1e-10
    print(f"[T1 rect]     interlacing={interlaces}, |fs - eig(V^T C V)|={err:.2e}  -> {'PASS' if ok else 'FAIL'}")
    return ok


# ---------- Section 4: explicit kernel forms for a linear layer ----------
def jac_linear(x, m):
    n = x.shape[0]
    return np.kron(np.eye(m), x.reshape(1, n))            # I_m kron x^T, shape (m, m*n)


def check_sec4(m=3, n=6):
    x = rng.standard_normal(n); xp = rng.standard_normal(n)
    Jx, Jxp = jac_linear(x, m), jac_linear(xp, m)
    K_sgd = Jx @ Jxp.T
    err_sgd = np.max(np.abs(K_sgd - (x @ xp) * np.eye(m)))
    p = rng.uniform(0.2, 2.0, size=m * n)
    K_adam = Jx @ np.diag(p) @ Jxp.T
    P = p.reshape(m, n)
    K_adam_closed = np.diag([x @ (P[i] * xp) for i in range(m)])
    err_adam = np.max(np.abs(K_adam - K_adam_closed))
    ok = err_sgd < 1e-12 and err_adam < 1e-12
    print(f"[Sec4 SGD]    |K - (x.x')I| = {err_sgd:.2e}   "
          f"[Sec4 Adam] |K - diag(x^T diag(p_i) x')| = {err_adam:.2e}  -> {'PASS' if ok else 'FAIL'}")
    return ok


# ---------- T2: one-step loss drop = eta * rbar^T K^Phi rbar ----------
def check_t2(m=3, n=6, N=5, eta=1e-4):
    W = rng.standard_normal((m, n))
    X = rng.standard_normal((N, n)); Y = rng.standard_normal((N, m))

    def loss(Wm):
        R = X @ Wm.T - Y
        return 0.5 * np.sum(R * R)

    R = X @ W.T - Y
    rbar = R.reshape(-1)
    Jbar = np.vstack([jac_linear(X[a], m) for a in range(N)])
    g = Jbar.T @ rbar

    for name, Phi in [("I", np.eye(m * n)),
                      ("diag", np.diag(rng.uniform(0.2, 2.0, size=m * n)))]:
        K = Jbar @ Phi @ Jbar.T
        pred = -eta * (rbar @ K @ rbar)
        step = (Phi @ g).reshape(m, n)
        actual = loss(W - eta * step) - loss(W)
        rel = abs(actual - pred) / (abs(pred) + 1e-30)
        ok = rel < 1e-3
        print(f"[T2 Phi={name:>4}] pred={pred:.6e} actual={actual:.6e} rel.err={rel:.2e}  -> {'PASS' if ok else 'FAIL'}")

    K = Jbar @ Jbar.T
    w, U = np.linalg.eigh(K)
    null_dirs = U[:, w < 1e-8]
    if null_dirs.shape[1] > 0:
        r_null = null_dirs[:, 0]
        drop = -eta * (r_null @ K @ r_null)
        print(f"[T2 ker]      residual in ker(K): first-order drop = {drop:.2e}  -> "
              f"{'PASS' if abs(drop) < 1e-12 else 'FAIL'}  (dim ker = {null_dirs.shape[1]})")
    return True


if __name__ == "__main__":
    print("Verifying Step-1 theory numerically\n" + "-" * 60)
    check_t1_square()
    check_t1_rect()
    check_sec4()
    check_t2()
    print("-" * 60)

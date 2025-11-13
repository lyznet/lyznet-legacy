import numpy as np
import sympy as sp
import time
import lyznet
import torch


def build_constraints(h_sympy, symbols, tau=8, return_grad=False):
    symbols = tuple(symbols)

    # softmax expression (SymPy) and numpy function
    if len(h_sympy) == 1:
        h_softmax_sympy = h_sympy[0]
    else:
        h_softmax_sympy = (1.0 / tau) * sp.log(sum(sp.exp(tau * h) for h in h_sympy))

    # h_softmax_numpy = sp.lambdify(symbols, h_softmax_sympy, modules="numpy")

    _h = sp.lambdify(symbols, h_softmax_sympy, modules="numpy")
    
    def h_softmax_numpy(*args):
        if len(args) == 1:
            xi = np.asarray(args[0], dtype=float).ravel()
            return _h(*xi)
        return _h(*args)

    # exact h_max for plotting (scalar xi->float)
    h_np_funcs = [sp.lambdify(symbols, h, modules="numpy") for h in h_sympy]

    def h_numpy(xi):
        xi = np.asarray(xi, dtype=float).ravel()
        return float(np.max([fn(*xi) for fn in h_np_funcs]))

    if return_grad:
        grad_syms = [sp.diff(h_softmax_sympy, s) for s in symbols]
        grad_h_softmax_numpy = sp.lambdify(symbols, grad_syms, modules="numpy")
        return h_numpy, h_softmax_numpy, h_softmax_sympy, grad_h_softmax_numpy

    return h_numpy, h_softmax_numpy, h_softmax_sympy


def build_constrained_dynamics(system, h_sympy, factor=0.1):
    """
    Scale dynamics by multiplier = 1 - max_i h_i(x). If no constraints, multiplier = 1.

    Returns:
        f_numpy(*x) -> np.ndarray (n,)
        f_torch(X[N,n]) -> torch.Tensor [N,n]
    """
    symbols = tuple(system.symbolic_vars)

    # h list
    h_list = list(h_sympy) if isinstance(h_sympy, (list, tuple)) else [h_sympy]

    # base dynamics (no scaling baked in)
    f_base_syms = list(system.symbolic_f)
    f_base_numpy = sp.lambdify(symbols, sp.Matrix(f_base_syms), modules='numpy')
    f_base_torch_funcs = [sp.lambdify(symbols, fi, modules=[torch]) for fi in f_base_syms]

    # lambdas for constraints
    h_numpy_funcs = [sp.lambdify(symbols, hi, modules='numpy') for hi in h_list]
    h_torch_funcs = [sp.lambdify(symbols, hi, modules=[torch]) for hi in h_list]

    # NumPy wrapper (scalar inputs)
    def f_numpy(*args):
        import numpy as np
        F_base = np.array(f_base_numpy(*args), dtype=float).reshape(-1)
        if len(h_numpy_funcs) == 0:
            mult = 1.0
        else:
            h_vals = [float(hf(*args)) for hf in h_numpy_funcs]
            mult = 1.0 - max(h_vals)
        return factor * mult * F_base

    # Torch wrapper (batched inputs X[N, n])
    def f_torch(X):
        # base dynamics
        cols = []
        args = [X[:, i] for i in range(X.shape[1])]
        for fn in f_base_torch_funcs:
            v = fn(*args)
            if not torch.is_tensor(v):
                v = torch.as_tensor(v, dtype=X.dtype, device=X.device)
            if v.ndim == 0:
                v = v.expand(X.shape[0])
            cols.append(v)
        F_base = torch.stack(cols, dim=1)

        # multiplier = 1 - max_i h_i(x)
        if len(h_torch_funcs) == 0:
            mult = torch.ones((X.shape[0],), dtype=F_base.dtype, device=F_base.device)
        else:
            h_cols = []
            for hf in h_torch_funcs:
                hv = hf(*args)
                if not torch.is_tensor(hv):
                    hv = torch.as_tensor(hv, dtype=X.dtype, device=X.device)
                if hv.ndim == 0:
                    hv = hv.expand(X.shape[0])
                h_cols.append(hv)
            H = torch.stack(h_cols, dim=1)  # [N, k]
            h_max = torch.max(H, dim=1).values  # [N]
            mult = 1.0 - h_max

        return factor * mult.unsqueeze(1) * F_base

    return f_numpy, f_torch


def add_domain_constraints(h_list, symbols, domain):
    """
    domain: [[x1_min,x1_max], [x2_min,x2_max], ...]
    Adds: 1 + x_j - hi  and  1 - x_j + lo  for each dim.
    """
    symbols = tuple(symbols)
    out = list(h_list)
    for j, (lo, hi) in enumerate(domain):
        xj = symbols[j]
        out.append(1 + xj - hi)
        out.append(1 - xj + lo)
    return out


def make_halfspace_cut_at_cex(symbols, h_softmax_sympy, x_v,
                              angle_deg=0.1, eps=1e-3, ndigits=6):
    x = sp.Matrix(symbols)
    xv = np.asarray([float(v) for v in x_v], float)

    # gradient-based normal
    grad = np.array([float(sp.diff(h_softmax_sympy, s).subs(dict(zip(symbols, xv))))
                     for s in symbols], float)
    if np.linalg.norm(grad) < 1e-12:
        n = np.zeros(len(symbols)); n[0] = 1.0
    else:
        n = grad / np.linalg.norm(grad)

    # orthogonal direction
    if len(n) == 2:
        r = np.array([-n[1], n[0]])
    else:
        e1 = np.zeros_like(n); e1[0] = 1.0
        r = e1 - (e1 @ n)*n
        r /= (np.linalg.norm(r)+1e-12)

    th = np.deg2rad(angle_deg)
    n_new = n*np.cos(th) + r*np.sin(th)

    # # DEBUG: print normals
    # print(f"old normal n = {n}")
    # print(f"new normal n_new = {n_new}")

    b_new = float(n_new @ xv) - eps
    n_sym = sp.Matrix([round(v, ndigits) for v in n_new])
    h_new = sp.simplify(n_sym.dot(x) - round(b_new, ndigits) + 1)
    return h_new


def cegis_softmax_constraint(system, x_syms, domain, tau, h_sympy, 
                             max_iters=10, 
                             angle_deg=0.1, eps=1e-3, plot=False):
    """
    Counterexample-Guided Iterative Search (CEGIS) to refine a softmax constraint
    by adding half-space cuts until the CBF condition is verified.

    Args:
        system: ControlAffineSystem
        x_syms: tuple of sympy symbols (x1, x2, ...)
        domain: box domain [[x1_lo,x1_hi], [x2_lo,x2_hi], ...]
        tau: temperature parameter for softmax
        max_iters: max number of CEGIS iterations
        angle_deg: small tilt for each new half-space
        eps: inward shift to exclude the counterexample

    Returns:
        h_numpy, h_softmax_numpy, h_softmax_sympy
    """
    print('_' * 50)
    print("Counterexample-guided synthesis of feasible softmax barrier ...")

    # fixed domain constraints (added once)
    domain_faces = lyznet.add_domain_constraints(h_sympy, x_syms, domain)
    cuts = []

    # initial build + verify
    h_sympy = cuts + domain_faces
    h_numpy, h_softmax_numpy, h_softmax_sympy = lyznet.build_constraints(h_sympy, x_syms, tau=tau)
    verified, cex = lyznet.cbf_verifier(system, h_softmax_sympy)

    iter_count = 0
    if plot:
        lyznet.plot_V(system, 
                      model_path=f"{system.name}_cut_{iter_count}",
                      V_list=[h_softmax_numpy], c_lists=[[1]], 
                      h=h_numpy, surface_func=h_softmax_numpy)
    iter_count = 1

    while not verified and iter_count <= max_iters:
        print(f"Make halfspace cut at counterexample x* = {cex}")
        h_new = make_halfspace_cut_at_cex(
            x_syms, h_softmax_sympy, cex, angle_deg=angle_deg, eps=eps
        )
        cuts.append(h_new)

        h_sympy = cuts + domain_faces
        h_numpy, h_softmax_numpy, h_softmax_sympy = lyznet.build_constraints(
            h_sympy, x_syms, tau=tau
        )

        if plot:
            lyznet.plot_V(system, 
                          model_path=f"{system.name}_cut_{iter_count}",
                          V_list=[h_softmax_numpy], c_lists=[[1]], 
                          h=h_numpy, surface_func=h_softmax_numpy)

        verified, cex = lyznet.cbf_verifier(system, h_softmax_sympy)
        iter_count += 1

    if verified:
        print(f"[OK] CBF condition verified after {iter_count-1} cut(s).")
    else:
        print(f"[WARN] CBF condition not verified after {max_iters} cut(s).")

    return h_numpy, h_softmax_numpy, h_softmax_sympy


def sample_levelset(h_softmax_numpy, domain, level=1.0, 
                    n_points=1000, max_pair_trials=5000, 
                    n_bisect=36, seed=None, verbose=False):
    """
    Sample points on { x in R^d : h_softmax_numpy(x) = level }.

    h_softmax_numpy : callable from sympy.lambdify, e.g. h_softmax_numpy(x1,...,xd)
                      (must support NumPy arrays for broadcasting)
    domain          : list/array of [low, high] per dimension, shape (d,2)
    Returns: xb (n_points, d), vals (n_points,)
    """

    t0 = time.time()    
    rng = np.random.default_rng(seed)
    bounds = np.asarray(domain, dtype=float)
    assert bounds.ndim == 2 and bounds.shape[1] == 2
    d = bounds.shape[0]
    # low, high = bounds[:,0], bounds[:,1]

    pad = 0.2 * (bounds[:,1] - bounds[:,0])   
    low, high = bounds[:,0] - pad, bounds[:,1] + pad

    def eval_h_rows(X):  # X: (N,d)
        cols = [X[:, i] for i in range(d)]
        v = h_softmax_numpy(*cols)
        return np.asarray(v).reshape(-1)

    xb, vals = [], []
    got, trials = 0, 0
    max_trials_total = n_points * max_pair_trials

    while got < n_points and trials < max_trials_total:
        trials += 1
        u = rng.uniform(low, high)
        v = rng.uniform(low, high)

        hu = eval_h_rows(u[None, :])[0] - level
        hv = eval_h_rows(v[None, :])[0] - level

        # need a bracket (sign change) or exact hit
        if not (hu == 0.0 or hv == 0.0 or (hu < 0.0) ^ (hv < 0.0)):
            continue

        # ensure u is "inside" (hu<=0), v is "outside" (hv>=0)
        if hu > hv:
            u, v = v, u
            hu, hv = hv, hu

        if hu == 0.0:
            x_m = u.copy()
        elif hv == 0.0:
            x_m = v.copy()
        else:
            # bisection on t ∈ [0,1] for φ(t)=h(u+t(v-u))−level
            a, b = 0.0, 1.0
            for _ in range(n_bisect):
                m = 0.5 * (a + b)
                x_m = u + m * (v - u)
                hm = eval_h_rows(x_m[None, :])[0] - level
                if hm <= 0.0:
                    a = m
                else:
                    b = m

        xb.append(x_m[None, :])
        vals.append(eval_h_rows(x_m[None, :])[0])
        got += 1

    if got < n_points:
        raise RuntimeError(f"Got {got}/{n_points} boundary points; increase trials/resolution.")

    xb = np.vstack(xb).astype(np.float32)
    vals = np.array(vals, dtype=float)

    if verbose:
        elapsed = time.time() - t0
        err = np.abs(vals - level)
        print(f"sample_levelset_nd: n={xb.shape[0]}, time={elapsed:.3f}s")
        print(f"  mean |h-level|: {err.mean():.3e}")
        print(f"  max  |h-level|: {err.max():.3e}")
        print(f"  min  |h-level|: {err.min():.3e}")
        print(f"  std  |h-level|: {err.std():.3e}")

    return xb, vals


def seek_softmax_gradient(h_def, symbols, domain, tau=None, runs=10,
                          steps=1000, step0=0.1, beta=0.9,
                          tol=None, seed=None, pos_tol=1e-6):
    """
    Compute a stationary point of a softmax barrier. Prints a header once.
    - If any run reaches machine precision (grad_tol), print that result and return.
    - Otherwise, after all runs, print the best result (smallest gradient norm).
    """
    # ---- header ----
    print("_" * 56)
    print("Computing stationary points of the softmax barrier function h...")

    symbols = tuple(symbols)
    bounds = np.asarray(domain, dtype=np.float64)
    low, high = bounds[:, 0], bounds[:, 1]

    # Build per-term funcs if we got a list; else fallback to direct sympy grad
    per_term = None
    if isinstance(h_def, (list, tuple)):
        if tau is None:
            raise ValueError("tau must be provided when h_def is a list.")
        # Build softmax (not used for grad here, but keeps API consistent) 
        _, _, _ = build_constraints(h_def, symbols, tau=tau)
        # Per-term value + per-term gradient lambdas (matches your test) 
        h_np = [sp.lambdify(symbols, h, modules="numpy") for h in h_def]
        G_np = [sp.lambdify(symbols, [sp.diff(h, s) for s in symbols], modules="numpy") for h in h_def]
        per_term = (h_np, G_np)
    elif isinstance(h_def, sp.Expr):
        grad_syms = [sp.diff(h_def, s) for s in symbols]
        grad_fn_expr = sp.lambdify(symbols, grad_syms, modules="numpy")
    else:
        raise TypeError("h_def must be list/tuple of SymPy exprs or a SymPy expr.")

    _tol = np.finfo(np.float64).eps if tol is None else float(tol)

    def project_box(x):
        return np.minimum(np.maximum(x, low), high)

    def grad_at(x):
        x = np.asarray(x, dtype=np.float64)
        if per_term is not None:
            h_np, G_np = per_term
            s = np.array([fn(*x) for fn in h_np], dtype=np.float64)
            t = tau * s
            m = np.max(t)
            w = np.exp(t - m, dtype=np.float64)
            w /= w.sum()
            G = np.stack([np.asarray(Gi(*x), dtype=np.float64).ravel() for Gi in G_np], axis=0)
            return (w[:, None] * G).sum(axis=0)
        else:
            return np.asarray(grad_fn_expr(*x), dtype=np.float64).ravel()

    def gd(rng):
        x = rng.uniform(low, high).astype(np.float64)
        v = np.zeros_like(x)
        for k in range(steps):
            g = grad_at(x)
            nrm = np.linalg.norm(g)
            if nrm < _tol:
                return x, g, nrm, k + 1, "grad_tol"
            eta = step0 / np.sqrt(1.0 + k/200.0)  # same schedule as your test 
            v = beta * v + (1.0 - beta) * g
            x = project_box(x - eta * v)
        g = grad_at(x)
        return x, g, float(np.linalg.norm(g)), steps, "max_steps"

    rng = np.random.default_rng(seed)

    # Try runs; stop early if machine precision reached
    best = None
    for _ in range(int(runs)):
        res = gd(rng)
        if best is None or res[2] < best[2]:
            best = res
        if res[4] == "grad_tol":  # early success
            x, g, nrm, iters, reason = res
            print(f"Reached machine precision: ||grad|| = {nrm:.3e}, "
                  f"iters = {iters}, x = {x}")
            return

    # No machine-precision hit: report best across runs
    x, g, nrm, iters, reason = best
    print(f"Best across runs: ||grad|| = {nrm:.3e}, iters = {iters}, "
          f"reason = {reason}, x = {x}")

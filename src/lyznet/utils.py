import sympy
import dreal
import numpy
import torch
import random
import lyznet
import time 
import sys
import os
from z3 import *

from lyznet.neural_learner import evaluate_dynamics
from lyznet.neural_pi import get_controller_torch_from_Net
from lyznet.neural_pi import get_controller_expr_from_Net
from lyznet.neural_pi import get_closed_loop_f_expr

import scipy
from sympy import factorial, prod
from itertools import product
from sympy import symbols, diff


def tik():
    global _start_time
    _start_time = time.time()


def tok():
    global _start_time
    if _start_time is not None:
        elapsed_time = time.time() - _start_time
        print(f"Elapsed time: {elapsed_time:.4f} seconds.")
        _start_time = None
    else:
        print("Tik was not called before Tok.")


def find_ep(f, domain, method="symbolic", vars=None,
            num_attempts=10, tol=1e-6):
    """
    Find equilibria of dot{x} = f(x) within a box domain.

    Args:
        f: sympy.Matrix (n×1) or list of sympy exprs.
        vars: list/tuple of sympy symbols [x1, x2, ...].
        domain: list of [lo, hi] for each state.
        method: "symbolic" or "numerical".
        num_attempts: # random starts for numerical root finding.
        tol: de-dup tolerance for numerical roots.

    Returns:
        List[Dict[sympy.Symbol, number]] — always dicts keyed by vars.
        (Symbolic branch returns SymPy numbers; numerical returns floats.)
    """
    f = sympy.Matrix(f) if isinstance(f, list) else f

    # --- infer state symbols if not given ---
    if vars is None:
        free_syms = f.free_symbols
        if not free_syms:
            raise ValueError("Could not infer state symbols from f.")
        vars = sorted(list(free_syms), key=lambda s: s.name)
    else:
        vars = list(vars)

    def in_domain(vals):
        return all(lo <= v <= hi for v, (lo, hi) in zip(vals, domain))

    if method == "symbolic":
        try:
            sols = sympy.solve(f, vars, dict=True)
            if not sols:
                raise ValueError("No symbolic solutions.")
            eqs = []
            for sol in sols:
                pt = {v: sympy.nsimplify(sol[v], rational=True) for v in vars}
                vals = [float(pt[v]) for v in vars]  # for domain check only
                if in_domain(vals):
                    eqs.append(pt)
            return eqs
        except (NotImplementedError, ValueError) as e:
            print(f"Symbolic solving failed: {e}. Falling back to numerical. ({e})")
            method = "numerical"

    if method == "numerical":
        if domain is None:
            raise ValueError("Domain must be specified for numerical method.")
        f_num = sympy.lambdify(vars, f, modules="numpy")

        def wrapped_f_numeric(x):
            return numpy.squeeze(f_num(*x))

        eqs, seen = [], set()
        round_digits = int(max(0, -numpy.log10(tol)))
        for _ in range(num_attempts):
            x0 = numpy.array([numpy.random.uniform(lo, hi) for (lo, hi) in domain], dtype=float)
            sol = scipy.optimize.root(wrapped_f_numeric, x0)
            if sol.success:
                x = sol.x.astype(float)
                if in_domain(x):
                    key = tuple(numpy.round(x, round_digits))
                    if key not in seen:
                        seen.add(key)
                        eqs.append({v: float(val) for v, val in zip(vars, x)})
        return eqs

    raise ValueError("Method must be 'symbolic' or 'numerical'.")


def shift_system_to_origin(
    f, ep, g=None, u_ep=None, vars=None,
    zero_const=True, chop_tol=None
):
    """
    Shift around x=ep and optionally absorb constant u_ep.
    If zero_const=True, force f(0)=0 exactly.
    If chop_tol is a float, prune tiny Float coefficients |c|<chop_tol to 0.
    """
    def _chop(M):
        if chop_tol is None:
            return sympy.simplify(M)
        M = sympy.Matrix(M)
        repl = {a: sympy.Float(0) for a in M.atoms(sympy.Float)
                if abs(float(a)) < chop_tol}
        return sympy.simplify(M.xreplace(repl))

    f = sympy.Matrix(f) if not isinstance(f, sympy.MatrixBase) else f

    # infer vars
    if vars is None:
        free_syms = f.free_symbols
        if g is not None:
            free_syms |= sympy.Matrix(g).free_symbols
        if not free_syms:
            raise ValueError("Could not infer state symbols from f and g.")
        vars = sorted(list(free_syms), key=lambda s: s.name)
    else:
        vars = list(vars)

    # ep -> dict
    if isinstance(ep, dict):
        ep_map = {xi: sympy.nsimplify(ep[xi]) for xi in vars}
    else:
        if len(ep) != len(vars):
            raise ValueError("ep length must match number of state variables.")
        ep_map = {xi: sympy.nsimplify(val) for xi, val in zip(vars, ep)}

    # substitute x = z + ep  (reuse xi as z_i)
    subs_x = {xi: xi + ep_map[xi] for xi in vars}
    f_shifted = sympy.simplify(f.subs(subs_x))

    # optional pruning / zeroing constant
    if zero_const:
        f_shifted = sympy.simplify(f_shifted - f_shifted.subs({v: 0 for v in vars}))
    f_shifted = _chop(f_shifted)

    if g is None:
        return f_shifted

    g_mat = sympy.Matrix(g)
    if g_mat.shape[0] != f.shape[0]:
        raise ValueError("g must have the same number of rows as f.")
    g_shifted = sympy.simplify(g_mat.subs(subs_x))
    g_shifted = _chop(g_shifted)

    if u_ep is None:
        return f_shifted, g_shifted

    # build u_ep vector
    m = int(g_shifted.shape[1])
    if isinstance(u_ep, dict):
        u_vars = [sympy.symbols('u')] if m == 1 else list(sympy.symbols(f'u1:{m+1}'))
        u_vec = [sympy.nsimplify(u_ep[uj]) for uj in u_vars]
    elif isinstance(u_ep, (float, int, sympy.Expr)) and m == 1:
        u_vec = [sympy.nsimplify(u_ep)]
    else:
        u_list = list(u_ep)
        if len(u_list) != m:
            raise ValueError("u_ep length must match number of inputs.")
        u_vec = [sympy.nsimplify(val) for val in u_list]

    f_absorbed = sympy.simplify(f_shifted + g_shifted @ sympy.Matrix(u_vec))
    if zero_const:
        f_absorbed = sympy.simplify(f_absorbed - f_absorbed.subs({v: 0 for v in vars}))
    f_absorbed = _chop(f_absorbed)

    return f_absorbed, g_shifted


def scale_system(f, M=None, g=None, vars=None, simplify=True):
    """
    Scale system ẋ = f(x) (+ g(x)u) with per-state scaling factors M = [M1, M2, ...].

    Mapping: x_i = M_i * z_i  ⇒  ż = diag(1/M_i) * f(M_1 z_1, ..., M_n z_n)
    and, if g given, g̃(z) = diag(1/M_i) * g(M_1 z_1, ..., M_n z_n).

    Args:
        f : sympy.Matrix or list of sympy.Expr
        vars : optional list of sympy.Symbols (inferred from f,g if None)
        M : list/tuple of numbers, len = n
        g : optional sympy.Matrix (n×m)
        simplify : bool, simplify result

    Returns:
        f_scaled  if g is None
        (f_scaled, g_scaled)  otherwise
    """
    f = sympy.Matrix(f)
    if g is not None:
        g = sympy.Matrix(g)

    # --- infer vars if not given ---
    if vars is None:
        free_syms = f.free_symbols
        if g is not None:
            free_syms |= g.free_symbols
        if not free_syms:
            raise ValueError("Cannot infer state symbols from f and g.")
        vars = sorted(list(free_syms), key=lambda s: s.name)
    else:
        vars = list(vars)

    n = len(vars)
    if M is None or len(M) != n:
        raise ValueError("M must be a list of length equal to number of states.")
    if g is not None and g.shape[0] != n:
        raise ValueError("g must have same row count as f.")

    # substitution x_i = M_i * z_i
    z = [sympy.symbols(f"z{i+1}") for i in range(n)]
    subs_x = {xi: Mi * zi for xi, Mi, zi in zip(vars, M, z)}

    # compute scaled f and g
    Sx_inv = sympy.diag(*[1.0/Mi for Mi in M])
    f_scaled_tmp = Sx_inv * f.subs(subs_x)
    f_scaled = f_scaled_tmp.subs({zi: xi for xi, zi in zip(vars, z)})

    g_scaled = None
    if g is not None:
        g_scaled_tmp = Sx_inv * g.subs(subs_x)
        g_scaled = g_scaled_tmp.subs({zi: xi for xi, zi in zip(vars, z)})

    if simplify:
        f_scaled = sympy.simplify(f_scaled)
        if g_scaled is not None:
            g_scaled = sympy.simplify(g_scaled)

    return f_scaled if g is None else (f_scaled, g_scaled)


def find_ep_control_affine(
    f, g, x_vars=None,
    domain_x=None,
    domain_u=None,
    x_ep=None,
    u_ep=None,
    num_attempts=40,
    tol=1e-8,
):
    """
    Find one equilibrium for ẋ = f(x) + g(x) u.

    Returns:
        (x_ep, u_ep): both dicts keyed by symbols.
                      {} , {} if none found.
    """
    f = sympy.Matrix(f)
    G = sympy.Matrix(g)

    # --- infer state symbols if not given ---
    if x_vars is None:
        free_syms = f.free_symbols
        if g is not None:
            free_syms |= sympy.Matrix(g).free_symbols
        if not free_syms:
            raise ValueError("Could not infer state symbols from f and g.")
        x_vars = sorted(list(free_syms), key=lambda s: s.name)
    else:
        x_vars = list(x_vars)

    n = f.shape[0]
    if G.shape[0] != n:
        raise ValueError("g must have same row count as f.")
    m = int(G.shape[1])

    # infer u symbols from g's width
    u_vars = [sympy.symbols('u')] if m == 1 else list(sympy.symbols(f'u1:{m+1}'))

    # defaults
    if domain_x is None:
        domain_x = [[-10.0, 10.0] for _ in x_vars]
    if domain_u is None:
        domain_u = [[-10.0, 10.0] for _ in range(m)]

    def in_box(vals, box):
        return all(lo <= v <= hi for v, (lo, hi) in zip(vals, box))

    f_num = sympy.lambdify(x_vars, f, modules="numpy")
    G_num = sympy.lambdify(x_vars, G, modules="numpy")

    # ---- Mode A: fix x_ep -> solve u_ep (LSQ + clamp)
    if x_ep is not None:
        xv = [float(x_ep[x]) for x in x_vars] if isinstance(x_ep, dict) else list(map(float, x_ep))
        fx = numpy.atleast_1d(numpy.squeeze(f_num(*xv))).astype(float)    # (n,)
        Gx = numpy.array(G_num(*xv), dtype=float).reshape(n, m)           # (n,m)
        u_star, *_ = numpy.linalg.lstsq(Gx, -fx, rcond=None)
        lo = numpy.array([b[0] for b in domain_u], dtype=float)
        hi = numpy.array([b[1] for b in domain_u], dtype=float)
        u_star = numpy.minimum(numpy.maximum(u_star, lo), hi)
        res = fx + Gx @ u_star
        if numpy.linalg.norm(res) <= 1e-6 and in_box(xv, domain_x):
            return (
                {x: float(v) for x, v in zip(x_vars, xv)},
                {u: float(v) for u, v in zip(u_vars, u_star)},
            )
        return {}, {}

    # ---- Mode B: fix u_ep -> solve x_ep
    if u_ep is not None:
        if isinstance(u_ep, dict):
            u_vec = [float(u_ep[u]) for u in u_vars]
        elif isinstance(u_ep, (float, int)) and m == 1:
            u_vec = [float(u_ep)]
        else:
            u_vec = list(map(float, u_ep))
            if len(u_vec) != m:
                raise ValueError("u_ep length mismatch.")
        u_const = sympy.Matrix(u_vec)

        F = sympy.simplify(f + G @ u_const)
        F_num = sympy.lambdify(x_vars, F, modules="numpy")

        def residual_x(x):
            return numpy.squeeze(F_num(*x))

        for _ in range(num_attempts):
            x0 = numpy.array([numpy.random.uniform(lo, hi) for (lo, hi) in domain_x], dtype=float)
            sol = scipy.optimize.root(residual_x, x0)
            if sol.success:
                xv = sol.x.astype(float)
                if in_box(xv, domain_x):
                    fx = numpy.atleast_1d(numpy.squeeze(f_num(*xv))).astype(float)
                    Gx = numpy.array(G_num(*xv), dtype=float).reshape(n, m)
                    if numpy.linalg.norm(fx + Gx @ numpy.array(u_vec)) <= 1e-6:
                        return (
                            {x: float(v) for x, v in zip(x_vars, xv)},
                            {u: float(v) for u, v in zip(u_vars, u_vec)},
                        )
        return {}, {}

    # ---- Mode C: search using u(x) = -G(x)^+ f(x)
    def residual_with_lsq_u(x):
        fx = numpy.atleast_1d(numpy.squeeze(f_num(*x))).astype(float)
        Gx = numpy.array(G_num(*x), dtype=float).reshape(n, m)
        u_star, *_ = numpy.linalg.lstsq(Gx, -fx, rcond=None)
        lo = numpy.array([b[0] for b in domain_u], dtype=float)
        hi = numpy.array([b[1] for b in domain_u], dtype=float)
        u_star = numpy.minimum(numpy.maximum(u_star, lo), hi)
        return fx + Gx @ u_star

    for _ in range(num_attempts):
        x0 = numpy.array([numpy.random.uniform(lo, hi) for (lo, hi) in domain_x], dtype=float)
        sol = scipy.optimize.root(lambda x: numpy.squeeze(residual_with_lsq_u(x)), x0)
        if sol.success:
            xv = sol.x.astype(float)
            if in_box(xv, domain_x):
                fx = numpy.atleast_1d(numpy.squeeze(f_num(*xv))).astype(float)
                Gx = numpy.array(G_num(*xv), dtype=float).reshape(n, m)
                u_star, *_ = numpy.linalg.lstsq(Gx, -fx, rcond=None)
                lo = numpy.array([b[0] for b in domain_u], dtype=float)
                hi = numpy.array([b[1] for b in domain_u], dtype=float)
                u_star = numpy.minimum(numpy.maximum(u_star, lo), hi)
                if in_box(u_star, domain_u) and numpy.linalg.norm(fx + Gx @ u_star) <= 1e-6:
                    return (
                        {x: float(v) for x, v in zip(x_vars, xv)},
                        {u: float(v) for u, v in zip(u_vars, u_star)},
                    )
    return {}, {}


def validate_ep(f, x_ep, g=None, u_ep=None, x_vars=None, tol=1e-9):
    """
    Validate an equilibrium for either an autonomous or control-affine system.

    - Autonomous:  ẋ = f(x)
    - Control-affine:  ẋ = f(x) + g(x)u

    Args:
        f: sympy.Matrix or list of sympy.Expr
        x_vars: list/tuple of sympy Symbols [x1, x2, ...]
        x_ep: dict {xi: val} or list/tuple of floats
        g: optional sympy.Matrix (n×m)
        u_ep: optional scalar, list, or dict
        tol: residual tolerance

    Returns:
        (ok, residual_norm)
    """
    f = sympy.Matrix(f)

    # --- infer state symbols if not given ---
    if x_vars is None:
        free_syms = f.free_symbols
        if g is not None:
            free_syms |= sympy.Matrix(g).free_symbols
        if not free_syms:
            raise ValueError("Could not infer state symbols from f and g.")
        x_vars = sorted(list(free_syms), key=lambda s: s.name)
    else:
        x_vars = list(x_vars)

    # normalize x
    if isinstance(x_ep, dict):
        x_vals = [float(x_ep[v]) for v in x_vars]
    else:
        x_vals = list(map(float, x_ep))

    # build base f(x)
    if g is None or u_ep is None:
        F = f
    else:
        g = sympy.Matrix(g)
        m = int(g.shape[1])

        # normalize u
        if isinstance(u_ep, dict):
            u_vals = list(u_ep.values())
        elif isinstance(u_ep, (int, float)):
            u_vals = [float(u_ep)]
        else:
            u_vals = list(map(float, u_ep))

        F = f + g @ sympy.Matrix(u_vals)

    F_num = sympy.lambdify(x_vars, F, modules="numpy")
    res = numpy.atleast_1d(numpy.squeeze(F_num(*x_vals))).astype(float)
    nrm = float(numpy.linalg.norm(res))
    print(f"EP valid (residual<={tol}):", nrm <= tol, "| ||res|| =", nrm)
    return (nrm <= tol, nrm)


def build_normalized_dynamics(system):
    """
    Return f_normalized(x) = f(x) / (1 + ||f(x)||^2) as NumPy and Torch callables.

    Returns:
        f_numpy(*x) -> np.ndarray (n,)
        f_torch(X[N,n]) -> torch.Tensor [N,n]
    """
    symbols = tuple(system.symbolic_vars)
    f_syms = list(system.symbolic_f)

    # base dynamics
    f_base_numpy = sympy.lambdify(symbols, sympy.Matrix(f_syms), modules='numpy')
    f_base_torch_funcs = [sympy.lambdify(symbols, fi, modules=[torch]) for fi in f_syms]

    # NumPy wrapper (scalar inputs)
    def f_numpy(*args):
        import numpy as np
        F = np.array(f_base_numpy(*args), dtype=float).reshape(-1)
        denom = 1.0 + float(np.dot(F, F))
        return F / denom

    # Torch wrapper (batched inputs X[N, n])
    def f_torch(X):
        cols = []
        args = [X[:, i] for i in range(X.shape[1])]
        for fn in f_base_torch_funcs:
            v = fn(*args)
            if not torch.is_tensor(v):
                v = torch.as_tensor(v, dtype=X.dtype, device=X.device)
            if v.ndim == 0:
                v = v.expand(X.shape[0])
            cols.append(v)
        F = torch.stack(cols, dim=1)                 # [N, n]
        denom = 1.0 + (F * F).sum(dim=1)             # [N]
        return F / denom.unsqueeze(1)                # [N, n]

    return f_numpy, f_torch
    

def is_controllable(A, B):
    n = A.shape[0]
    controllability_matrix = B
    for _ in range(n - 1):
        controllability_matrix = numpy.hstack(
            (controllability_matrix, numpy.linalg.matrix_power(A, _ + 1) @ B)
            )
    # print("controllability_matrix:", controllability_matrix)
    return numpy.linalg.matrix_rank(controllability_matrix) == n


def is_stabilizable(A, B):
    n = A.shape[0]
    eigenvalues = numpy.linalg.eigvals(A)
    for val in eigenvalues:
        if numpy.real(val) >= 0:  # For continuous-time systems
            mat = numpy.hstack((val * numpy.eye(n) - A, B))
            if numpy.linalg.matrix_rank(mat) < n:
                return False
    return True


def numpy_to_torch(x, f_numpy): 
    N, _ = x.shape  
    result = f_numpy(*x.T.detach().numpy()).T
    # Check if result is a scalar or has less dimensions than expected
    if result.ndim == 2: 
        # constant functions are somehow lamdified improperly
        result = numpy.tile(result[numpy.newaxis, :, :], (N, 1, 1))
    # print("control input shape: ", result.shape)
    output = torch.tensor(result, dtype=torch.float32).transpose(1, 2)
    # print("control output: ", output)
    return output


def lambdify_matrix_torch(M, syms, xs):
    assert(isinstance(M, sympy.Matrix))
    
    # Lambdify each element for torch
    def eval_element(elem, args):
        func = sympy.lambdify(syms, elem, modules=[torch])
        return func(*args)

    # Assemble the tensor
    rows, cols = M.shape
    output = torch.empty(xs.shape[0], rows, cols, dtype=torch.float32)
    for i in range(rows):
        for j in range(cols):
            output[:, i, j] = eval_element(M[i, j], xs.T)

    return output


def set_random_seed(seed=123):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    numpy.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def check_cuda():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def bisection_glb(Check_bound, low, high, accuracy=1e-4):
    best = None
    # Try 'high' first
    if Check_bound(high) is None:
        return high
    while high - low > accuracy:
        mid = (low + high) / 2
        result = Check_bound(mid)
        if result:
            high = mid
        elif result is None:
            low = mid
            best = mid
            # print("Currently verified level: ", best)
    return best


def bisection_lub(Check_bound, low, high, accuracy=1e-4):
    best = None
    # Try 'low' first
    if Check_bound(low) is None:
        return low
    while high - low > accuracy:
        mid = (low + high) / 2
        result = Check_bound(mid)
        if result:
            low = mid
        elif result is None:
            high = mid
            best = mid
            # print("Currently verified level: ", best)
    return best


def sympy_to_dreal(expr, subs):
    if expr.is_Add:
        return sum(sympy_to_dreal(arg, subs) for arg in expr.args)
    elif expr.is_Mul:
        return sympy.prod(sympy_to_dreal(arg, subs) for arg in expr.args)
    elif expr.is_Pow:
        # return sympy_to_dreal(expr.base, subs)**int(expr.exp)
        return sympy_to_dreal(expr.base, subs) ** sympy_to_dreal(expr.exp, subs)
    elif expr.is_Function:
        # Handle the Abs function specifically
        if expr.func.__name__ == "Abs":
            return abs(sympy_to_dreal(expr.args[0], subs))
        else: 
            # handle generic functions
            func = getattr(dreal, expr.func.__name__, None)
            if func is not None:
                return func(*[sympy_to_dreal(arg, subs) for arg in expr.args])
            else:
                raise NotImplementedError(f"Function {expr.func.__name__}"
                                          " is not implemented in dreal")
    elif expr.is_Symbol:
        # Convert single symbols to dreal variables, then to dreal expressions
        if expr in subs:
            return dreal.Expression(subs[expr])
        else:
            raise ValueError(f"Symbol '{expr}' not found in subs dictionary.")        
    elif expr in subs:
        return subs[expr]
    else:
        return dreal.Expression(expr)


def sp_to_z3(expr, z3_vars):
    expr_str = str(expr)
    for i, z3_var in enumerate(z3_vars):
        expr_str = expr_str.replace(f'x{i+1}', str(z3_var))
    return eval(expr_str, {}, {'z3': z3})


def sympy_to_z3(expr, subs, func_subs=None, extra_constraints=None):
    """
    Convert a SymPy expression to a Z3 expression.

    Args:
    - expr: A SymPy expression.
    - subs: A dictionary mapping SymPy symbols to Z3 variables.
    - func_subs: A dictionary mapping SymPy function expressions to Z3 variables.
    - extra_constraints: A list to collect additional constraints (e.g., s ∈ [-1,1]).
    """
    import z3
    if func_subs is None:
        func_subs = {}
    if extra_constraints is None:
        extra_constraints = []

    pi_z3 = z3.RealVal("3.141")

    if expr.is_Add:
        # Filter out zero terms to avoid 0 being added unnecessarily
        non_zero_terms = [
            sympy_to_z3(arg, subs, func_subs, extra_constraints)
            for arg in expr.args if not arg.is_zero
        ]
        if len(non_zero_terms) == 0:
            return z3.RealVal(0)
        else:
            result = non_zero_terms[0]
            for term in non_zero_terms[1:]:
                result = result + term
            return result

    elif expr.is_Mul:
        # Detect and handle cases where -1 is explicitly a multiplier
        if expr.args[0] == -1 and len(expr.args) == 2:
            # -1 * expr => -sympy_to_z3(expr)
            return -sympy_to_z3(expr.args[1], subs, func_subs, extra_constraints)
        else:
            non_zero_factors = [
                sympy_to_z3(arg, subs, func_subs, extra_constraints)
                for arg in expr.args if not arg.is_zero
            ]
            if len(non_zero_factors) == 0:
                return z3.RealVal(1)  # Multiplicative identity
            else:
                result = non_zero_factors[0]
                for factor in non_zero_factors[1:]:
                    result = result * factor
                return result

    elif expr.is_Pow:
        base = sympy_to_z3(expr.base, subs, func_subs, extra_constraints)
        # Handle integer exponents
        if expr.exp.is_Integer and expr.exp >= 0:
            return base ** int(expr.exp)
        elif expr.exp == -1:
            # Special handling for -1 exponent
            return z3.RealVal(1) / base
        elif expr.exp.is_Integer and expr.exp < 0:
            # General handling for negative integer exponents
            return z3.RealVal(1) / (base ** abs(int(expr.exp)))
        else:
            raise NotImplementedError("Z3 only supports integer exponents.")

    elif expr.is_Function:
        # Handle specific functions like Abs, Sin, Cos, etc.
        func_name = expr.func.__name__

        # Handle sine function
        if func_name == "sin":
            func_expr = expr
            if func_expr in func_subs:
                z3_var = func_subs[func_expr]
            else:
                # Create a new Z3 variable to represent the sine function
                z3_var_name = f"sin_{len(func_subs)}"
                z3_var = z3.Real(z3_var_name)
                func_subs[func_expr] = z3_var

                # Get the argument of the sine function (i.e., x in sin(x))
                arg_z3 = sympy_to_z3(expr.args[0], subs, func_subs, extra_constraints)

                # Always keep the bounds between -1 and 1
                extra_constraints.append(z3_var >= -1)
                extra_constraints.append(z3_var <= 1)

                # For x in [0, pi/2]
                sin_upper_1 = 6 * arg_z3 / (6 + arg_z3**2)
                sin_lower_1 = arg_z3 - (arg_z3**3) / 6
                constraint_1 = z3.Implies(z3.And(arg_z3 >= 0, arg_z3 <= pi_z3 / 2),
                                          z3.And(z3_var <= sin_upper_1, z3_var >= sin_lower_1))
                extra_constraints.append(constraint_1)

                # For x in [-pi/2, 0]
                sin_upper_2 = arg_z3 - (arg_z3**3) / 6
                sin_lower_2 = 6 * arg_z3 / (6 + arg_z3**2)
                constraint_2 = z3.Implies(z3.And(arg_z3 >= -pi_z3 / 2, arg_z3 < 0),
                                          z3.And(z3_var <= sin_upper_2, z3_var >= sin_lower_2))
                extra_constraints.append(constraint_2)

            return z3_var

        # Handle cosine function
        elif func_name == "cos":
            func_expr = expr
            if func_expr in func_subs:
                z3_var = func_subs[func_expr]
            else:
                # Create a new Z3 variable to represent the cosine function
                z3_var_name = f"cos_{len(func_subs)}"
                z3_var = z3.Real(z3_var_name)
                func_subs[func_expr] = z3_var

                # Get the argument of the cosine function (i.e., x in cos(x))
                arg_z3 = sympy_to_z3(expr.args[0], subs, func_subs, extra_constraints)

                # Always keep the bounds between -1 and 1
                extra_constraints.append(z3_var >= -1)
                extra_constraints.append(z3_var <= 1)

                # For x in [-pi/2, pi/2]
                cos_upper = 1 - (4 * arg_z3**2) / (pi_z3**2)
                cos_lower = 1 - arg_z3**2 / 2
                constraint = z3.Implies(z3.And(arg_z3 >= -pi_z3 / 2, arg_z3 <= pi_z3 / 2),
                                        z3.And(z3_var <= cos_upper, z3_var >= cos_lower))
                extra_constraints.append(constraint)

            return z3_var

        # Handle absolute value function
        elif func_name == "Abs":
            arg_z3 = sympy_to_z3(expr.args[0], subs, func_subs, extra_constraints)
            return z3.If(arg_z3 >= 0, arg_z3, -arg_z3)

        else:
            raise NotImplementedError(f"Function '{func_name}' is not supported.")

    elif expr.is_Symbol:
        if expr in subs:
            return subs[expr]
        else:
            raise ValueError(f"Symbol '{expr}' not found in substitution dictionary.")

    elif expr.is_Number:
        # return z3.RealVal(float(expr))
        return z3.RealVal(str(expr))

    else:
        raise NotImplementedError(f"Expression '{expr}' is not supported.")


def extract_sympy_Net(net):
    input_size = net.layers[0].in_features
    x_dreal = [dreal.Variable(f"x{i}") for i in range(1, input_size + 1)]
    V_net_dreal = lyznet.extract_dreal_Net(net, x_dreal)
    V_net_sympy = sympy.sympify(str(V_net_dreal))
    return V_net_sympy


def matrix_multiply_dreal(A, B):
    # Ensure A's columns match B's rows
    # Use with caution, some weird bugs exist with dReal (2024/06/02)
    if len(A[0]) != len(B):
        raise ValueError("Matrix dimensions do not match for multiplication.")
    
    # Initialize the result matrix with zeros (dreal expressions)
    result_dreal = [[dreal.Expression(0) for _ in range(len(B[0]))] 
                    for _ in range(len(A))]

    # Perform the multiplication
    for i in range(len(A)):
        for j in range(len(B[0])):
            for k in range(len(A[0])):
                result_dreal[i][j] += A[i][k] * B[k][j]

    return result_dreal


def compute_determinant_dreal(matrix):
    if len(matrix) == 1:
        return matrix[0][0]
    
    # Base case for 2x2 matrix
    if len(matrix) == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    
    # Recursive case for nxn matrix
    det = dreal.Expression(0)
    for c in range(len(matrix)):
        sub_matrix = [[matrix[r][cc] for cc in range(len(matrix)) if cc != c] 
                       for r in range(1, len(matrix))]
        sign = (-1) ** c
        det += sign * matrix[0][c] * compute_determinant(sub_matrix)
    
    return det


def generate_NN_perturbation_dReal_to_Sympy(W_np, beta_np, symbolic_vars):
    dreal_vars = [dreal.Variable(str(var)) for var in symbolic_vars]
    Wx_dreal = numpy.dot(W_np, dreal_vars) 
    # print("Wx_dreal: ", Wx_dreal)  
    tanh_Wx_dreal = [dreal.tanh(Wx_dreal[j]) for j in range(len(Wx_dreal))]    
    beta_tanh_Wx_dreal = numpy.dot(beta_np, tanh_Wx_dreal)   
    # print("beta_tanh_Wx_dreal: ", beta_tanh_Wx_dreal)
    result_sympy = sympy.Matrix([sympy.sympify(str(entry), evaluate=False) 
                                 for entry in beta_tanh_Wx_dreal])
    return result_sympy


def sympy_matrix_multiply_dreal(A, B, symbolic_vars):
    # Multiply two sympy matrices using dreal multiplication
    # Check if the matrices can be multiplied
    if A.shape[1] != B.shape[0]:
        raise ValueError("Matrix dimensions do not match for multiplication.")
    
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    subs = dict(zip(symbolic_vars, dreal_vars))

    # Convert matrices to dreal
    A_dreal = [[sympy_to_dreal(entry, subs) for entry in row] 
               for row in A.tolist()]
    B_dreal = [[sympy_to_dreal(entry, subs) for entry in row] 
               for row in B.tolist()]

    # Perform matrix multiplication
    result_rows = A.shape[0]
    result_cols = B.shape[1]
    result_dreal = [[sum(A_dreal[i][k] * B_dreal[k][j] 
                     for k in range(A.shape[1]))
                     for j in range(result_cols)] for i in range(result_rows)]

    # Convert the result back to sympy
    result_sympy = sympy.Matrix([[sympy.sympify(str(entry), evaluate=False) 
                                 for entry in row] for row in result_dreal])
    return result_sympy


def compute_Dg_zero(system):
    symbolic_vars = system.symbolic_vars
    g_matrix = (system.symbolic_g).T
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    subs = dict(zip(symbolic_vars, dreal_vars))
    g_dreal = [[sympy_to_dreal(entry, subs) for entry in row] 
               for row in g_matrix.tolist()]
    jacobian_dreal = [[[element.Differentiate(var) for var in dreal_vars] 
                      for element in row] for row in g_dreal]
    
    substitution_dict = {var: 0 for var in dreal_vars}
    evaluated_jacobian = [[[element.Substitute(substitution_dict).Evaluate() 
                          for element in row] for row in layer] 
                          for layer in jacobian_dreal]
    evaluated_jacobian = numpy.array(evaluated_jacobian)
    return evaluated_jacobian


def extract_lowest_homogeneous_part_dreal(f, x):
    k = 0
    while True:
        # Extract homogeneous terms of degree k for each component of f
        f_h = []
        all_zero = True
        for fi in f:
            h_k, is_zero = extract_homo_polynomial_dreal(fi, x, k)
            f_h.append(h_k)
            if not is_zero:
                all_zero = False

        # print(f"Checking degree {k} homogeneous part of f: {f_h}")

        if not all_zero:
            print(f"Lowest-degree non-zero homogeneous part found at degree {k}: {f_h}")
            return f_h, k

        k += 1


def extract_homo_polynomial_dreal(f_dreal, vars_dreal, k, tol=1e-14, 
                                  symbolic_evaluation=False):
    origin = {v: 0 for v in vars_dreal}
    multiindices = product(range(k + 1), repeat=len(vars_dreal))
    multiindices = [alpha for alpha in multiindices if sum(alpha) == k]

    homogeneous_polynomial = dreal.Expression(0)
    is_zero = True

    for alpha in multiindices:
        derivative = f_dreal
        for i, v in enumerate(vars_dreal):
            for _ in range(alpha[i]):
                derivative = derivative.Differentiate(v)

        if symbolic_evaluation:
            derivative_at_origin = derivative.Substitute(origin)
            derivative_at_origin_value = derivative_at_origin.Evaluate()   
        else:
            derivative_at_origin = derivative.Substitute(origin).Evaluate()
            derivative_at_origin_value = derivative_at_origin  
        coefficient = derivative_at_origin / dreal.Expression(prod(factorial(a) for a in alpha if a > 0))

        if abs(derivative_at_origin_value) >= tol:
            is_zero = False

        monomial = dreal.Expression(1)
        for i, v in enumerate(vars_dreal):
            monomial *= v**alpha[i]

        homogeneous_polynomial += coefficient * monomial

    return homogeneous_polynomial, is_zero


def compute_controller_gain_ELM_loss_numpy(weights, bias, R_inv, 
                                           gT_zero, Dg_zero):
    d = weights.shape[1]
    m = weights.shape[0]
    tanh_b = numpy.tanh(bias)
    # need to be changed for alternative activation functions
    sigma_prime_b = 1 - tanh_b**2  # shape (m, 1)
    sigma_prime_prime_b = -2 * tanh_b * sigma_prime_b  # shape (m, 1)

    grad_V = (weights * sigma_prime_b).T
    # print("grad_V_zero:", grad_V.shape)
    # print("Dg_zero:", Dg_zero.shape)
    # print("gT_zero:", gT_zero.shape)

    hessian_V_tensor = numpy.zeros((d, d, m))

    for i in range(m):
        W_i = weights[i, :].reshape(d, 1)  # Reshape W_i to a column vector
        hessian_V_tensor[:, :, i] = W_i @ W_i.T * sigma_prime_prime_b[i]

    # print("hessian_V_tensor: ", hessian_V_tensor.shape)

    d_Dg_DV = (numpy.einsum('ij,jkl->ikl', gT_zero, hessian_V_tensor) 
               + numpy.einsum('ijk,kl->ijl', Dg_zero, grad_V))
    # print("d_DgT_DVT: ", d_Dg_DV.shape)

    pre_K = - 0.5 * numpy.einsum('ij, jkl', R_inv, d_Dg_DV) 
    # print("pre_K: ", pre_K.shape)
    return pre_K


def compute_controller_gain_ELM_loss_dreal(weights, bias, system):
    symbolic_vars = system.symbolic_vars
    g_matrix = (system.symbolic_g).T
    R_inv_sym = sympy.Matrix(system.R).inv()

    # get u_expr (without beta) using dreal
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    subs = dict(zip(symbolic_vars, dreal_vars))

    sigma_prime_diagonal = [(1 - dreal.tanh(sum(weights[i][j] * dreal_vars[j] 
                            for j in range(len(weights[0]))) + bias[i])**2) 
                            for i in range(len(weights))]

    diagonal_matrix = [[sigma_prime_diagonal[i] if i == j else 0 
                       for j in range(len(weights))] 
                       for i in range(len(weights))]

    R_inv = [[sympy_to_dreal(entry, subs) for entry in row] 
             for row in R_inv_sym.tolist()]
    gT = [[sympy_to_dreal(entry, subs) for entry in row] 
          for row in g_matrix.tolist()]
    WT = [[weights[j][i] for j in range(len(weights))] 
          for i in range(len(weights[0]))]

    gT_WT = matrix_multiply_dreal(gT, WT)

    diagonal_scaled_gT_WT = matrix_multiply_dreal(gT_WT, diagonal_matrix)

    result = matrix_multiply_dreal(R_inv, diagonal_scaled_gT_WT)

    result = [[-0.5 * element for element in row] for row in result]

    jacobian_dreal = [[[element.Differentiate(var) for var in dreal_vars] 
                      for element in row] for row in result]
    
    substitution_dict = {var: 0 for var in dreal_vars}
    evaluated_jacobian = [[[element.Substitute(substitution_dict).Evaluate() 
                          for element in row] for row in layer] 
                          for layer in jacobian_dreal]
    evaluated_jacobian = numpy.array(evaluated_jacobian)
    # the result should be of dimension k x d x m
    transposed_jacobian = numpy.transpose(evaluated_jacobian, (0, 2, 1))
    return transposed_jacobian


def compute_controller_gain_from_ELM_dreal(weights, bias, beta, system):
    symbolic_vars = system.symbolic_vars
    g_matrix = (system.symbolic_g).T
    R_inv_sym = sympy.Matrix(system.R).inv()

    # get u_expr using dreal
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    subs = dict(zip(symbolic_vars, dreal_vars))

    z = numpy.dot(dreal_vars, weights.T) + bias.squeeze(-1)
    h = []
    for j in range(len(weights)):
        h.append(dreal.tanh(z[j]))
    V_dreal = numpy.dot(h, beta.T)
    # print("V = ", V_dreal)

    V_x_dreal = [V_dreal.Differentiate(x) for x in dreal_vars]

    # Convert sympy matrices to dreal
    R_inv_dreal = [[sympy_to_dreal(entry, subs) for entry in row] 
                   for row in R_inv_sym.tolist()]
    g_dreal = [[sympy_to_dreal(entry, subs) for entry in row] 
               for row in g_matrix.tolist()]

    # Perform matrix multiplication in dreal
    u_expr_dreal = []
    for i in range(len(R_inv_dreal)):
        sum_expr = 0
        for j in range(len(g_dreal)):
            temp_sum = 0
            for k in range(len(V_x_dreal)):
                temp_sum += g_dreal[j][k] * V_x_dreal[k]
            sum_expr += R_inv_dreal[i][j] * temp_sum
        u_expr_dreal.append(-1/2 * sum_expr)

    # Compute Jacobian of u_expr at zero to get gain matrix K
    jacobian_dreal = [[func.Differentiate(var) for var in dreal_vars] 
                      for func in u_expr_dreal]
    substitution_dict = {var: 0 for var in dreal_vars}
    evaluated_jacobian = [[element.Substitute(substitution_dict).Evaluate() 
                          for element in row] for row in jacobian_dreal]
    
    K = numpy.array(evaluated_jacobian)
    return K


def get_controller_from_ELM_dreal(weights, bias, beta, R_inv_sym, g_matrix, 
                                  symbolic_vars):
    # calculate improved controller from V, f, g for control-affine system
    sys.setrecursionlimit(9999)
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    subs = dict(zip(symbolic_vars, dreal_vars))

    z = numpy.dot(dreal_vars, weights.T) + bias.squeeze(-1)
    h = []
    for j in range(len(weights)):
        h.append(dreal.tanh(z[j]))
    V_dreal = numpy.dot(h, beta.T)
    # print("V = ", V_dreal)

    V_x_dreal = [V_dreal.Differentiate(x) for x in dreal_vars]
    # Convert sympy matrices to dreal
    R_inv_dreal = [[sympy_to_dreal(entry, subs) for entry in row] 
                   for row in R_inv_sym.tolist()]
    g_dreal = [[sympy_to_dreal(entry, subs) for entry in row] 
               for row in g_matrix.tolist()]
    # Perform matrix multiplication in dreal
    u_expr_dreal = []
    for i in range(len(R_inv_dreal)):
        sum_expr = 0
        for j in range(len(g_dreal)):
            temp_sum = 0
            for k in range(len(V_x_dreal)):
                temp_sum += g_dreal[j][k] * V_x_dreal[k]
            sum_expr += R_inv_dreal[i][j] * temp_sum
        u_expr_dreal.append(-1/2 * sum_expr)

    # Convert the result back to sympy; this step takes the most time
    u_matrix_sympy = sympy.Matrix([sympy.sympify(str(expr), evaluate=False) 
                                   for expr in u_expr_dreal])
    return u_matrix_sympy


def make_patched_clbf_numpy(V_numpy, H_numpy, eps, scale, grad_V_numpy=None, grad_H_numpy=None):
    """
    Build patched CLBF W = (1-b)*scale*V + b*H with C^1 bump b(H).
    If grad_V_numpy and grad_H_numpy are provided, also returns grad_W_numpy.

    grad_* callables should accept (N,d) or (x1,...,xd) and return shape (N,d) (or a tuple/list of d arrays).
    """
    assert 0.0 < eps < 1.0
    inv_eps2 = 1.0 / (eps * eps)

    def _stack_inputs(*args):
        if len(args) == 1:
            return numpy.atleast_2d(args[0])
        return numpy.column_stack([numpy.asarray(a).ravel() for a in args])

    def _call_vec(func, X):
        try:
            y = func(X)
        except TypeError:
            cols = [X[:, i] for i in range(X.shape[1])]
            y = func(*cols)
        return numpy.asarray(y, dtype=float).reshape(-1)

    def _call_grad(func, X):
        """Normalize grad outputs to shape (N,d)."""
        try:
            G = func(X)  # (N,d) or (d,) for single point
            G = numpy.asarray(G, dtype=float)
            if G.ndim == 1:
                # Could be (d,) at a single point; expand to (1,d)
                G = G.reshape(1, -1)
            elif G.shape[0] != X.shape[0] and G.shape[1] == X.shape[0]:
                G = G.T
            return G
        except TypeError:
            cols = [X[:, i] for i in range(X.shape[1])]
            parts = func(*cols)  # tuple/list of d arrays
            parts = [numpy.asarray(p, dtype=float).reshape(-1) for p in parts]
            return numpy.column_stack(parts)

    def bump_of_H(H):
        b = numpy.zeros_like(H)
        mid = (H > 1.0 - eps) & (H < 1.0)
        t = (eps * eps) - (H - 1.0) ** 2
        b[mid] = numpy.exp(-1.0 / t[mid] + inv_eps2)
        b[H >= 1.0] = 1.0
        return b

    def grad_b_of_H(H, gradH):
        """
        ∇b = b * [ 2(1 - H) / (eps^2 - (H-1)^2)^2 ] * ∇H  on 1-eps < H < 1, else 0.
        """
        N, d = gradH.shape
        gb = numpy.zeros((N, d), dtype=float)
        mid = (H > 1.0 - eps) & (H < 1.0)
        if numpy.any(mid):
            t = (eps * eps) - (H[mid] - 1.0) ** 2
            b_mid = numpy.exp(-1.0 / t + inv_eps2)
            coef = b_mid * (2.0 * (1.0 - H[mid]) / (t * t))  # shape (K,)
            gb[mid, :] = coef[:, None] * gradH[mid, :]
        return gb

    def W_numpy(*args):
        X = _stack_inputs(*args)          # (N,d)
        H = _call_vec(H_numpy, X)         # (N,)
        V = _call_vec(V_numpy, X)         # (N,)
        V2 = scale * V
        b = bump_of_H(H)                  # (N,)
        return (1.0 - b) * V2 + b * H     # (N,)

    if grad_V_numpy is None or grad_H_numpy is None:
        return W_numpy

    def grad_W_numpy(*args):
        """
        ∇W = b ∇H + (1-b) ∇(scale V) + (H - scale V) ∇b.  :contentReference[oaicite:0]{index=0}
        """
        X = _stack_inputs(*args)                 # (N,d)
        H = _call_vec(H_numpy, X)                # (N,)
        V = _call_vec(V_numpy, X)                # (N,)
        V2 = scale * V
        b = bump_of_H(H)                         # (N,)
        gH = _call_grad(grad_H_numpy, X)         # (N,d)
        gV = _call_grad(grad_V_numpy, X) * scale # (N,d)
        gb = grad_b_of_H(H, gH)                  # (N,d)
        # b ∇H + (1-b) ∇V2 + (H - V2) ∇b
        return (b[:, None] * gH) + ((1.0 - b)[:, None] * gV) + ((H - V2)[:, None] * gb)

    return W_numpy, grad_W_numpy
    

def get_controller_from_Net_dreal(net, R_inv_sym, g_matrix, symbolic_vars):
    # calculate improved controller from V, f, g for control-affine system
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    subs = dict(zip(symbolic_vars, dreal_vars))

    V_net_dreal = lyznet.extract_dreal_Net(net, dreal_vars)
    V_x_dreal = [V_net_dreal.Differentiate(x) for x in dreal_vars]

    # Convert sympy matrices to dreal
    R_inv_dreal = [[sympy_to_dreal(entry, subs) for entry in row] 
                   for row in R_inv_sym.tolist()]
    g_dreal = [[sympy_to_dreal(entry, subs) for entry in row] 
               for row in g_matrix.tolist()]

    # Perform matrix multiplication in dreal
    result_dreal = []
    for i in range(len(R_inv_dreal)):
        sum_expr = 0
        for j in range(len(g_dreal)):
            temp_sum = 0
            for k in range(len(V_x_dreal)):
                temp_sum += g_dreal[j][k] * V_x_dreal[k]
            sum_expr += R_inv_dreal[i][j] * temp_sum
        result_dreal.append(-1/2 * sum_expr)

    # Convert the result back to sympy; this step takes the most time
    u_matrix_sympy = sympy.Matrix([sympy.sympify(str(expr), evaluate=False) 
                                  for expr in result_dreal])
    return u_matrix_sympy


def u_func_numpy_from_sontag(system, V_net):
    x = sympy.Matrix(system.symbolic_vars)
    V_net_matrix = sympy.Matrix([V_net])
    grad_V = V_net_matrix.jacobian(x)    
    f = system.symbolic_f
    g = system.symbolic_g
    a_x = grad_V * f 
    b_x = grad_V * g 
    b_x_norm_squared = (b_x.T * b_x)[0, 0]
    u_expr = - (a_x[0, 0] + sympy.sqrt(a_x[0, 0]**2 + b_x_norm_squared**2)) / (b_x_norm_squared + 1e-8) * b_x.T
    u_expr_numpy = sympy.lambdify(system.symbolic_vars, u_expr, modules=['numpy'])

    def u_func_numpy(x):
        x = numpy.atleast_2d(x)  
        u_value_transposed = numpy.transpose(u_expr_numpy(*x.T))  
        u_value = numpy.transpose(u_value_transposed, (0, 2, 1))
        output = numpy.squeeze(u_value, axis=-1)
        return output

    u_func_numpy.is_numpy_func = True

    return u_func_numpy


def u_func_numpy_from_sontag_torch(net, system, f_torch=None, g_torch=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def u_func_torch(x_numpy, f_torch=f_torch, g_torch=g_torch):
        # Convert NumPy array to Torch tensor
        x_torch = torch.tensor(x_numpy, dtype=torch.float32, device=device)

        x_torch = torch.atleast_2d(x_torch)
        x_torch.requires_grad = True

        if f_torch is None:
            f_values = evaluate_dynamics(system.f_torch, x_torch)
            f_values = [f_value.unsqueeze(0) if f_value.dim() == 0 else f_value for f_value in f_values]
            f_tensor = torch.stack(f_values, dim=1)
        else:
            f_tensor = f_torch(x_torch)
        
        if g_torch is None:
            g_torch = system.g_torch

        g_values = g_torch(x_torch)
        g_transposed = g_values.transpose(1, 2)

        # Compute V(x) and its gradient
        V = net(x_torch).squeeze()
        V_grad = torch.autograd.grad(
            V.sum(), x_torch, create_graph=True, retain_graph=True
        )[0]
        V_grad_unsqueezed = V_grad.unsqueeze(-1)

        # Compute Sontag's control law
        a_x = torch.sum(V_grad * f_tensor, dim=1) 
        b_x = torch.bmm(g_transposed, V_grad_unsqueezed).squeeze(-1)  

        b_x_norm_squared = torch.sum(b_x ** 2, dim=1) 
        b_x_norm_fourth = b_x_norm_squared ** 2

        # epsilon = 1e-8
        epsilon = 0
        b_x_norm_squared_safe = b_x_norm_squared + epsilon  

        u_sontag_temp = -(
            a_x + torch.sqrt(a_x ** 2 + b_x_norm_fourth)
        ) / b_x_norm_squared_safe  # Scalar Sontag's control term

        # Compute control input u
        u_sontag = u_sontag_temp.unsqueeze(-1) * b_x  # u(x) = Sontag's formula

        # Convert the result to NumPy
        return u_sontag.cpu().detach().numpy()

    u_func_torch.is_numpy_func = True

    return u_func_torch


def u_func_numpy_from_sontag_numpy(system, W_numpy, h_fd=1e-6, eps_div=1e-12):
    """
    Sontag CLF controller using a NumPy CLF callable W_numpy.
    Assumes system.f_numpy_vectorized : (N,d)->(N,d)
            system.g_numpy_vectorized : (N,d)->(N,d,m)
    Returns u_func(*args) that accepts (N,d) or (x1,x2,...,xd) and returns (N,m).
    """

    f_numpy = system.f_numpy_vectorized   # do not modify these elsewhere
    g_numpy = system.g_numpy_vectorized

    def _stack_inputs(*args):
        if len(args) == 1:
            return numpy.atleast_2d(numpy.asarray(args[0], float))  # (N,d)
        return numpy.column_stack([numpy.asarray(a, float).ravel() for a in args])

    def _call_vec(func, X):
        try:
            y = func(X)  # funcs that take (N,d)
        except TypeError:
            y = func(*[X[:, i] for i in range(X.shape[1])])  # funcs that take (x1,x2,...)
        return numpy.asarray(y, float).reshape(-1)

    # def grad_W_numpy(X):
    #     X = numpy.atleast_2d(numpy.asarray(X, float))
    #     N, d = X.shape
    #     G = numpy.empty((N, d), float)
    #     for i in range(d):
    #         E = numpy.zeros_like(X); E[:, i] = h_fd
    #         G[:, i] = (_call_vec(W_numpy, X + E) - _call_vec(W_numpy, X - E)) / (2.0 * h_fd)
    #     return G  # (N,d)

    def grad_W_numpy(X):
        X = numpy.atleast_2d(numpy.asarray(X, float))
        N, d = X.shape
        G = numpy.empty((N, d), float)

        h_base = h_fd  # use your existing arg as the base step
        E = numpy.zeros_like(X)

        for i in range(d):
            # per-sample, per-dimension step: scale with |x_i|
            step_i = h_base * numpy.maximum(1.0, numpy.abs(X[:, i]))
            E[:, i] = step_i
            Wp = _call_vec(W_numpy, X + E)
            Wm = _call_vec(W_numpy, X - E)
            G[:, i] = (Wp - Wm) / (2.0 * step_i)
            E[:, i] = 0.0  # reset for next coordinate

        return G  # (N,d)

    def u_func(*args):
        # Ensure all operands have shapes: gradW (N,d), f_val (N,d), g_val (N,d,m)
        X = _stack_inputs(*args)                                     # (N,d)
        N, d = X.shape

        gradW = grad_W_numpy(X)                                      # (N,d)

        f_val = numpy.asarray(f_numpy(X), float)
        if f_val.ndim == 1:  # (d,) -> (1,d)
            f_val = f_val.reshape(1, -1)
        f_val = f_val.reshape(N, d)                                  # (N,d)

        g_val = numpy.asarray(g_numpy(X), float)
        if g_val.ndim == 2:  # (d,m) -> (1,d,m) -> (N,d,m)
            g_val = g_val[numpy.newaxis, ...]
        if g_val.shape[0] != N:
            g_val = numpy.broadcast_to(g_val, (N,) + g_val.shape[1:])
        _, _, m = g_val.shape                                        # (N,d,m)

        # Sontag's formula
        a = numpy.einsum("nd,nd->n", gradW, f_val)                   # (N,)
        b = numpy.einsum("nd,ndm->nm", gradW, g_val)                 # (N,m)
        b_ns = numpy.einsum("nm,nm->n", b, b)                        # (N,)
        denom = b_ns + eps_div

        scalar = - (a + numpy.sqrt(a*a + b_ns*b_ns)) / denom         # (N,)
        u = scalar[:, None] * b                                      # (N,m)
        return u

    u_func.is_numpy_func = True
    return u_func


def u_func_numpy_from_lin_sontag_numpy(
    system,
    W_numpy,
    grad_W_numpy=None,     # optional analytic ∇V; if None, FD is used
    h_fd=1e-6,
    eps_div=1e-12,
):
    """
    Lin–Sontag bounded CLF controller (multi-input) for an ℓ2 ball constraint: ||u||_2 <= B.
    Vectorized over N states. Returns u_func(*args)->(N,m) that accepts (N,d) or (x1,...,xd).

    Assumes:
      - system.f_numpy_vectorized : (N,d) -> (N,d)
      - system.g_numpy_vectorized : (N,d) -> (N,d,m)
      - W_numpy(x): CLF V, accepts (N,d) or (x1,...,xd)
      - If grad_W_numpy is provided, it must return (N,d) or accept (x1,...,xd) and return d arrays.

    Controller form (multi-input Lin–Sontag “bounded”):
      Let a = L_f V, b ∈ R^m with b_j = L_{g_j} V, s = ||b||^2, S = B^2 * s.
      u = α(a,s) * b,  where  α(a,s) = [-a + sqrt(a^2 + S^2)] / [ (1 + sqrt(1+S)) * s ].
      (If s=0, return u=0). Final u is projected to ||u||<=u_norm_bound for numerical safety.
    """
    def inradius_from_box(u_domain):
        """
        Largest Euclidean-ball radius B centered at 0 that fits inside the box:
          U = ∏_i [lo_i, hi_i], with lo_i <= 0 <= hi_i.
        Returns B = min_i min(hi_i, -lo_i).
        """
        bounds = numpy.asarray(u_domain, float)
        if bounds.ndim != 2 or bounds.shape[1] != 2:
            raise ValueError("u_domain must be shape (m,2).")
        lo, hi = bounds[:, 0], bounds[:, 1]
        if not (numpy.all(lo <= 0.0) and numpy.all(hi >= 0.0)):
            raise ValueError("Require lo_i <= 0 <= hi_i for all i (ball centered at 0).")
        return float(numpy.min(numpy.minimum(hi, -lo)))

    f_vec = system.f_numpy_vectorized
    g_vec = system.g_numpy_vectorized

    # Determine u_norm_bound
    u_norm_bound = system.u_norm_bound
    if u_norm_bound is None:
        if not hasattr(system, "u_domain") or system.u_domain is None:
            raise ValueError("Provide u_norm_bound or set system.u_domain to a box containing 0.")
        u_norm_bound = inradius_from_box(system.u_domain)
    if not (numpy.isfinite(u_norm_bound) and u_norm_bound > 0.0):
        raise ValueError("Bound on ||u|| must be positive and finite.")

    # --- helpers ---
    def _stack_inputs(*args):
        if len(args) == 1:
            return numpy.atleast_2d(numpy.asarray(args[0], float))  # (N,d)
        return numpy.column_stack([numpy.asarray(a, float).ravel() for a in args])

    def _call_vec(func, X):
        try:
            y = func(X)  # expects (N,d)
        except TypeError:
            y = func(*[X[:, i] for i in range(X.shape[1])])  # (x1,...,xd)
        return numpy.asarray(y, float)

    def _grad_fd(X):
        # Vectorized central-difference with per-sample step per-dimension
        X = numpy.atleast_2d(numpy.asarray(X, float))
        N, d = X.shape
        G = numpy.empty((N, d), float)
        E = numpy.zeros_like(X)
        for i in range(d):
            step = h_fd * numpy.maximum(1.0, numpy.abs(X[:, i]))
            E[:, i] = step
            Wp = _call_vec(W_numpy, X + E).reshape(-1)
            Wm = _call_vec(W_numpy, X - E).reshape(-1)
            G[:, i] = (Wp - Wm) / (2.0 * step)
            E[:, i] = 0.0
        return G

    def _grad_eval(X):
        if grad_W_numpy is None:
            return _grad_fd(X)
        # Try (N,d)
        try:
            G = grad_W_numpy(X)
            G = numpy.asarray(G, float)
            if G.shape == X.shape:
                return G
        except TypeError:
            pass
        # Try per-coordinate outputs
        parts = grad_W_numpy(*[X[:, i] for i in range(X.shape[1])])
        if isinstance(parts, (list, tuple)) and len(parts) == X.shape[1]:
            cols = [numpy.asarray(pi, float).reshape(-1) for pi in parts]
            return numpy.column_stack(cols)
        # Fallback to FD
        return _grad_fd(X)

    # --- controller ---
    def u_func(*args):
        X = _stack_inputs(*args)                   # (N,d)
        N, d = X.shape

        gradV = _grad_eval(X)                      # (N,d)

        f_val = _call_vec(f_vec, X)
        if f_val.ndim == 1:
            f_val = f_val.reshape(1, -1)
        f_val = f_val.reshape(N, d)               # (N,d)

        g_val = _call_vec(g_vec, X)               # (N,d,m) or (d,m)
        if g_val.ndim == 2:
            g_val = g_val[numpy.newaxis, ...]
        if g_val.shape[0] != N:
            g_val = numpy.broadcast_to(g_val, (N,) + g_val.shape[1:])
        _, _, m = g_val.shape

        # Lie derivatives
        a = numpy.einsum("nd,nd->n", gradV, f_val)               # (N,)
        b = numpy.einsum("nd,ndm->nm", gradV, g_val)             # (N,m)

        # s = ||b||^2, S = u_norm_bound^2 * s
        s = numpy.einsum("nm,nm->n", b, b)                       # (N,)
        S = (u_norm_bound * u_norm_bound) * s                                       # (N,)

        # α(a,s) = [-a + sqrt(a^2 + S^2)] / [ (1 + sqrt(1+S)) * s ]
        # guard s≈0
        root_term = numpy.sqrt(a * a + S * S)                    # (N,)
        num = -(a + root_term)                                # (N,)
        den = (1.0 + numpy.sqrt(1.0 + S)) * (s + eps_div)        # (N,)
        alpha = num / den                                     # (N,)

        u = alpha[:, None] * b                                # (N,m)

        # numerical safety: project onto ||u||_2 <= u_norm_bound
        norms = numpy.linalg.norm(u, axis=1)                     # (N,)
        mask = norms > u_norm_bound
        if numpy.any(mask):
            u[mask] *= (u_norm_bound / (norms[mask] + eps_div))[:, None]
        return u

    u_func.is_numpy_func = True
    return u_func


def u_func_numpy_from_leyva_numpy(
    system,
    W_numpy,
    grad_W_numpy=None,   # optional ∇V(x): (N,d)->(N,d) or returns d arrays
    epsilon=0.1,
    h_fd=1e-6,
    eps_div=1e-12,
):
    """
    Leyva–Solís-Daun–Suárez (2013) CLF stabilizer for hyperrectangle (box) input constraints.
    Implements u_ε(x) = ρ_ε(x) ⊙ ω(x), where ω is the vertex control and ρ_ε is the per-input rescaling.

    Assumes:
      - system.u_domain = [(u1_lo, u1_hi), ..., (um_lo, um_hi)], each straddling 0
      - system.f_numpy_vectorized: (N,d)->(N,d)
      - system.g_numpy_vectorized: (N,d)->(N,d,m)
      - W_numpy accepts (N,d) or (x1,...,xd)
    """
    if not hasattr(system, "u_domain") or system.u_domain is None:
        raise ValueError("Expected system.u_domain as list of (lo, hi) per input.")
    bounds = numpy.asarray(system.u_domain, float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("system.u_domain must be shape (m,2).")

    lo, hi = bounds[:, 0], bounds[:, 1]
    if not (numpy.all(numpy.isfinite(lo)) and numpy.all(numpy.isfinite(hi))):
        raise ValueError("All bounds must be finite.")
    if not (numpy.all(lo <= 0.0) and numpy.all(hi >= 0.0)):
        raise ValueError("Require each bound interval to contain 0.")
    # r^+ and r^- (per Leyva): lengths to the positive/negative faces
    r_plus  = hi.copy()
    r_minus = -lo.copy()  # positive numbers

    f_vec = system.f_numpy_vectorized
    g_vec = system.g_numpy_vectorized

    # ------------- helpers -------------
    def _stack_inputs(*args):
        if len(args) == 1:
            X = numpy.asarray(args[0], float)
            return numpy.atleast_2d(X)
        return numpy.column_stack([numpy.asarray(a, float).ravel() for a in args])

    def _call_vec(func, X):
        try:
            y = func(X)  # expects (N,d)
        except TypeError:
            y = func(*[X[:, i] for i in range(X.shape[1])])  # accepts (x1,...,xd)
        return numpy.asarray(y, float)

    def _grad_fd(X):
        X = numpy.atleast_2d(numpy.asarray(X, float))
        N, d = X.shape
        G = numpy.empty((N, d), float)
        E = numpy.zeros_like(X)
        for i in range(d):
            step = h_fd * numpy.maximum(1.0, numpy.abs(X[:, i]))
            E[:, i] = step
            Wp = _call_vec(W_numpy, X + E).reshape(-1)
            Wm = _call_vec(W_numpy, X - E).reshape(-1)
            G[:, i] = (Wp - Wm) / (2.0 * step)
            E[:, i] = 0.0
        return G

    def _gradV(X):
        if grad_W_numpy is None:
            return _grad_fd(X)
        X = numpy.atleast_2d(numpy.asarray(X, float))
        try:
            G = grad_W_numpy(X)
            G = numpy.asarray(G, float)
            if G.ndim == 1:
                G = G.reshape(1, -1)
            if G.shape == X.shape:
                return G
        except TypeError:
            pass
        parts = grad_W_numpy(*[X[:, i] for i in range(X.shape[1])])
        if isinstance(parts, (list, tuple)) and len(parts) == X.shape[1]:
            cols = [numpy.asarray(pi, float).reshape(-1) for pi in parts]
            return numpy.column_stack(cols)
        return _grad_fd(X)

    # ------------- controller -------------
    def u_func(*args):
        X = _stack_inputs(*args)                      # (N,d)
        N, d = X.shape

        gradV = _gradV(X)                             # (N,d)

        f_val = _call_vec(f_vec, X)
        if f_val.ndim == 1:
            f_val = f_val.reshape(1, -1)
        f_val = f_val.reshape(N, d)                   # (N,d)

        g_val = _call_vec(g_vec, X)                   # (N,d,m) or (d,m)
        if g_val.ndim == 2:
            g_val = g_val[numpy.newaxis, ...]
        if g_val.shape[0] != N:
            g_val = numpy.broadcast_to(g_val, (N,) + g_val.shape[1:])
        _, _, m = g_val.shape

        if m != lo.size:
            raise ValueError(f"Bounds (m={lo.size}) do not match system g (m={m}).")

        # Lie derivatives per Leyva:
        # a = L_f V
        # b_j = - L_{g_j} V   (IMPORTANT: minus sign!)
        a = numpy.einsum("nd,nd->n",  gradV, f_val)           # (N,)
        b = -numpy.einsum("nd,ndm->nm", gradV, g_val)         # (N,m)

        # r_j(b_j): choose r^+ if b_j ≥ 0, else r^-
        sign_b = numpy.sign(b)
        r_j = numpy.where(sign_b >= 0.0, r_plus, r_minus)     # (N,m)
        abs_b = numpy.abs(b)                                   # (N,m)

        # β(x) = Σ_j r_j |b_j|
        beta = numpy.einsum("nm,nm->n", r_j, abs_b)           # (N,)
        beta_safe = beta + eps_div

        # Vertex control ω_j = r_j * sign(b_j) (bang-bang on each orthant)
        omega = r_j * sign_b                                # (N,m)
        omega[abs_b == 0.0] = 0.0

        # λ(x) = 1 - (|a| + a)/(2 β), clipped to (0,1]
        pos_a = 0.5 * (numpy.abs(a) + a)                      # max(a,0)
        lam = 1.0 - (pos_a / (beta_safe))                  # = 1 - (|a|+a)/(2β)
        lam = numpy.clip(lam, 1e-12, 1.0)

        # ϕ_j = (|b_j| r_j) / β
        phi = (abs_b * r_j) / beta_safe[:, None]           # (N,m)

        # τ_j^ε = m * ln(λ)/λ  - ε * |b_j| r_j
        lnlam_over_lam = numpy.log(lam) / lam                 # (N,)
        tau = (m * lnlam_over_lam)[:, None] - epsilon * (abs_b * r_j)  # (N,m)

        # ρ_j^ε = 1 - (1 - ( (|a|+a)/(2β) * ϕ_j )) * exp( τ_j^ε * ϕ_j )
        coeff = (pos_a / beta_safe)[:, None]               # (N,1), equals (|a|+a)/(2β)
        inner = 1.0 - coeff * phi
        rho = 1.0 - inner * numpy.exp(tau * phi)              # (N,m)

        # Enforce ρ_j = 0 when |b_j| r_j = 0 (i.e., on switching surfaces)
        rho[(abs_b * r_j) <= 0.0] = 0.0

        # Assemble u = ρ ⊙ ω, then (light) clip to box for numerical safety
        u = rho * omega                                    # (N,m)
        u = numpy.minimum(numpy.maximum(u, lo), hi)
        return u

    u_func.is_numpy_func = True
    return u_func


def u_func_numpy_from_leyva_positive_numpy(
    system,
    W_numpy,
    grad_W_numpy=None,   # optional ∇V(x): (N,d)->(N,d) or returns d arrays
    epsilon=0.1,
    h_fd=1e-6,
):
    """
    Positive-controls Leyva–Solís–Daun–Suárez CLF stabilizer.
    Control set U = [0, r1+] × ... × [0, rm+]. Returns u(x) ∈ U.

    Assumes:
      - system.u_domain = [(0, r1_plus), ..., (0, rm_plus)]
      - system.f_numpy_vectorized: (N,d)->(N,d)
      - system.g_numpy_vectorized: (N,d)->(N,d,m)
      - W_numpy accepts (N,d) or (x1,...,xd)
    """
    if not hasattr(system, "u_domain") or system.u_domain is None:
        raise ValueError("Expected system.u_domain as list of (0, r_j^+) per input.")
    bounds = numpy.asarray(system.u_domain, float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("system.u_domain must be shape (m,2).")
    lo, hi = bounds[:, 0], bounds[:, 1]
    if not (numpy.allclose(lo, 0.0) and numpy.all(hi > 0.0)):
        raise ValueError("Positive-controls case requires [0, r_j^+] bounds.")

    r_plus = hi.copy()                 # (m,)
    f_vec = system.f_numpy_vectorized
    g_vec = system.g_numpy_vectorized

    # -------- helpers --------
    def _stack_inputs(*args):
        if len(args) == 1:
            X = numpy.asarray(args[0], float)
            return numpy.atleast_2d(X)
        return numpy.column_stack([numpy.asarray(a, float).ravel() for a in args])

    def _call_vec(func, X):
        try:
            y = func(X)  # expects (N,d)
        except TypeError:
            y = func(*[X[:, i] for i in range(X.shape[1])])  # accepts (x1,...,xd)
        return numpy.asarray(y, float)

    def _grad_fd(X):
        X = numpy.atleast_2d(numpy.asarray(X, float))
        N, d = X.shape
        G = numpy.empty((N, d), float)
        E = numpy.zeros_like(X)
        for i in range(d):
            step = h_fd * numpy.maximum(1.0, numpy.abs(X[:, i]))
            E[:, i] = step
            Wp = _call_vec(W_numpy, X + E).reshape(-1)
            Wm = _call_vec(W_numpy, X - E).reshape(-1)
            G[:, i] = (Wp - Wm) / (2.0 * step)
            E[:, i] = 0.0
        return G

    def _gradV(X):
        if grad_W_numpy is None:
            return _grad_fd(X)
        X = numpy.atleast_2d(numpy.asarray(X, float))
        try:
            G = numpy.asarray(grad_W_numpy(X), float)
            if G.ndim == 1:
                G = G.reshape(1, -1)
            if G.shape == X.shape:
                return G
        except TypeError:
            pass
        parts = grad_W_numpy(*[X[:, i] for i in range(X.shape[1])])
        if isinstance(parts, (list, tuple)) and len(parts) == X.shape[1]:
            cols = [numpy.asarray(pi, float).reshape(-1) for pi in parts]
            return numpy.column_stack(cols)
        return _grad_fd(X)

    # -------- controller (positive box) --------
    def u_func(*args):
        X = _stack_inputs(*args)                  # (N,d)
        N, d = X.shape

        gradV = _gradV(X)                         # (N,d)

        f_val = _call_vec(f_vec, X)
        if f_val.ndim == 1:
            f_val = f_val.reshape(1, -1)
        f_val = f_val.reshape(N, d)               # (N,d)

        g_val = _call_vec(g_vec, X)               # (N,d,m) or (d,m)
        if g_val.ndim == 2:
            g_val = g_val[numpy.newaxis, ...]
        if g_val.shape[0] != N:
            g_val = numpy.broadcast_to(g_val, (N,) + g_val.shape[1:])
        _, _, m = g_val.shape
        if m != r_plus.size:
            raise ValueError(f"Bounds (m={r_plus.size}) do not match system g (m={m}).")

        # a = L_f V, b_j = - L_{g_j} V  (minus sign)
        a = numpy.einsum("nd,nd->n",  gradV, f_val)         # (N,)
        b = -numpy.einsum("nd,ndm->nm", gradV, g_val)       # (N,m)

        # r_j(b_j): r^+ if b_j >= 0, else 0
        sign_b = numpy.sign(b)
        r_j = numpy.where(sign_b >= 0.0, r_plus[None, :], 0.0)  # (N,m)
        abs_b = numpy.abs(b)

        # β(x) = Σ_j r_j |b_j|
        beta = numpy.einsum("nm,nm->n", r_j, abs_b)         # (N,)
        beta_pos = beta > 0.0

        # Early return on β=0 rows: u=0 (inside nonpositive orthant preimage)
        if not numpy.any(beta_pos):
            return numpy.zeros((N, m), dtype=float)

        # ω_j = r_j * sign(b_j) -> r^+ if b_j>0, 0 if b_j<=0
        omega = r_j * sign_b
        omega[abs_b == 0.0] = 0.0

        # λ = 1 - max(a,0)/β on beta>0, else 1
        pos_a = 0.5 * (numpy.abs(a) + a)
        lam = numpy.ones_like(beta)
        lam[beta_pos] = 1.0 - (pos_a[beta_pos] / beta[beta_pos])
        lam = numpy.clip(lam, 1e-12, 1.0)

        # ϕ_j = (|b_j| r_j)/β on beta>0
        phi = numpy.zeros_like(b)
        phi[beta_pos, :] = (abs_b[beta_pos, :] * r_j[beta_pos, :]) / beta[beta_pos, None]

        # τ^ε = m * ln(λ)/λ - ε * |b_j| r_j   (note: scalar lnλ/λ per row)
        lnlam_over_lam = numpy.zeros_like(beta)
        lnlam_over_lam[beta_pos] = numpy.log(lam[beta_pos]) / lam[beta_pos]
        tau = (m * lnlam_over_lam)[:, None] - epsilon * (abs_b * r_j)

        # ρ_j^ε = 1 - (1 - (max(a,0)/β)*ϕ_j) * exp( τ^ε * ϕ_j )
        coeff = numpy.zeros((N, 1))
        coeff[beta_pos, 0] = (pos_a[beta_pos] / beta[beta_pos])
        inner = 1.0 - coeff * phi
        rho = 1.0 - inner * numpy.exp(tau * phi)

        # On switching surfaces set ρ_j=0 to avoid spurious values
        rho[(abs_b * r_j) <= 0.0] = 0.0

        # u = ρ ⊙ ω, clip to [0, r^+]
        u = rho * omega
        u = numpy.minimum(numpy.maximum(u, 0.0), r_plus[None, :])
        return u

    u_func.is_numpy_func = True
    return u_func
    

def u_func_numpy_from_tanh_box_numpy(
    system,
    W_numpy,
    grad_W_numpy=None,   # optional analytic ∇V(x): (N,d)->(N,d) or returns d arrays
    eps=5.0,
    h_fd=1e-6,
    eps_div=1e-12,
):
    """
    Smooth tanh CLF stabilizer for hyperrectangle input constraints (box).
    Vectorized over N states. Feasible for any eps>0 and approaches the
    bang–bang best-rate control as eps→∞.

    Assumes:
      - system.u_domain = [(u1_lo,u1_hi),...,(um_lo,um_hi)], each straddling 0
      - system.f_numpy_vectorized : (N,d)->(N,d)
      - system.g_numpy_vectorized : (N,d)->(N,d,m)
      - W_numpy accepts (N,d) or (x1,...,xd)
    """
    if not hasattr(system, "u_domain") or system.u_domain is None:
        raise ValueError("Expected system.u_domain as list of (lo, hi) per input.")
    bounds = numpy.asarray(system.u_domain, float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("system.u_domain must be shape (m,2).")

    lo, hi = bounds[:, 0], bounds[:, 1]
    if not (numpy.all(numpy.isfinite(lo)) and numpy.all(numpy.isfinite(hi))):
        raise ValueError("All bounds must be finite.")
    if not (numpy.all(lo <= 0.0) and numpy.all(hi >= 0.0)):
        raise ValueError("Require each bound interval to contain 0.")
    r_plus  = hi.copy()   # positive
    r_minus = -lo.copy()  # positive

    f_vec = system.f_numpy_vectorized
    g_vec = system.g_numpy_vectorized

    # ---------- helpers ----------
    def _stack_inputs(*args):
        if len(args) == 1:
            X = numpy.asarray(args[0], float)
            return numpy.atleast_2d(X)
        return numpy.column_stack([numpy.asarray(a, float).ravel() for a in args])

    def _call_vec(func, X):
        try:
            y = func(X)  # expects (N,d)
        except TypeError:
            y = func(*[X[:, i] for i in range(X.shape[1])])  # accepts (x1,...,xd)
        return numpy.asarray(y, float)

    def _grad_fd(X):
        X = numpy.atleast_2d(numpy.asarray(X, float))
        N, d = X.shape
        G = numpy.empty((N, d), float)
        E = numpy.zeros_like(X)
        for i in range(d):
            step = h_fd * numpy.maximum(1.0, numpy.abs(X[:, i]))
            E[:, i] = step
            Wp = _call_vec(W_numpy, X + E).reshape(-1)
            Wm = _call_vec(W_numpy, X - E).reshape(-1)
            G[:, i] = (Wp - Wm) / (2.0 * step + eps_div)
            E[:, i] = 0.0
        return G

    def _gradV(X):
        if grad_W_numpy is None:
            return _grad_fd(X)
        X = numpy.atleast_2d(numpy.asarray(X, float))
        try:
            G = grad_W_numpy(X)
            G = numpy.asarray(G, float)
            if G.ndim == 1:
                G = G.reshape(1, -1)
            if G.shape == X.shape:
                return G
        except TypeError:
            pass
        parts = grad_W_numpy(*[X[:, i] for i in range(X.shape[1])])
        if isinstance(parts, (list, tuple)) and len(parts) == X.shape[1]:
            cols = [numpy.asarray(pi, float).reshape(-1) for pi in parts]
            return numpy.column_stack(cols)
        return _grad_fd(X)

    # ---------- controller ----------
    def u_func(*args):
        X = _stack_inputs(*args)                 # (N,d)
        N, d = X.shape

        gradV = _gradV(X)                        # (N,d)

        f_val = _call_vec(f_vec, X)
        if f_val.ndim == 1:
            f_val = f_val.reshape(1, -1)
        f_val = f_val.reshape(N, d)              # (N,d)

        g_val = _call_vec(g_vec, X)              # (N,d,m) or (d,m)
        if g_val.ndim == 2:
            g_val = g_val[numpy.newaxis, ...]
        if g_val.shape[0] != N:
            g_val = numpy.broadcast_to(g_val, (N,) + g_val.shape[1:])
        _, _, m = g_val.shape
        if m != lo.size:
            raise ValueError(f"Bounds (m={lo.size}) do not match system g (m={m}).")

        # Lie derivatives: a = L_f V, b_j = -L_{g_j} V
        a = numpy.einsum("nd,nd->n",  gradV, f_val)           # (N,)
        b = -numpy.einsum("nd,ndm->nm", gradV, g_val)         # (N,m)

        # Choose per-axis radius to the active face based on sign(b_j)
        sign_b = numpy.sign(b)
        r_j = numpy.where(sign_b >= 0.0, r_plus, r_minus)     # (N,m)

        # Smooth saturation toward the faces
        u = r_j * numpy.tanh(eps * b)                         # (N,m)

        # Numerical safety
        u = numpy.minimum(numpy.maximum(u, lo), hi)
        return u

    u_func.is_numpy_func = True
    return u_func


def u_func_numpy_from_Zubov_HJB_torch(net, system, g_torch=None, mu=0.1):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    R_inv_numpy = numpy.linalg.inv(system.R)

    if g_torch is None:
        g_torch = system.g_torch

    def u_func_torch(x_numpy):
        x_torch = torch.tensor(x_numpy, dtype=torch.float32, device=device)
        x_torch = torch.atleast_2d(x_torch)
 
        V = net(x_torch)
        scaling_factor = mu * (1 - V ** 2)
        u_values_torch = get_controller_torch_from_Net(net, g_torch, R_inv_numpy)(x_torch)
        
        # V is solution to Zubov's equation, need to scale it
        u_values_torch /= scaling_factor.unsqueeze(-1)  
        return u_values_torch.cpu().detach().numpy().squeeze(-1)

    u_func_torch.is_numpy_func = True

    return u_func_torch


def u_func_numpy_from_CLF_torch(
    net, system, g_torch=None, clf_gain=1.0, remove_affine_at_origin=False
):
    """
    Returns a NumPy-callable u(x) built from the CLF feedback:
        u = -0.5 * clf_gain * R^{-1} g(x)^T grad V(x).
    Shapes:
      - x: (N, n) or (n,)
      - g_torch(x): (N, n, m)
      - grad V: (N, n, 1)
      - u: (N, m, 1) -> squeezed to (N, m)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if g_torch is None:
        g_torch = system.g_torch

    R_inv_np = numpy.linalg.inv(system.R)
    R_inv_th = torch.tensor(R_inv_np, dtype=torch.float32, device=device)  # (m, m)

    # Optionally compute V(0), ∇V(0) once (used only if remove_affine_at_origin)
    grad0_th = None
    V0_val = None
    if remove_affine_at_origin:
        x0 = torch.zeros((1, len(system.symbolic_vars)), dtype=torch.float32, device=device, requires_grad=True)
        V0 = net(x0)                         # shape (1,1) or (1,)
        V0_val = V0.detach().cpu().numpy().item() if V0.numel() == 1 else V0.detach().cpu().numpy().tolist()

        # ∇V(0)
        (dVdx0,) = torch.autograd.grad(V0.sum(), x0, create_graph=False)
        grad0_th = dVdx0.view(1, -1, 1).detach()  # (1, n, 1)
        print("V(0) =", V0_val)
        print("∇V(0) =", grad0_th.view(-1).cpu().numpy().tolist())

    def u_func_torch(x_numpy):
        x_th = torch.tensor(x_numpy, dtype=torch.float32, device=device)
        x_th = torch.atleast_2d(x_th)                     # (N, n)
        x_th.requires_grad_(True)

        V = net(x_th)                                     # (N,1) or (N,)
        V = V.view(-1, 1)

        # grad V(x): (N, n, 1)
        (dVdx,) = torch.autograd.grad(V.sum(), x_th, create_graph=False, retain_graph=False)
        gradV = dVdx.view(x_th.shape[0], -1, 1)

        if remove_affine_at_origin and grad0_th is not None:
            gradV = gradV - grad0_th                      # broadcast over batch

        # g(x): (N, n, m)
        g = g_torch(x_th)                                 # your g_torch returns (N, n, m)
        if g.dim() == 2:                                  # tolerate legacy (N, n) for m=1
            g = g.unsqueeze(-1)

        # g^T gradV: (N, m, 1)
        gt_gradV = torch.bmm(g.transpose(1, 2), gradV)

        # u = -0.5 * clf_gain * R_inv * (g^T gradV): (N, m, 1)
        u = -0.5 * float(clf_gain) * torch.matmul(R_inv_th, gt_gradV.squeeze(-1).T).T.unsqueeze(-1)

        return u.detach().cpu().numpy().squeeze(-1)

    u_func_torch.is_numpy_func = True
    return u_func_torch
    

def closed_loop_system_from_Zubov_HJB(net, system, mu=0.1):
    V_net = extract_sympy_Net(net)
    print("V done")

    u_expr = get_controller_expr_from_Net(net, system.R, system.symbolic_g, system.symbolic_vars)
    print("u done")
 
    scaling_factor = mu * (1 - V_net)
    u_expr = u_expr / scaling_factor

    print("scaled u done")

    # Form the closed-loop dynamics by combining system dynamics with the controller
    f_u = get_closed_loop_f_expr(system.symbolic_f, system.symbolic_g, u_expr, system.symbolic_vars)
    print("f_u done")
    
    # Define the closed-loop system name
    sys_name = f"vdp_closed-loop_HJB_controller_{system.domain[0]}"
    
    # Create and return the closed-loop DynamicalSystem object
    closed_loop_sys = lyznet.DynamicalSystem(f_u, system.domain, sys_name)
    print("closed-loop system formed")
    
    return closed_loop_sys


def closed_loop_system_from_CLF_controller_dreal(net, system, clf_gain=1.0):
    print('_' * 50)
    print("Constructing closed-loop system from CLF controller...")
    t0 = time.perf_counter(); print("[START] closed_loop_from_CLF (dReal)", flush=True)

    # Symbols
    x_sy = list(system.symbolic_vars)
    x_dr = [dreal.Variable(str(v)) for v in x_sy]
    subs  = dict(zip(x_sy, x_dr))

    # V(x) in SymPy (cheap) → dReal (cheap)
    V_sy = extract_sympy_Net(net)
    t1 = time.perf_counter(); print(f"[TIME ] extract V: {t1 - t0:.3f}s", flush=True)

    V_dr = sympy_to_dreal(V_sy, subs)

    # ∇V via dReal (fast) → back to SymPy
    t = time.perf_counter()
    gradV_dr = [V_dr.Differentiate(v) for v in x_dr]
    gradV_sy = sympy.Matrix([dreal_to_sympy(d, x_sy) for d in gradV_dr])  # (n×1)
    t2 = time.perf_counter(); print(f"[TIME ] grad V (dReal): {t2 - t:.3f}s", flush=True)

    # u = -0.5 * clf_gain * R^{-1} g^T ∇V  (all matmuls via dReal-backed helper)
    R_inv_sy = sympy.Matrix(system.R).inv()
    g_sy = sympy.Matrix(system.symbolic_g)

    t = time.perf_counter()
    gt_gradV_sy = sympy_matrix_multiply_dreal(g_sy.T, gradV_sy, x_sy)         # (m×1)
    u_sy = -sympy.Float(0.5)*clf_gain * sympy_matrix_multiply_dreal(R_inv_sy, gt_gradV_sy, x_sy)
    t3 = time.perf_counter(); print(f"[TIME ] build u (dReal): {t3 - t:.3f}s", flush=True)
    print("Symbolic expression of u computed!", flush=True)

    # f_cl = f + g u  (helper already uses dReal-backed multiply)
    t = time.perf_counter()
    f_u_sy = get_closed_loop_f_expr(system.symbolic_f, system.symbolic_g, u_sy, x_sy)
    t4 = time.perf_counter(); print(f"[TIME ] build f_u: {t4 - t:.3f}s", flush=True)
    print("Symbolic expression of f_u computed!", flush=True)

    # Wrap
    sys_name = f"{system.name}_closed_loop_CLF_gain={clf_gain}"
    closed_loop_sys = lyznet.DynamicalSystem(f_u_sy, system.domain, sys_name)
    t5 = time.perf_counter(); print(f"[TIME ] wrap sys: {t5 - t4:.3f}s", flush=True)
    print(f"[TOTAL] closed_loop_from_CLF (dReal): {t5 - t0:.3f}s", flush=True)

    # use the same quadratic CLF as quadratic LF
    closed_loop_sys.P = system.P
    return closed_loop_sys


def read_controller_from_Net_dreal(net, symbolic_vars):
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    u_net_dreal = lyznet.extract_dreal_UNet(net, dreal_vars)
    u_matrix_sympy = [sympy.sympify(str(expr), evaluate=False) 
                      for expr in u_net_dreal]
    return u_matrix_sympy


def read_controller_from_HomoNet_dreal(net, symbolic_vars):
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    u_net_dreal, _ = lyznet.extract_dreal_HomoUNet(net, dreal_vars)
    u_matrix_sympy = [sympy.sympify(str(expr), evaluate=False) 
                      for expr in u_net_dreal]
    return u_matrix_sympy


def dreal_to_z3(dreal_expr, z3_variables):
    dreal_expr_str = str(dreal_expr)
    var_map = {f"x{i}": var for i, var in enumerate(z3_variables, start=1)}
    
    for dreal_name, z3_var in var_map.items():
        dreal_expr_str = dreal_expr_str.replace(dreal_name, f"var_map['{dreal_name}']")
    
    z3_expr = eval(dreal_expr_str, {"var_map": var_map, "z3": z3})    
    return z3_expr


def dreal_to_sympy(dreal_expr, sympy_variables):
    dreal_expr_str = str(dreal_expr)
    var_map = {f"x{i}": var for i, var in enumerate(sympy_variables, start=1)}

    # Replace dReal's Variable representation with the corresponding SymPy symbols
    for dreal_name, sympy_var in var_map.items():
        dreal_expr_str = dreal_expr_str.replace(f"Variable('{dreal_name}')", f"var_map['{dreal_name}']")
        dreal_expr_str = dreal_expr_str.replace(dreal_name, f"var_map['{dreal_name}']")
    
    # Replace "pow" with "sympy.Pow" for compatibility with SymPy
    dreal_expr_str = dreal_expr_str.replace("pow", "sympy.Pow")

    eval_context = {
        "var_map": var_map,
        "sympy": sympy,
        "tanh": sympy.tanh,
        "sin": sympy.sin,
        "cos": sympy.cos,
        "cosh": sympy.cosh,
        "sinh": sympy.sinh,
        "exp": sympy.exp,
        "log": sympy.log,
        "sqrt": sympy.sqrt,
        "atan": sympy.atan,
        "asin": sympy.asin,
        "acos": sympy.acos,
        "abs": sympy.Abs,
        "Pow": sympy.Pow  # Explicit mapping for SymPy's power function
    }

    try:
        sympy_expr = eval(dreal_expr_str, eval_context)
        return sympy_expr
    except Exception as e:
        print(f"Error converting dreal expression: {dreal_expr_str}")
        raise e


def simplify_dreal_expression(expr, dreal_vars):
    sympy_vars = [sympy.symbols(str(var)) for var in dreal_vars]
    expr_sympy = lyznet.utils.dreal_to_sympy(expr, sympy_vars)
    simplified_expr_sympy = sympy.simplify(sympy.expand((expr_sympy)))
    subs = {sym: dreal_var for sym, dreal_var in zip(sympy_vars, dreal_vars)}
    simplified_expr_dreal = lyznet.utils.sympy_to_dreal(simplified_expr_sympy, subs)
    return simplified_expr_dreal


def compose_dreal_expressions(g_expr, y_vars, f_exprs, x_vars):
    if len(y_vars) != len(f_exprs):
        raise ValueError("Length of y_vars must match the length of f_exprs.")
    
    subs = {y_var: f_expr for y_var, f_expr in zip(y_vars, f_exprs)}
    g_of_f_x = g_expr.Substitute(subs)
    return g_of_f_x


def compute_jacobian_np_dreal(symbolic_f, symbolic_vars, point=None):
    if point is None:
        point = [0] * len(symbolic_vars)
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    dreal_f = [sympy_to_dreal(f, dict(zip(symbolic_vars, dreal_vars))) 
               for f in symbolic_f]
    jacobian_dreal = [[func.Differentiate(var) for var in dreal_vars] 
                      for func in dreal_f]
    substitution_dict = {var: val for var, val in zip(dreal_vars, point)}
    evaluated_jacobian = [[element.Substitute(substitution_dict).Evaluate() 
                          for element in row] for row in jacobian_dreal]
    return numpy.array(evaluated_jacobian)


def evaluate_at_origin_dreal(u_expr, symbolic_vars):
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    dreal_u_expr = [sympy_to_dreal(f, dict(zip(symbolic_vars, dreal_vars))) 
                    for f in u_expr]
    substitution_dict = {var: 0 for var in dreal_vars}
    evaluated_u_expr = [element.Substitute(substitution_dict).Evaluate() 
                        for element in dreal_u_expr]
    return numpy.array(evaluated_u_expr)


def compute_jacobian_sp_dreal(symbolic_f, symbolic_vars):
    dreal_vars = [dreal.Variable(str(v)) for v in symbolic_vars]
    dreal_f = [sympy_to_dreal(f, dict(zip(symbolic_vars, dreal_vars))) 
               for f in symbolic_f]
    jacobian_dreal = [[func.Differentiate(var) for var in dreal_vars] 
                      for func in dreal_f]
    jacobian_sympy = sympy.Matrix([[sympy.sympify(str(entry)) for entry in row] 
                                   for row in jacobian_dreal])
    return jacobian_sympy


def get_x_bound(x, xlim): 
    bounds_conditions = []
    for i in range(len(xlim)):
        lower_bound = x[i] >= xlim[i][0]
        upper_bound = x[i] <= xlim[i][1]
        bounds_conditions.append(dreal.logical_and(lower_bound, upper_bound))
    all_bounds = dreal.logical_and(*bounds_conditions)
    return all_bounds


def get_bound(x, xlim, V, c1_V=0.0, c2_V=1.0): 
    bounds_conditions = []
    for i in range(len(xlim)):
        lower_bound = x[i] >= xlim[i][0]
        upper_bound = x[i] <= xlim[i][1]
        bounds_conditions.append(dreal.logical_and(lower_bound, upper_bound))
    all_bounds = dreal.logical_and(*bounds_conditions)
    c1_V = dreal.Expression(c1_V)
    c2_V = dreal.Expression(c2_V)
    vars_in_bound = dreal.logical_and(c1_V <= V, V <= c2_V)
    x_bound = dreal.logical_and(all_bounds, vars_in_bound)
    return x_bound


def get_boundary(x, xlim, h_dreal):
    bounds = []
    for i in range(len(xlim)):
        bounds.append(dreal.logical_and(x[i] >= xlim[i][0], x[i] <= xlim[i][1]))
    all_bounds = dreal.logical_and(*bounds)
    on_h_eq_1 = (h_dreal == dreal.Expression(1))
    return dreal.logical_and(all_bounds, on_h_eq_1)


def config_dReal(number_of_jobs=None, tol=None):
    config = dreal.Config()
    config.use_polytope_in_forall = True
    config.use_local_optimization = True
    config.precision = tol
    config.number_of_jobs = number_of_jobs
    return config


def test_volume(vdp_system, net, c2, data):
    x_data, y_data = data[:, :-1], data[:, -1]
    outputs = net(torch.Tensor(x_data)).squeeze().detach().numpy()
    print('_' * 50)
    print("Testing volume of sublevel set of neural Lyapunov function...")
    print(f"The size of data is {len(outputs)}")

    num_cases = numpy.count_nonzero(y_data < 1)
    print(f"The size of ROA (approximated by data) is {num_cases}")
    count = 0

    for i in range(len(outputs)):
        if outputs[i] <= c2:
            count += 1

    ratio = count / num_cases * 100
    print(f"The approximate volume ratio of verified ROA is {ratio:.2f}%")

    return ratio


def test_volume_elm(system, weights, bias, beta, c2_V, test_data):
    x_data, y_data = test_data[:, :-1], test_data[:, -1]
    outputs = numpy.array(
        [numpy.dot(numpy.tanh(numpy.dot(x_point, weights.T) 
         + bias.squeeze(-1)), beta) for x_point in x_data]
        ).squeeze()
    print('_' * 50)
    print("Testing volume of sublevel set of neural Lyapunov function...")
    print(f"The size of data is {len(outputs)}")

    num_cases = numpy.count_nonzero(y_data < 1)
    print(f"The size of ROA (approximated by data) is {num_cases}")
    count = 0

    for output in outputs:
        if output <= c2_V:
            count += 1

    ratio = count / num_cases * 100 if num_cases > 0 else 0
    print(f"The approximate volume ratio of verified ROA is {ratio:.2f}%")

    return ratio


def test_volume_sos(vdp_system, func, c2, data):
    x_data, y_data = data[:, :-1], data[:, -1]
    x1, x2 = x_data[:, 0], x_data[:, 1]
    outputs = func(x1, x2)
    print('_' * 50)
    print("Testing volume of sublevel set of SOS Lyapunov function...")
    print(f"The size of data is {len(outputs)}")

    num_cases = numpy.count_nonzero(y_data < 1)
    print(f"The size of ROA (approximated by data) is {num_cases}")
    count = 0

    for i in range(len(outputs)):
        if outputs[i] <= c2:
            count += 1

    ratio = count / num_cases * 100
    print(f"The approximate volume ratio of verified ROA is {ratio:.2f}%")

    return ratio


def compute_rho_r_from_h(system, h_sympy, tol=1e-4, number_of_jobs=32, accuracy=1e-6):
    """
    Compute:
        h_min = min_{x in X} h(x)
        rho = 2 * (1 - h_min)
        r = (1 - h(0)) / 2
    using dReal and lyznet.utils.bisection_lub.
    """
    # dReal setup
    x_sy = list(system.symbolic_vars)
    x = [dreal.Variable(f"x{i}") for i in range(1, len(x_sy) + 1)]
    subs = dict(zip(x_sy, x))
    h_dr = lyznet.utils.sympy_to_dreal(h_sympy, subs)
    config = lyznet.utils.config_dReal(number_of_jobs=number_of_jobs, tol=tol)

    # domain: ∧_i (lo_i ≤ x_i ≤ hi_i)
    in_domain = dreal.logical_and(*[
        dreal.logical_and(x[i] >= float(lo), x[i] <= float(hi))
        for i, (lo, hi) in enumerate(system.domain)
    ])

    # SAT test: ∃x∈X s.t. h(x) ≤ t
    def SAT_for_t(t):
        cond = dreal.logical_and(in_domain, h_dr <= dreal.Expression(float(t)))
        return dreal.CheckSatisfiability(cond, config)

    # initial bracketing
    h_func = sympy.lambdify(x_sy, h_sympy, "math")
    x_mid = [(lo + hi) / 2 for (lo, hi) in system.domain]
    try:
        h_mid = float(h_func(*x_mid))
    except Exception:
        h_mid = 0.0

    t_lo, t_hi = h_mid - 1.0, h_mid + 1.0
    while SAT_for_t(t_hi) is None and t_hi < 1e3:
        t_hi += 1.0
    while SAT_for_t(t_lo) is not None and t_lo > -1e3:
        t_lo -= 1.0

    # bisection
    h_min = lyznet.utils.bisection_lub(SAT_for_t, t_lo, t_hi, accuracy)
    h_min = float(h_min) if h_min is not None else h_mid

    # compute rho, r
    try:
        h0 = float(h_func(*([0.0] * len(x_sy))))
    except Exception:
        h0 = float(h_func(*x_mid))
    rho = 2 * (1 - h_min)
    r = (1 - h0) / 2

    print(f"[INFO] h_min={h_min:.6f}, rho={rho:.6f}, r={r:.6f}")
    return rho, r

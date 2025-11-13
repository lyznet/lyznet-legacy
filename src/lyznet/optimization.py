import numpy as np
from scipy.optimize import linprog
import sympy as sp
import lyznet
from itertools import combinations
import time


def LP_global_lf_synthesis(system, terms, num_samples=500, 
                           symbolic_reduction=False, 
                           CEGIS=False, max_iters=10,
                           return_weak=False, LaSalle=False,
                           time_out=60):
    """
    LP-based Global Lyapunov function synthesis with an optional CEGIS loop.

    Args:
    - system: The dynamical system, containing symbolic_vars (state variables) and symbolic_f (dynamics).
    - terms: List of SymPy expressions representing the monomial terms for the Lyapunov candidate.
    - num_samples: Number of random samples in the state space for constraint generation.
    - symbolic_reduction: Boolean indicating if we want to apply symbolic reduction on the terms.
    - CEGIS: Boolean indicating if CEGIS should be used for iterative synthesis.
    - max_iters: Maximum number of CEGIS iterations.

    Returns:
    - V_solution: The Lyapunov function candidate if synthesis is successful, else None.
    """
    # Generate symbolic function list based on reduction setting
    print('_' * 50)
    if symbolic_reduction:
        print(f"Computing Lyapunov condition with LP-CEGIS-SR and {num_samples} samples:")
        sympy_func_list, _ = lyznet.generate_lyap_template(system, terms)

    else:
        sympy_func_list = terms
        print(f"Computing Lyapunov condition with LP-CEGIS and {num_samples} samples:")

    start_time = time.time()

    # Generate random samples within the specified domain
    samples = generate_random_samples(system.domain, num_samples=num_samples)

    # Initialize lists for LP constraints
    A_ub = []  # Coefficients matrix for inequality constraints
    b_ub = []  # Right-hand side values for inequalities

    # Precompute gradients and functions
    grad_func_list = [sp.Matrix([sp.diff(term, var) for var in system.symbolic_vars]).dot(system.symbolic_f) for term in sympy_func_list]
    grad_numpy_func_list = [sp.lambdify(system.symbolic_vars, grad_term, "numpy") for grad_term in grad_func_list]
    numpy_func_list = [sp.lambdify(system.symbolic_vars, term, "numpy") for term in sympy_func_list]

    # Calculate degrees of terms
    grad_degrees = [max(term.as_poly().degree_list()) for term in grad_func_list]
    
    min_DV_degree = min(grad_degrees)
    max_DV_degree = max(grad_degrees)

    # print("min_DV_degree: ", min_DV_degree)
    # print("max_DV_degree: ", max_DV_degree)

    monomial_degrees = [
        sum(monomial.as_poly().degree_list()) 
        for term in sympy_func_list 
        for monomial in term.as_ordered_terms()
    ]

    min_V_degree = min(monomial_degrees)
    max_V_degree = max(monomial_degrees)

    # print("min_V_degree: ", min_V_degree)
    # print("max_V_degree: ", max_V_degree)

    # Construct LP constraints for each sample
    def add_constraints_for_sample(sample):
        V_constraints = []   # V(x) > 0 constraints
        LfV_constraints = [] # ∇V · f < 0 constraints
        norm_x_squared = sum(val**2 for val in sample)
        mu = 0.01

        # Calculate bound values for V and ∇V · f separately
        bound_V_value = mu * min(norm_x_squared**(min_V_degree / 2), norm_x_squared**(max_V_degree / 2))
        
        if return_weak or LaSalle:
            bound_DV_value = 0
        else:
            bound_DV_value = mu * min(norm_x_squared**(min_DV_degree / 2), norm_x_squared**(max_DV_degree / 2))

        for np_func, grad_np_func in zip(numpy_func_list, grad_numpy_func_list):
            v_i_val = np_func(*sample)
            grad_v_i_f_val = grad_np_func(*sample)
            V_constraints.append(v_i_val)
            LfV_constraints.append(grad_v_i_f_val)

        A_ub.append([-val for val in V_constraints])
        b_ub.append(-bound_V_value)
        A_ub.append([val for val in LfV_constraints])
        b_ub.append(-bound_DV_value)

    for sample in samples:
        add_constraints_for_sample(sample)

    if CEGIS and return_weak:
        LaSalle = True

    # CEGIS loop        
    for iteration in range(max_iters if CEGIS else 1):
        # Define the LP objective as zero (feasibility problem)
        c = [0] * len(sympy_func_list)

        label = "LP-CEGIS-SR" if symbolic_reduction else "LP-CEGIS"
        print(f"\n--- {label} Iteration {iteration + 1} ---")
        print("Solving LP ... ")
        
        lyznet.tik()
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, method='highs')
        lyznet.tok()

        if res.success:
            # with rounding (to two decimal points)            
            solution = {coeff: sp.Rational(str(round(res.x[i], 2))) for i, coeff in enumerate(sympy_func_list)}
            
            # without rounding 
            # solution = {coeff: sp.Rational(str(res.x[i])) for i, coeff in enumerate(sympy_func_list)}
            
            V_solution = sum(c * term for c, term in zip(solution.values(), sympy_func_list))
            print("Candidate Lyapunov function computed with LP.")
            print("V = ", V_solution)

            # If CEGIS is enabled, verify the solution with the global LF verifier
            if CEGIS:
                verified, counterexample = lyznet.z3_global_lf_verifier(system, V_sympy=V_solution, LaSalle=LaSalle, time_out=time_out)
                if verified:
                    print(f"Feasible Lyapunov function found after iteration {iteration + 1}:", V_solution)
                    end_time = time.time()
                    print("Elapsed time:", end_time - start_time, "seconds")
                    return V_solution
                elif counterexample is not None:
                    print(f"Counterexample found in iteration {iteration + 1}: {counterexample}")
                    add_constraints_for_sample(counterexample)
                else:
                    print(f"Z3 verification failed with no counterexample (likely timeout) at iteration {iteration + 1}.")
                    break  # Exit CEGIS loop early                    
            else:
                print("Feasible Lyapunov function found:", V_solution)
                end_time = time.time()
                print("Elapsed time:", end_time - start_time, "seconds")
                return V_solution
        else:
            print("No feasible solution found.")
            return None

    print("No feasible Lyapunov function found after CEGIS iterations.")
    return None


def LP_global_clf_synthesis(system, terms, num_samples=500,
                            CEGIS=True, max_iters=20,
                            time_out=60):
    """
    LP-based synthesis of a polynomial CLF V(x)=sum_i c_i * term_i(x) for a control-affine system
    with unbounded input u. Uses CEGIS with a verifier that searches x such that:
        LgV(x)=0 and LfV(x) < 0.
    Random samples are used only for positivity of V; counterexamples supply LfV rows.
    """

    print('_' * 50)
    print(f"Computing CLF with LP-CEGIS and {num_samples} positivity samples:")

    x_syms = list(system.symbolic_vars)
    f_syms = list(system.symbolic_f)

    # Precompute ∇term_i · f (symbolic) and lambdify both term and Lf-term
    grad_term_dot_f = []
    for term in terms:
        grad_i = sp.Matrix([sp.diff(term, v) for v in x_syms])
        grad_term_dot_f.append(sp.simplify((grad_i.T * sp.Matrix(f_syms))[0]))

    term_np = [sp.lambdify(x_syms, t, 'numpy') for t in terms]
    lf_np = [sp.lambdify(x_syms, gi, 'numpy') for gi in grad_term_dot_f]

    # Degree bookkeeping for sample-scaled margins
    deg_terms = [sp.Poly(t, *x_syms).total_degree() for t in terms]
    min_V_degree = max(2, min(deg_terms))
    grad_degrees = [sp.Poly(g, *x_syms).total_degree() if g.free_symbols else 0 for g in grad_term_dot_f]
    min_DV_degree = min(grad_degrees) if len(grad_degrees) > 0 else 0
    max_V_degree = max(deg_terms) if len(deg_terms) > 0 else min_V_degree
    max_DV_degree = max(grad_degrees) if len(grad_degrees) > 0 else 0

    # LP storage
    A_ub, b_ub = [], []

    # Positivity samples (same structure as LF synthesis, LfV not added here)
    samples = generate_random_samples(system.domain, num_samples=num_samples)
    def add_constraints_for_sample(sample):
        """Adds positivity constraint for V at a random sample (no LfV row here)."""
        V_row = []
        norm_x2 = float(np.dot(sample, sample))
        mu = 0.01
        bound_V_value = mu * min(norm_x2**(min_V_degree/2), norm_x2**(max_V_degree/2))
        for np_func in term_np:
            V_row.append(np_func(*sample))
        A_ub.append([-val for val in V_row])
        b_ub.append(-bound_V_value)

    for s in samples:
        add_constraints_for_sample(s)

    # Counterexample constraints (LfV strict at Z := {LgV=0})
    def add_constraints_for_counterexample(x_cex):
        """Adds a strict LfV row at the counterexample (same row-building style as positivity)."""
        x = np.asarray(x_cex, dtype=float)
        Lf_row = [lf(*x) for lf in lf_np]
        norm_x2 = float(np.dot(x, x))
        mu = 0.01
        # scale strictness like the LF construction so it is not zero at the same point
        bound_DV_value = mu * min(norm_x2**(min_DV_degree/2), norm_x2**(max_DV_degree/2))
        delta = max(1e-6, bound_DV_value)
        print("delta: ", delta)
        # LfV(x*) ≤ -delta  →  A_ub row = +Lf_row, b_ub = -delta
        A_ub.append(Lf_row)
        b_ub.append(-delta)

    # CEGIS loop
    t0 = time.time()
    for it in range(1 if not CEGIS else max_iters):
        c = [0.0] * len(terms)
        res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), method='highs')
        if not res.success:
            print(f"LP infeasible at iteration {it+1}")
            return None

        # # # Build candidate V with LP solution (rounded)
        # coeffs = [sp.Rational(str(round(c, 6))) for c in res.x]  # round to 6 decimals for readability
        # V_sympy = sum(c * term for c, term in zip(coeffs, terms))

        # Build candidate V with LP solution (exact rational)
        coeffs = res.x 
        V_sympy = sum(sp.Rational(str(coeffs[i])) * terms[i] for i in range(len(terms)))

        print("[LP] coeffs:", coeffs)

        A = np.asarray(A_ub, float); b = np.asarray(b_ub, float)
        slack = b - A.dot(coeffs)
        print("[LP] rows:", A.shape[0], "vars:", A.shape[1])
        print("[LP] min_slack:", slack.min(), "max_slack:", slack.max())
        viol_idx = np.where(slack < -1e-12)[0]
        print("[LP] violating_rows_idx (first 10):", viol_idx[:10].tolist())
        if viol_idx.size:
            i = int(viol_idx[0])
            print("[LP] first_violation: i=", i)
            print("     A[i]·c =", float(A[i].dot(coeffs)), "  b[i] =", float(b[i]), "  slack[i] =", float(slack[i]))
        
        V_sympy = sp.simplify(sp.expand(V_sympy))
        print(f"[iter {it}] candidate V:", V_sympy)

        if not CEGIS:
            return V_sympy

        # Verify CLF (uses LgV=0 ⇒ LfV<0 and V>0 away from origin)
        verified, x_cex = lyznet.z3_global_clf_verifier(system, V_sympy=V_sympy)
        if verified:
            print(f"Verified CLF after {it} iteration(s).")
            print("Elapsed time: %.3fs" % (time.time() - t0))
            return V_sympy

        if x_cex is not None:
            add_constraints_for_counterexample(x_cex)
            print(f"  added LfV row at counterexample x* = {np.array(x_cex, float)}")
        else:
            print("Verifier inconclusive; returning current candidate.")
            return V_sympy

    print("Max iterations reached without full verification.")
    return V_sympy


def generate_random_samples(domain, num_samples=50, num_subspace_samples=1):
    """
    Generates random samples within the specified domain, including samples 
    with specific subspaces where at least one dimension vanishes.

    Args:
        domain: List of (min, max) tuples for each dimension.
        num_samples: Number of fully random samples in the state space.
        num_subspace_samples: Number of samples to generate for each subspace.

    Returns:
        List of sample points in the domain.
    """
    d = len(domain)  # Dimension of the domain
    samples = []

    # Fully random samples
    for _ in range(num_samples):
        sample = [np.random.uniform(bounds[0], bounds[1]) for bounds in domain]
        samples.append(sample)

    # Generate samples for each subspace
    for k in range(1, d):
        for zero_dims in combinations(range(d), k):
            for _ in range(num_subspace_samples):
                sample = [np.random.uniform(bounds[0], bounds[1]) if i not in zero_dims else 0 for i, bounds in enumerate(domain)]
                samples.append(sample)

    return samples


# def get_QP_controller(system, W_numpy, grad_W_numpy, c=1.0, u_domain=None, eps=1e-12):
#     """
#     Box-constrained CLF-QP (no slack):  minimize 0.5||u||^2
#     s.t.  a + b·u <= -c W(x),  with u ∈ [u_min, u_max] (box) if given.
#       a = ∇W·f(x),  b = ∇W·g(x)  (shape m)

#     Assumes:
#       system.f_numpy_vectorized : (N,d)->(N,d)
#       system.g_numpy_vectorized : (N,d)->(N,d,m)

#     Returns u_func(*args) that accepts (N,d) or (x1,x2,...,xd) and returns (N,m).
#     """
#     import numpy as np

#     f_numpy = system.f_numpy_vectorized
#     g_numpy = system.g_numpy_vectorized

#     if u_domain is not None:
#         u_min = np.asarray([lo for lo, _ in u_domain], float)
#         u_max = np.asarray([hi for _, hi in u_domain], float)
#         assert u_min.shape == u_max.shape
#     else:
#         u_min = u_max = None  # interpreted as unbounded

#     def _stack_inputs(*args):
#         if len(args) == 1:
#             return np.atleast_2d(np.asarray(args[0], float))  # (N,d)
#         return np.column_stack([np.asarray(a, float).ravel() for a in args])

#     def _call_vec(func, X):
#         try:
#             y = func(X)  # funcs that take (N,d)
#         except TypeError:
#             y = func(*[X[:, i] for i in range(X.shape[1])])  # funcs that take (x1,...)
#         return np.asarray(y, float)

#     def _proj_halfspace_box_min_norm(b, rhs, u_min, u_max):
#         """
#         Solve min 0.5||u||^2 s.t. b·u <= rhs, u ∈ [u_min,u_max] (elementwise).
#         If box is None, returns classical projection onto half-space:
#             u* = 0 if 0 satisfies; else u* = (rhs / ||b||^2) b.
#         With box: KKT gives u_i(λ) = clip(-λ b_i, [u_min_i,u_max_i]).
#         Find λ >= 0 s.t. s(λ)=b·u(λ)=rhs by 1D bisection. If infeasible (even all-saturated
#         gives s(∞) > rhs), return u at large λ (most negative along b within box).
#         """
#         m = b.shape[0]

#         # Unbounded case
#         if u_min is None:
#             if rhs >= 0.0:
#                 return np.zeros(m)
#             bn = np.dot(b, b) + eps
#             return (rhs / bn) * b

#         # If 0 already feasible, it's the min-norm solution.
#         if rhs >= 0.0:
#             return np.zeros(m)

#         # Precompute saturation thresholds for each coord.
#         # For b_i > 0: u_i(λ) = clip(-λ b_i, [u_min,u_max]) decreases with λ
#         # For b_i < 0: same monotonicity holds for s(λ)=Σ b_i u_i(λ)
#         def u_of_lambda(lmbda):
#             u = -lmbda * b
#             if u_min is not None:
#                 u = np.minimum(np.maximum(u, u_min), u_max)
#             return u

#         # s(λ) is monotone nonincreasing. Need s(λ*) = rhs if possible.
#         s0 = 0.0  # at λ=0
#         if s0 <= rhs + 1e-14:
#             return np.zeros(m)

#         # Find an upper λ where all coords are saturated (or big enough)
#         # Compute per-dim λ at which -λ b_i hits a bound, take a big multiple of max.
#         lambdas_hit = []
#         for i in range(m):
#             bi = b[i]
#             if abs(bi) < eps:
#                 continue
#             # Solve -λ bi = bound  →  λ = -bound/bi
#             cand = []
#             if np.isfinite(u_min[i]):
#                 cand.append(-u_min[i] / bi)
#             if np.isfinite(u_max[i]):
#                 cand.append(-u_max[i] / bi)
#             # Keep positive lambdas
#             lambdas_hit += [c for c in cand if c > 0]
#         lam_hi = (max(lambdas_hit) if lambdas_hit else 1.0) * 10.0 + 1.0

#         # Ensure lam_hi large enough
#         for _ in range(8):
#             if np.dot(b, u_of_lambda(lam_hi)) <= rhs:
#                 break
#             lam_hi *= 2.0

#         # If even at huge λ the constraint is still violated, return saturated.
#         s_hi = np.dot(b, u_of_lambda(lam_hi))
#         if s_hi > rhs + 1e-14:
#             return u_of_lambda(lam_hi)

#         # Bisection on λ for s(λ) = rhs
#         lam_lo, lam_hi = 0.0, lam_hi
#         for _ in range(60):
#             lam_mid = 0.5 * (lam_lo + lam_hi)
#             s_mid = np.dot(b, u_of_lambda(lam_mid))
#             if s_mid <= rhs:
#                 lam_hi = lam_mid
#             else:
#                 lam_lo = lam_mid
#         return u_of_lambda(lam_hi)

#     def u_func(*args):
#         X = _stack_inputs(*args)                      # (N,d)
#         N, d = X.shape

#         W = _call_vec(W_numpy, X).reshape(-1)         # (N,)
#         gradW = _call_vec(grad_W_numpy, X)            # (N,d)

#         f_val = _call_vec(f_numpy, X).reshape(N, d)   # (N,d)
#         g_val = _call_vec(g_numpy, X)                 # (N,d,m)
#         if g_val.ndim == 2:
#             g_val = g_val[np.newaxis, ...]
#         if g_val.shape[0] != N:
#             g_val = np.broadcast_to(g_val, (N,) + g_val.shape[1:])
#         _, _, m = g_val.shape

#         # Lie terms
#         a = np.einsum("nd,nd->n", gradW, f_val)       # (N,)
#         b = np.einsum("nd,ndm->nm", gradW, g_val)     # (N,m)
#         rhs = -c * W - a                               # (N,)

#         U = np.zeros((N, m), float)
#         if u_min is None:
#             for i in range(N):
#                 U[i] = _proj_halfspace_box_min_norm(b[i], rhs[i], None, None)
#         else:
#             u_min_row = np.broadcast_to(u_min, (N, m))
#             u_max_row = np.broadcast_to(u_max, (N, m))
#             for i in range(N):
#                 U[i] = _proj_halfspace_box_min_norm(b[i], rhs[i], u_min_row[i], u_max_row[i])
#         return U

#     u_func.is_numpy_func = True
#     return u_func


# def get_QP_controller(system, W_numpy, grad_W_numpy, c=1.0, eps=1e-12):
#     """
#     Box-constrained CLF-QP (no slack): minimize 0.5||u||^2
#     s.t. a + b·u <= -c W(x), with u ∈ [u_min, u_max] (box) if given.

#     a = ∇W·f(x),  b = ∇W·g(x) ∈ R^m
#     Assumes:
#       system.f_numpy_vectorized : (N,d)->(N,d)
#       system.g_numpy_vectorized : (N,d)->(N,d,m)

#     Returns u_func(*args) that accepts (N,d) or (x1,...,xd) and returns (N,m).
#     """
#     f_numpy = system.f_numpy_vectorized
#     g_numpy = system.g_numpy_vectorized

#     u_domain = system.u_domain 

#     if u_domain is not None:
#         u_min = np.asarray([lo for lo, _ in u_domain], dtype=float)
#         u_max = np.asarray([hi for _, hi in u_domain], dtype=float)
#         assert u_min.shape == u_max.shape
#     else:
#         u_min = u_max = None  # unbounded

#     def _stack_inputs(*args):
#         if len(args) == 1:
#             return np.atleast_2d(np.asarray(args[0], dtype=float))  # (N,d)
#         return np.column_stack([np.asarray(a, dtype=float).ravel() for a in args])

#     def _call_vec(func, X):
#         try:
#             y = func(X)  # funcs that take (N,d)
#         except TypeError:
#             y = func(*[X[:, i] for i in range(X.shape[1])])  # funcs that take (x1,...)
#         return np.asarray(y, dtype=float)

#     def _proj_halfspace_box_min_norm(b, rhs, u_min, u_max):
#         """
#         Solve min 0.5||u||^2 s.t. b·u <= rhs, u ∈ [u_min,u_max] (elementwise).
#         If box is None: projection onto half-space:
#             u* = 0 if 0 satisfies; else u* = (rhs / ||b||^2) b.
#         With box: KKT ⇒ u_i(λ) = clip(-λ b_i, [u_min_i,u_max_i]).
#         Find λ≥0 s.t. s(λ)=b·u(λ)=rhs by 1D bisection.
#         If infeasible even at saturation, return the saturated point.
#         """
#         b = np.asarray(b, dtype=float)
#         m = b.shape[0]

#         # Unbounded case
#         if u_min is None:
#             if rhs >= 0.0:
#                 return np.zeros(m, dtype=float)
#             bn = float(np.dot(b, b)) + eps
#             return (rhs / bn) * b

#         # If 0 already feasible, it's the min-norm solution.
#         if rhs >= 0.0:
#             # return projection of 0 into the box (handles boxes not containing 0)
#             return np.minimum(np.maximum(np.zeros(m, dtype=float), u_min), u_max)

#         # Handle b ≈ 0 separately: constraint is 0 <= rhs (infeasible if rhs<0)
#         if np.all(np.abs(b) < 1e-15):
#             # No direction helps; pick min-norm point in the box.
#             u0 = np.minimum(np.maximum(np.zeros(m, dtype=float), u_min), u_max)
#             return u0  # constraint remains violated but QP infeasible

#         def u_of_lambda(lmbda):
#             u = -lmbda * b
#             return np.minimum(np.maximum(u, u_min), u_max)

#         # Find a large λ where s(λ)=b·u(λ) <= rhs (if possible)
#         lambdas_hit = []
#         for i in range(m):
#             bi = b[i]
#             if abs(bi) < eps:
#                 continue
#             if np.isfinite(u_min[i]):
#                 cand = -u_min[i] / bi
#                 if cand > 0:
#                     lambdas_hit.append(cand)
#             if np.isfinite(u_max[i]):
#                 cand = -u_max[i] / bi
#                 if cand > 0:
#                     lambdas_hit.append(cand)
#         lam_hi = (max(lambdas_hit) if lambdas_hit else 1.0) * 10.0 + 1.0

#         for _ in range(8):
#             if float(np.dot(b, u_of_lambda(lam_hi))) <= rhs:
#                 break
#             lam_hi *= 2.0

#         s_hi = float(np.dot(b, u_of_lambda(lam_hi)))
#         if s_hi > rhs + 1e-14:
#             # even at saturation cannot meet the inequality → return saturated point
#             return u_of_lambda(lam_hi)

#         # Bisection for s(λ)=rhs
#         lam_lo = 0.0
#         for _ in range(60):
#             lam_mid = 0.5 * (lam_lo + lam_hi)
#             s_mid = float(np.dot(b, u_of_lambda(lam_mid)))
#             if s_mid <= rhs:
#                 lam_hi = lam_mid
#             else:
#                 lam_lo = lam_mid
#         return u_of_lambda(lam_hi)

#     def u_func(*args):
#         X = _stack_inputs(*args)                      # (N,d)
#         N, d = X.shape

#         W = _call_vec(W_numpy, X).reshape(-1)         # (N,)
#         gradW = _call_vec(grad_W_numpy, X)            # (N,d)

#         f_val = _call_vec(f_numpy, X).reshape(N, d)   # (N,d)
#         g_val = _call_vec(g_numpy, X)                 # (N,d,m)
#         if g_val.ndim == 2:
#             g_val = g_val[np.newaxis, ...]
#         if g_val.shape[0] != N:
#             g_val = np.broadcast_to(g_val, (N,) + g_val.shape[1:])
#         _, _, m = g_val.shape

#         # Lie terms
#         a = np.einsum("nd,nd->n", gradW, f_val)       # (N,)
#         b = np.einsum("nd,ndm->nm", gradW, g_val)     # (N,m)
#         rhs = -c * W - a                              # (N,)

#         U = np.zeros((N, m), dtype=float)
#         if u_min is None:
#             for i in range(N):
#                 U[i] = _proj_halfspace_box_min_norm(b[i], rhs[i], None, None)
#         else:
#             u_min_row = np.broadcast_to(u_min, (N, m))
#             u_max_row = np.broadcast_to(u_max, (N, m))
#             for i in range(N):
#                 U[i] = _proj_halfspace_box_min_norm(b[i], rhs[i], u_min_row[i], u_max_row[i])
#         return U

#     u_func.is_numpy_func = True
#     return u_func


def get_QP_controller(system, W_numpy, grad_W_numpy=None, c=1.0, eps=1e-12, h_fd=1e-6, use_osqp=False):
    """
    CLF-QP (no slack):  min 0.5||u||^2
    s.t. a + b·u <= -c W(x),  u ∈ [u_min, u_max] (box).
    If grad_W_numpy is None → central finite differences with step h_fd.
    Returns u_func(*args) that accepts (N,d) or (x1,...,xd) and returns (N,m).
    """
    f_numpy = system.f_numpy_vectorized
    g_numpy = system.g_numpy_vectorized
    u_domain = getattr(system, "u_domain", None)

    if u_domain is not None:
        u_min = np.asarray([lo for lo, _ in u_domain], dtype=float)  # (m,)
        u_max = np.asarray([hi for _, hi in u_domain], dtype=float)
        if u_min.shape != u_max.shape:
            raise ValueError("u_min/u_max shape mismatch.")
    else:
        u_min = u_max = None  # unbounded

    # ---------------- helpers ----------------
    def _stack_inputs(*args):
        if len(args) == 1:
            return np.atleast_2d(np.asarray(args[0], dtype=float))
        return np.column_stack([np.asarray(a, dtype=float).ravel() for a in args])

    def _call_vec(func, X):
        try:
            y = func(X)
        except TypeError:
            y = func(*[X[:, i] for i in range(X.shape[1])])
        return np.asarray(y, dtype=float)

    def _grad_fd_central(Wf, X):
        N, d = X.shape
        G = np.empty((N, d), dtype=float)
        for j in range(d):
            e = np.zeros((1, d), dtype=float); e[0, j] = 1.0
            Wp = _call_vec(Wf, X + h_fd * e).reshape(-1)
            Wm = _call_vec(Wf, X - h_fd * e).reshape(-1)
            G[:, j] = (Wp - Wm) / (2.0 * h_fd)
        return G

    def _proj_halfspace_box_min_norm_single(b, rhs, u_min, u_max):
        """
        Solve min 0.5||u||^2 s.t. b·u <= rhs, u ∈ [u_min,u_max].
        Robust per-sample 1-D solve (no broadcasting tricks).
        """
        b = np.asarray(b, float)
        m = b.size

        # Unbounded
        if u_min is None:
            if rhs >= 0.0:
                return np.zeros(m, float)
            bn = float(np.dot(b, b)) + eps
            return (rhs / bn) * b

        # If 0 is feasible → min-norm in box (projection of 0)
        if rhs >= 0.0:
            return np.minimum(np.maximum(0.0, u_min), u_max)

        # Degenerate b
        if np.all(np.abs(b) < 1e-15):
            return np.minimum(np.maximum(0.0, u_min), u_max)

        def u_of_lambda(lmbda):
            u = -lmbda * b
            return np.minimum(np.maximum(u, u_min), u_max)

        # Initial λ_hi from bound hits (positive only)
        lambdas_hit = []
        for i in range(m):
            bi = b[i]
            if abs(bi) < eps:
                continue
            if np.isfinite(u_min[i]):
                cand = -u_min[i] / bi
                if cand > 0:
                    lambdas_hit.append(cand)
            if np.isfinite(u_max[i]):
                cand = -u_max[i] / bi
                if cand > 0:
                    lambdas_hit.append(cand)
        lam_hi = (max(lambdas_hit) if lambdas_hit else 1.0) * 10.0 + 1.0

        # Grow lam_hi until feasible or saturated
        for _ in range(10):
            if float(np.dot(b, u_of_lambda(lam_hi))) <= rhs:
                break
            lam_hi *= 2.0

        s_hi = float(np.dot(b, u_of_lambda(lam_hi)))
        if s_hi > rhs + 1e-14:
            return u_of_lambda(lam_hi)  # infeasible even at saturation

        # Bisection
        lam_lo = 0.0
        for _ in range(60):
            lam_mid = 0.5 * (lam_lo + lam_hi)
            s_mid = float(np.dot(b, u_of_lambda(lam_mid)))
            if s_mid <= rhs:
                lam_hi = lam_mid
            else:
                lam_lo = lam_mid
        return u_of_lambda(lam_hi)

    def _qp_osqp_batch(b, rhs, u_min, u_max):
        import scipy.sparse as sp
        import osqp
        N, m = b.shape
        U = np.zeros((N, m), float)

        P = sp.eye(m, format="csc")
        q = np.zeros(m)

        # Prebuild identity once to reduce overhead
        I = sp.eye(m, format="csc")

        for i in range(N):
            A = sp.vstack([I, sp.csr_matrix(b[i][None, :])]).tocsc()
            l = np.hstack([u_min, -np.inf])
            u = np.hstack([u_max, rhs[i]])
            prob = osqp.OSQP()
            prob.setup(P=P, q=q, A=A, l=l, u=u, verbose=False, polish=True,
                       eps_abs=1e-10, eps_rel=1e-10, max_iter=2000)
            res = prob.solve()
            ui = res.x
            if ui is None or res.info.status_val not in (1, 2):  # solved/solved inaccurate
                ui = np.minimum(np.maximum(0.0, u_min), u_max)
            U[i] = ui
        return U

    # ---------------- controller ----------------
    def u_func(*args):
        X = _stack_inputs(*args)                 # (N,d)
        N, d = X.shape

        W = _call_vec(W_numpy, X).reshape(-1)
        gradW = _grad_fd_central(W_numpy, X) if grad_W_numpy is None else _call_vec(grad_W_numpy, X)

        f_val = _call_vec(f_numpy, X).reshape(N, d)
        g_val = _call_vec(g_numpy, X)
        if g_val.ndim == 2:
            g_val = np.broadcast_to(g_val, (N,) + g_val.shape)
        elif g_val.ndim == 3 and g_val.shape[0] != N:
            g_val = np.broadcast_to(g_val, (N,) + g_val.shape[1:])
        _, _, m = g_val.shape

        a = np.einsum("nd,nd->n", gradW, f_val)          # (N,)
        b = np.einsum("nd,ndm->nm", gradW, g_val)        # (N,m)
        rhs = -c * W - a                                 # (N,)

        if u_min is None:
            # Closed form per row (no box)
            bn = np.sum(b * b, axis=1) + eps
            lam = np.where(rhs >= 0.0, 0.0, rhs / bn)
            U = lam[:, None] * b
            return U

        if use_osqp:
            try:
                return _qp_osqp_batch(b, rhs, u_min, u_max)
            except Exception:
                pass  # fall back to bisection loop below

        # Safe per-sample solver (robust; avoids broadcasting issues)
        U = np.zeros((N, m), float)
        umin_row = np.broadcast_to(u_min, (N, m))
        umax_row = np.broadcast_to(u_max, (N, m))
        for i in range(N):
            U[i] = _proj_halfspace_box_min_norm_single(b[i], rhs[i], umin_row[i], umax_row[i])
        return U

    u_func.is_numpy_func = True
    return u_func

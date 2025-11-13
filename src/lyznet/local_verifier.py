import time 

import numpy as np
import dreal
import lyznet
import sympy as sp


def compositional_local_stability_verifier(system, tol=1e-4, accuracy=1e-5):
    def x_bound_c(vars_list, c):
        if not vars_list:
            return None
        
        subformulas = []
        for var in vars_list:
            subformula = dreal.logical_and(var <= c, var >= -c)
            subformulas.append(subformula)
        
        final_formula = dreal.logical_and(*subformulas)
        return final_formula

    config = lyznet.utils.config_dReal(number_of_jobs=32, tol=tol)
    epsilon = 1e-5

    # Create dReal variables based on the number of symbolic variables
    x = [
        dreal.Variable(f"x{i}") 
        for i in range(1, len(system.symbolic_vars) + 1)
        ]
    V = dreal.Expression(0)
    for i in range(len(x)):
        for j in range(len(x)):
            V += x[i] * system.P[i][j] * x[j]
    print('_' * 50)
    print("Verifying local stability using quadratic Lyapunov function and "
          "compositional analysis: ")
    print("x^TPx = ", V)

    # Create dReal expressions for f based on the symbolic expressions
    f = [
        lyznet.utils.sympy_to_dreal(
            expr, dict(zip(system.symbolic_vars, x))
            )
        for expr in system.symbolic_f
        ]

    Q = np.array(system.Q).astype(np.float64)
    r = np.min(np.linalg.eigvalsh(Q)) - epsilon

    g = [
        f[i] - sum(system.A[i][j] * x[j] for j in range(len(x))) 
        for i in range(len(x))
        ]

    Dg = [[None for _ in range(len(x))] for _ in range(len(g))]
    for i in range(len(g)):
        for j in range(len(x)):
            Dg[i][j] = g[i].Differentiate(x[j])

    P_Dg = np.dot(system.P, Dg)
    rows, cols = np.shape(P_Dg)
    variables = [f"x{i}" for i in range(1, len(system.symbolic_vars) + 1)]

    eig_P = np.linalg.eigvalsh(system.P)
    min_eig_P = eig_P[0] - epsilon

    dreal_vars_in_P_Dg = [[None for _ in range(cols)] for _ in range(rows)]
    for i in range(rows):
        for j in range(cols):
            expr = P_Dg[i][j]
            expr_str = expr.to_string()
            found_vars = [var for var in variables if var in expr_str]
            dreal_vars_in_P_Dg[i][j] = [x[variables.index(var)] 
                                        for var in found_vars]
                                        
    def Check_local_stability(c):
        frobenius_norm_sq_bound = 0.0
        x_norm_bound = np.sqrt(c/min_eig_P)
        bound_not_verified = False
        for i in range(rows):
            for j in range(cols):
                expr = P_Dg[i][j]
                x_bounds = x_bound_c(dreal_vars_in_P_Dg[i][j], x_norm_bound)

                def Check_P_Dg_ij_bound(c): 
                    condition = dreal.logical_imply(x_bounds, expr**2 <= c)
                    return dreal.CheckSatisfiability(
                        dreal.logical_not(condition), config
                        )
                if x_bounds is not None: 
                    c_best = lyznet.utils.bisection_lub(
                        Check_P_Dg_ij_bound, 0, 1000, accuracy
                        )
                else:
                    c_best = 0
                if c_best is not None:
                    frobenius_norm_sq_bound += c_best
                else:
                    bound_not_verified = True 

        if (2**2 * frobenius_norm_sq_bound <= r**2 and
                bound_not_verified is False):
            return None 
        else:
            return "Bound not verified!"

    start_time = time.time()
    c_best = lyznet.utils.bisection_glb(
        Check_local_stability, 0, 100, accuracy
        )
    end_time = time.time()
    print(f"Largest level set x^T*P*x <= {c_best} verified by linearization " 
          f"and compositional analysis.")
    print(f"Time taken for verification: {end_time - start_time} seconds.\n")    
    return c_best


def local_stability_verifier(system, tol=1e-4, accuracy=1e-5, h=None, 
                             c_max=1000):
    eigenvalues = np.linalg.eigvals(system.A)
    if system.system_type == "DiscreteDynamicalSystem":
        if any(np.abs(ev) > 1 + 1e-7 for ev in eigenvalues):
            print("The system is unstable.")
            return
        elif any(1 - 1e-7 < np.abs(ev) <= 1 + 1e-7 for ev in eigenvalues):
            print("The linearization is inconclusive for stability analysis.")
            return
    else:
        if any(np.real(ev) > 1e-7 for ev in eigenvalues):
            print("The system is unstable (continuous-time).")
            return
        elif any(-1e-7 < np.real(ev) < 1e-7 for ev in eigenvalues):
            print("The linearization is inconclusive for stability analysis.")
            return

    config = lyznet.utils.config_dReal(number_of_jobs=32, tol=tol)
    xlim = system.domain
    epsilon = 1e-4

    # Create dReal variables based on the number of symbolic variables
    x = [
        dreal.Variable(f"x{i}") 
        for i in range(1, len(system.symbolic_vars) + 1)
        ]
    V = dreal.Expression(0)
    for i in range(len(x)):
        for j in range(len(x)):
            V += x[i] * system.P[i][j] * x[j]
    print('_' * 50)
    print("Verifying local stability using quadratic Lyapunov function:")
    print("x^TPx = ", V)

    # Create dReal expressions for f based on the symbolic expressions
    f = [
        lyznet.utils.sympy_to_dreal(
            expr, dict(zip(system.symbolic_vars, x))
            )
        for expr in system.symbolic_f
        ]

    if system.system_type == "DiscreteDynamicalSystem":
        # Discrete-time Lyapunov condition: V(Ax) - V(x)
        Q = (system.A.T @ system.P @ system.A - system.P).astype(np.float64)
        r = np.max(np.abs(np.linalg.eigvals(Q))) - epsilon

        if r < 0:
            print("V(f) - V(x) is not negative definite: the system is not locally stable!")
            return None
    else:
        # Continuous-time Lyapunov condition: DV*f
        Q = (-system.P @ system.A - system.A.T @ system.P).astype(np.float64)
        r = np.min(np.linalg.eigvalsh(Q)) - epsilon

        if r < 0:
            print("V is not a Lyapunov function: DV*f is not negative definite!")
            return None

    g = [
        f[i] - sum(system.A[i][j] * x[j] for j in range(len(x))) 
        for i in range(len(x))
        ]

    Dg = [[None for _ in range(len(x))] for _ in range(len(g))]
    for i in range(len(g)):
        for j in range(len(x)):
            Dg[i][j] = g[i].Differentiate(x[j])

    P_Dg = np.dot(system.P, Dg)
    if system.system_type == "DiscreteDynamicalSystem": 
        A_P_Dg = np.dot(system.A.T, P_Dg)
        frobenius_norm_sq_A_P_Dg = sum(sum(m_ij**2 for m_ij in row) 
                                       for row in A_P_Dg)
        frobenius_norm_sq_Dg = sum(sum(m_ij**2 for m_ij in row) for row in Dg)
        P_norm = np.linalg.norm(system.P, ord=2)
        norm_sq_bound = 8*frobenius_norm_sq_A_P_Dg + 2*P_norm**2*frobenius_norm_sq_Dg**2
        hessian_condition = norm_sq_bound <= r**2
    else:
        # Frobenios norm as an overa-approximation of 2-norm
        # frobenius_norm_sq_P_Dg = sum(sum(m_ij**2 for m_ij in row) for row in P_Dg)
        # hessian_condition = (2**2 * frobenius_norm_sq_P_Dg) <= r**2
        P_Dg_symmetric = P_Dg + P_Dg.T
        # print("P_Dg_symmetric: ", P_Dg_symmetric)
        frobenius_norm_sq_P_Dg = sum(sum(m_ij**2 for m_ij in row) for row in P_Dg_symmetric)
        hessian_condition = frobenius_norm_sq_P_Dg <= r**2

    start_time = time.time()
    if dreal.CheckSatisfiability(dreal.logical_not(hessian_condition), config) is None:
        end_time = time.time()
        print("Global asymptotic stability verified by linearization!")
        print(f"Time taken for verification: {end_time - start_time}"
              " seconds.\n")
    else:
        print("Quadratic Lyapunov function can't verify global stability.\n"
              "Verifying local stability...")

    # add safety constraints
    if h is not None:
        h_conditions = [
            lyznet.utils.sympy_to_dreal(hi, dict(zip(system.symbolic_vars, x)))
            for hi in h
        ]
        safe_set = dreal.logical_and(*[hi < 1 for hi in h_conditions])  

    def Check_local_stability(c):    
        x_bound = lyznet.utils.get_bound(x, xlim, V, c2_V=c)
        stability = dreal.logical_imply(
            x_bound, hessian_condition
            )
        x_boundary = dreal.logical_or(x[0] == xlim[0][0], x[0] == xlim[0][1])
        for i in range(1, len(x)):
            x_boundary = dreal.logical_or(x[i] == xlim[i][0], x_boundary)
            x_boundary = dreal.logical_or(x[i] == xlim[i][1], x_boundary)
        set_inclusion = dreal.logical_imply(
            x_bound, dreal.logical_not(x_boundary)
            )
        condition = dreal.logical_and(stability, set_inclusion)

        if h is not None:
            safety = dreal.logical_imply(x_bound, safe_set)
            condition = dreal.logical_and(condition, safety)
        
        result = dreal.CheckSatisfiability(dreal.logical_not(condition), config)
        return result 

    start_time = time.time()
    c_best = lyznet.utils.bisection_glb(
        Check_local_stability, 0, c_max, accuracy
        )
    end_time = time.time()
    print(f"Largest level set x^T*P*x <= {c_best} verified by linearization.")
    print(f"Time taken for verification: {end_time - start_time} seconds.\n")
    return c_best


def ensure_hurwitz(A, B, P, K0=None, gamma_init=1.0, gamma_max=1e3, step=1.5, 
                   tol=1e-10):
    """
    If K0 makes S:=P(A+BK)+(A+BK)^T P ≺ 0, return K0.
    Else, search K = -gamma * B^T P (gamma ↑) until S ≺ 0.

    Returns: (K, gamma, eigs_Acl)
    """
    A = np.asarray(A, float); B = np.asarray(B, float); P = np.asarray(P, float)

    def lyap_ok(Acl):
        S = P @ Acl + Acl.T @ P
        lam_max = np.linalg.eigvalsh(0.5*(S+S.T)).max()
        return lam_max < -tol, lam_max

    def spec_ok(Acl):
        eigs = np.linalg.eigvals(Acl)
        return np.all(np.real(eigs) < 0), eigs

    # 1) Try K0
    if K0 is not None:
        K = np.asarray(K0, float)
        Acl = A + B @ K
        ok_lyap, lam_min = lyap_ok(Acl)
        if ok_lyap:
            _, eigs = spec_ok(Acl)
            return K, None, eigs  # accepted K0

    # 2) Search K = -gamma B^T P
    gamma = gamma_init
    while gamma <= gamma_max:
        K = -gamma * (B.T @ P)
        Acl = A + B @ K
        ok_lyap, lam_min = lyap_ok(Acl)
        if ok_lyap:
            _, eigs = spec_ok(Acl)
            return K, gamma, eigs
        gamma *= step

    raise RuntimeError("Failed to find stabilizing K with S ≺ 0 up to gamma_max.")


def local_stabilization_verifier(system, tol=1e-4, accuracy=1e-5, c_max=1000, 
                                 h=None):
    if system.P is None:
        print("Warning: P not available; cannot verify local stabilization with a quadratic CLF.")
        return
    
    print('_' * 50)
    print("Verifying stabilization by linear controller...")

    # Ensure Hurwitz (use provided K as warm start)
    K, _, _ = ensure_hurwitz(system.A, system.B, system.P, K0=system.K)

    print("K: ", K)

    # Closed-loop system xdot = f + g(Kx)
    u = sp.Matrix(K) * sp.Matrix(system.symbolic_vars)
    f_u = lyznet.get_closed_loop_f_expr(system.symbolic_f, system.symbolic_g, 
                                        u, system.symbolic_vars)
    closed_loop_sys = lyznet.DynamicalSystem(f_u, system.domain, system.name)
    print("closed_loop_sys.P: ", closed_loop_sys.P)
    closed_loop_sys.P = system.P  # reuse P from LQR
    print("closed_loop_sys.P: ", closed_loop_sys.P)

    # Inner/outer verified levels (unbounded-control analysis)
    c1_P = lyznet.local_stability_verifier(closed_loop_sys, h=h, tol=tol,
                                           accuracy=accuracy, c_max=c_max)
    c2_P = lyznet.quadratic_reach_verifier(closed_loop_sys, c1_P, c_max=c_max,
                                           tol=tol, accuracy=accuracy, h=h)

    # If neither u_norm_bound nor u_domain is present, return unbounded result
    has_box = getattr(system, "u_domain", None) is not None
    u_norm_bound = system.u_norm_bound
    has_ball = (u_norm_bound is not None) and (u_norm_bound >= 0)

    if not has_box and not has_ball:
        return c2_P

    print("Verifying local stabilization with bounded controls (conservative)...")
    if has_ball:
        print(f"Control bound: ||u||_2 ≤ {u_norm_bound}")
    elif has_box:
        print("Control bounds:", ", ".join([f"[{umin}, {umax}]" for (umin, umax) in system.u_domain]))

    config = lyznet.utils.config_dReal(number_of_jobs=32, tol=tol)

    # dReal variables
    x = [dreal.Variable(f"x{i}") for i in range(1, len(system.symbolic_vars) + 1)]

    # V(x) = xᵀ P x
    V = dreal.Expression(0)
    for i in range(len(x)):
        for j in range(len(x)):
            V += x[i] * float(system.P[i][j]) * x[j]

    # state domain box
    xlim = system.domain
    x_box = None
    for i, xi in enumerate(x):
        a, b = float(xlim[i][0]), float(xlim[i][1])
        term = dreal.logical_and(xi >= a, xi <= b)
        x_box = term if x_box is None else dreal.logical_and(x_box, term)

    # u = Kx
    K_np = np.array(K, dtype=float)
    u_exprs = []
    for r in range(K_np.shape[0]):
        expr = dreal.Expression(0)
        for c in range(K_np.shape[1]):
            expr += K_np[r, c] * x[c]
        u_exprs.append(expr)

    # u-constraint (ball takes precedence over box)
    if has_ball:
        # ||u||_2 ≤ B  ⇔  Σ u_j^2 ≤ B^2  (no sqrt; numerically nicer)
        B2 = float(u_norm_bound) * float(u_norm_bound)
        u_ball = (sum(uj * uj for uj in u_exprs) <= dreal.Expression(B2))
        u_constr = u_ball
    else:
        # Box: u_j ∈ [umin_j, umax_j]
        u_box = None
        for j, uj in enumerate(u_exprs):
            umin, umax = float(system.u_domain[j][0]), float(system.u_domain[j][1])
            term = dreal.logical_and(uj >= umin, uj <= umax)
            u_box = term if u_box is None else dreal.logical_and(u_box, term)
        u_constr = u_box

    # decision: largest c ≤ c2_P such that (x ∈ box ∧ V(x) ≤ c) ⇒ (u satisfies bound)
    def Check_u_bounded(c):
        antecedent = dreal.logical_and(x_box, V <= c)
        condition = dreal.logical_imply(antecedent, u_constr)
        return dreal.CheckSatisfiability(dreal.logical_not(condition), config)

    c_bounded = lyznet.utils.bisection_glb(Check_u_bounded, 0.0, float(c2_P), accuracy)

    if c_bounded < c2_P:
        print(f"Verified level tightened by control bounds: xᵀ P x ≤ {c_bounded} (was {c2_P}).")
        return c_bounded
    else:
        print(f"Verified level remains the same with bounded controls: xᵀ P x ≤ {c2_P}.")
        return c2_P

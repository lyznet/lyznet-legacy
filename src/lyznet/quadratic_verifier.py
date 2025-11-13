import time 

import dreal
import lyznet


def reach_verifier_dreal(system, x, V, f, c1, V_f_x=None, c_max=1000, 
                         tol=1e-4, accuracy=1e-4, number_of_jobs=32, h=None):
    config = lyznet.utils.config_dReal(number_of_jobs=number_of_jobs, tol=tol)
    xlim = system.domain
    epsilon = tol

    if system.system_type == "DiscreteDynamicalSystem":
        if V_f_x is None:
            f = [lyznet.utils.simplify_dreal_expression(expr, x) for expr in f]
            V_f_x = lyznet.utils.compose_dreal_expressions(V, x, f, x)
        lyap_condition = V_f_x - V 

    else:        
        lie_derivative_of_V = dreal.Expression(0)
        for i in range(len(x)):
            lie_derivative_of_V += f[i] * V.Differentiate(x[i])
        lyap_condition = lie_derivative_of_V

    # add safety constraints
    if h is not None:
        h_conditions = [
            lyznet.utils.sympy_to_dreal(hi, dict(zip(system.symbolic_vars, x)))
            for hi in h
        ]
        safe_set = dreal.logical_and(*[hi < 1 for hi in h_conditions])  

    def Check_reachability(c2, c1=c1):    
        x_bound = lyznet.utils.get_bound(x, xlim, V, c1_V=c1, c2_V=c2)
        x_boundary = dreal.logical_or(x[0] == xlim[0][0], x[0] == xlim[0][1])
        for i in range(1, len(x)):
            x_boundary = dreal.logical_or(x[i] == xlim[i][0], x_boundary)
            x_boundary = dreal.logical_or(x[i] == xlim[i][1], x_boundary)
        set_inclusion = dreal.logical_imply(
            x_bound, dreal.logical_not(x_boundary)
            )
        # reach = dreal.logical_imply(x_bound, lyap_condition <= -epsilon)
        reach = dreal.logical_imply(x_bound, lyap_condition < 0)
        condition = dreal.logical_and(reach, set_inclusion)
        if h is not None:
            safety = dreal.logical_imply(x_bound, safe_set)
            condition = dreal.logical_and(condition, safety)
        return dreal.CheckSatisfiability(dreal.logical_not(condition), config)

    c_best = lyznet.utils.bisection_glb(Check_reachability, 
                                        c1, c_max, accuracy)
    return c_best

    # # avoid repeating the verification from c1-level set all the time
    # best_c1 = c1
    # if Check_reachability(c_max, best_c1) is None:
    #     return c_max

    # while c_max - best_c1 > accuracy:
    #     mid = (best_c1 + c_max) / 2
    #     if Check_reachability(mid, best_c1) is None:
    #         best_c1 = mid  
    #     else:
    #         c_max = mid  

    # return best_c1


def clf_reach_verifier_dreal(system, x, V, c1, c_max=1000, tol=1e-4, 
                             accuracy=1e-4, number_of_jobs=32, h=None):
    """
    Compute the largest c2 in [c1, c_max] such that:
      ( {c1 <= V(x) <= c2} ⊂ domain ) and there exists u (respecting bounds)
      with V̇(x) = LfV + LgV·u < 0 on that annulus. 
    Control-bounds priority: L2-ball (u_norm_bound) > box (system.u_domain) > unbounded.
    """
    config = lyznet.utils.config_dReal(number_of_jobs=number_of_jobs, tol=tol)
    xlim = system.domain

    # f, g in dReal
    subs = dict(zip(system.symbolic_vars, x))
    f = [lyznet.utils.sympy_to_dreal(expr, subs) for expr in system.symbolic_f]
    g = [[lyznet.utils.sympy_to_dreal(expr, subs) for expr in row]
         for row in system.symbolic_g.tolist()]

    # LfV, LgV (1×m)
    LfV = dreal.Expression(0)
    for i in range(len(x)):
        LfV = LfV + f[i] * V.Differentiate(x[i])
    grad_V_row = [V.Differentiate(x[i]) for i in range(len(x))]
    LgV = lyznet.utils.matrix_multiply_dreal([grad_V_row], g)  # list[list]
    LgV_row = LgV[0] if LgV else []
    LgV_zero = dreal.And(*(col == dreal.Expression(0) for col in LgV_row)) if LgV_row else (dreal.Expression(True) == True)

    # Safety (optional): all hi(x) < 1
    if h is not None:
        h_conditions = [lyznet.utils.sympy_to_dreal(hi, subs) for hi in h]
        safe_set = dreal.logical_and(*[hi < 1 for hi in h_conditions])

    # Domain boundary predicate (constant w.r.t. c2)
    x_boundary = dreal.logical_or(x[0] == xlim[0][0], x[0] == xlim[0][1])
    for i in range(1, len(x)):
        x_boundary = dreal.logical_or(x[i] == xlim[i][0], x_boundary)
        x_boundary = dreal.logical_or(x[i] == xlim[i][1], x_boundary)

    # ---- Control-bounds artefacts ----
    u_dom = getattr(system, "u_domain", None)
    m = len(LgV_row)

    # Precompute min Vdot under bounds
    minVdot = None
    u_norm_bound = system.u_norm_bound
    use_ball = (u_norm_bound is not None) and (u_norm_bound >= 0) and (m > 0)
    use_box = (not use_ball) and (u_dom is not None) and (m > 0)

    if use_ball:
        # L2 ball: min_u LgV·u = -B ||LgV||_2  ⇒  minVdot = LfV - B ||LgV||_2
        norm_sq = dreal.Expression(0)
        for Bj in LgV_row:
            norm_sq = norm_sq + Bj * Bj
        minVdot = LfV - dreal.Expression(float(u_norm_bound)) * dreal.sqrt(norm_sq)
        # print(f"[INFO] Using L2-norm control bound: ||u||_2 <= {u_norm_bound}")
    elif use_box:
        # Box: exact analytic min over Π_j[ℓ_j,u_j]
        if not (isinstance(u_dom, (list, tuple)) and all(len(p) == 2 for p in u_dom) and len(u_dom) >= m):
            raise ValueError(f"u_domain must be a list of at least {m} [umin, umax] pairs.")
        bounds = [tuple(map(float, p)) for p in u_dom[:m]]
        minVdot = LfV
        for j in range(m):
            lj, uj = bounds[j]
            mj = 0.5 * (lj + uj)
            rj = 0.5 * (uj - lj)
            Bj = LgV_row[j]
            # min over [lj,uj] of Bj*u_j = mj*Bj - rj*|Bj|, with |Bj|=sqrt(Bj^2)
            minVdot = minVdot + dreal.Expression(mj) * Bj - dreal.Expression(rj) * dreal.sqrt(Bj * Bj)
        # print("[INFO] Using box-bounded control domain from system.u_domain")
    # else: unbounded handled in Check_clf_condition

    def Check_clf_condition(c2):
        # Annulus {c1 <= V <= c2} inside domain
        x_bound = lyznet.utils.get_bound(x, xlim, V, c1_V=c1, c2_V=c2)
        set_inclusion = dreal.logical_imply(x_bound, dreal.logical_not(x_boundary))

        # CLF decrease with appropriate control bounds
        if use_ball or use_box:
            clf_condition = dreal.logical_imply(x_bound, minVdot < 0)
        else:
            # Unbounded fallback: if no control authority (LgV==0) then require LfV<0
            clf_condition = dreal.logical_imply(dreal.And(x_bound, LgV_zero), LfV < 0)

        condition = dreal.logical_and(clf_condition, set_inclusion)
        if h is not None:
            safety = dreal.logical_imply(x_bound, safe_set)
            condition = dreal.logical_and(condition, safety)

        return dreal.CheckSatisfiability(dreal.logical_not(condition), config)

    c_best = lyznet.utils.bisection_glb(Check_clf_condition, c1, c_max, accuracy)
    return c_best


def quadratic_reach_verifier(system, c1_P, tol=1e-4, accuracy=1e-4,
                             number_of_jobs=32, c_max=1000, V_sympy=None, 
                             h=None):
    # Create dReal variables based on the number of symbolic variables
    x = [
        dreal.Variable(f"x{i}") 
        for i in range(1, len(system.symbolic_vars) + 1)
        ]

    if V_sympy is None:
        # Construct quadratic Lyapunov function x^T P x
        V = dreal.Expression(0)
        for i in range(len(x)):
            for j in range(len(x)):
                V += x[i] * system.P[i][j] * x[j]
    else:
        # If V_sympy is provided, convert it to a dReal expression
        V = lyznet.utils.sympy_to_dreal(V_sympy, dict(zip(system.symbolic_vars, x)))

    print('_' * 50)
    print("Verifying ROA using quadratic Lyapunov function:")
    print("x^TPx = ", V)

    # Create dReal expressions for f based on the symbolic expressions
    f = [
        lyznet.utils.sympy_to_dreal(
            expr, dict(zip(system.symbolic_vars, x))
            )
        for expr in system.symbolic_f
        ]

    # for discrete-time systems, V(f(x)) is passed to the verifier
    V_f_x = None
    if system.system_type == "DiscreteDynamicalSystem":
        V_f_x = dreal.Expression(0)
        for i in range(len(f)):
            for j in range(len(f)):
                V_f_x += f[i] * system.P[i][j] * f[j]
        V_f_x = lyznet.utils.simplify_dreal_expression(V_f_x, x)
        # print("Simplified V_f_x: ", V_f_x)

    if c1_P is None:
        c1_P = 1e-3
        print(f"Target level set not specificed. Set it to be x^TPx<={c1_P}.")        

    start_time = time.time()
    c2_P = reach_verifier_dreal(system, x, V, f, c1_P, V_f_x, c_max=c_max, 
                                tol=tol, accuracy=accuracy,
                                number_of_jobs=number_of_jobs, h=h)

    if c2_P is None:
        c2_P = c1_P

    end_time = time.time()
    if c2_P > c1_P:     
        print(f"Largest level set x^T*P*x <= {c2_P} verified by reach & stay.")
    else:
        print(f"Largest level set x^T*P*x <= {c2_P} remains the same.")
    print(f"Time taken for verification: {end_time - start_time} seconds.\n")
    return c2_P


def quadratic_CM_verifier(system, c1_P, c2_P, tol=1e-4, accuracy=1e-4,
                          number_of_jobs=32):
    print('_' * 50)
    print("Verifying quadratic contraction metric...")

    config = lyznet.utils.config_dReal(number_of_jobs=number_of_jobs, tol=tol)
    xlim = system.domain
    d = len(system.symbolic_vars)

    # Create dReal variables based on the number of symbolic variables
    x = [dreal.Variable(f"x{i}") 
         for i in range(1, len(system.symbolic_vars) + 1)]
    V = dreal.Expression(0)
    for i in range(len(x)):
        for j in range(len(x)):
            V += x[i] * system.P[i][j] * x[j]

    f = [
        lyznet.utils.sympy_to_dreal(
            expr, dict(zip(system.symbolic_vars, x))
            )
        for expr in system.symbolic_f
        ]

    Df_x = [[fi.Differentiate(xi) for xi in x] for fi in f]
    Df_x_T = list(map(list, zip(*Df_x)))  # transpose of Df_x

    M_prod1 = lyznet.utils.matrix_multiply_dreal(Df_x_T, system.P) 
    M_prod2 = list(map(list, zip(*M_prod1))) 

    CM_derivative = [[M_prod1[i][j] + M_prod2[i][j] 
                      for j in range(d)] for i in range(d)]

    # verifying negative definiteness of CM_derivative
    constraints = []
    for n in range(1, d + 1):
        sub_matrix = [[-CM_derivative[i][j] for j in range(n)] for i in range(n)]
        det_sub_matrix = lyznet.utils.compute_determinant_dreal(sub_matrix)
        constraints.append(det_sub_matrix >= tol)

    negative_definiteness = dreal.And(*constraints)

    def Check_contraction(c2):    
        x_bound = lyznet.utils.get_bound(x, xlim, V, c2_V=c2)
        condition = dreal.logical_imply(x_bound, negative_definiteness)    
        result = dreal.CheckSatisfiability(
            dreal.logical_not(condition), config
            )
        return result

    start_time = time.time()
    c_best = lyznet.utils.bisection_glb(Check_contraction, 
                                        c1_P, c2_P, accuracy)
    end_time = time.time()

    print(f"Largest level set x^T*P*x <= {c_best} verified " 
          "for P to be a contraction metric.")
    print(f"Time taken for verification: " 
          f"{end_time - start_time} seconds.\n")

    return c_best


def quadratic_clf_verifier(system, c1_P, c_max=1000, tol=1e-4, accuracy=1e-5,
                           number_of_jobs=32, h=None):
    if system.P is None:
        return

    x = [
        dreal.Variable(f"x{i}") 
        for i in range(1, len(system.symbolic_vars) + 1)
        ]

    V = dreal.Expression(0)
    for i in range(len(x)):
        for j in range(len(x)):
            V += x[i] * system.P[i][j] * x[j]
    print('_' * 50)
    print("Verifying quadratic control Lyapunov function:")
    print("x^TPx = ", V)

    u_norm_bound = system.u_norm_bound
    if u_norm_bound is not None:
        print(f"Control bound: ||u||_2 ≤ {u_norm_bound}")
    elif system.u_domain is not None:
        print("Control bounds:", ", ".join([f"[{umin}, {umax}]" for (umin, umax) in system.u_domain]))

    start_time = time.time()
    c2_P = clf_reach_verifier_dreal(system, x, V, c1_P, c_max=c_max, 
                                    tol=tol, accuracy=accuracy,
                                    number_of_jobs=number_of_jobs, h=h)    
    end_time = time.time()

    if c2_P is None:
        c2_P = c1_P
    if c2_P > c1_P:     
        print(f"Largest level set x^T*P*x <= {c2_P} verified for CLF condition.")
    else:
        print(f"Largest level set x^T*P*x <= {c2_P} remains the same.")
    print(f"Time taken for verification: {end_time - start_time} seconds.\n")
    
    return c2_P

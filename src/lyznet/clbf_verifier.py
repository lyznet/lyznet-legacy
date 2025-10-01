import time 
import dreal
import lyznet
import sympy


def cbf_verifier(system, h, tol=1e-4, number_of_jobs=32):
    """
    Verify the CBF boundary condition on h(x)=1 for a control-affine system:
        check  L_f h(x) <= 0   whenever h(x) = 1  and x in domain.

    Args:
        system: lyznet.ControlAffineSystem
        x:      list of dReal variables matching system.symbolic_vars
        h:      SymPy expression (scalar), boundary at 1 (safe set {h <= 1})
    Returns:
        sat_result (dreal.CheckSatisfiability result); UNSAT ⇒ condition holds.
    """
    def _box_midpoint(box, xs):
        """Return midpoints for x-variables in the dReal box."""
        out = []
        for i, v in enumerate(xs):
            iv = box[v]  # Interval
            # out.append(0.5 * (float(iv.lb()) + float(iv.ub())))
            out.append(float(iv.lb()))
        return out

    config = lyznet.utils.config_dReal(number_of_jobs=number_of_jobs, tol=tol)
    xlim = system.domain

    x = [dreal.Variable(f"x{i}") for i in range(1, len(system.symbolic_vars) + 1)]

    f = [
        lyznet.utils.sympy_to_dreal(expr, dict(zip(system.symbolic_vars, x)))
        for expr in system.symbolic_f
    ]

    g = [
        [
            lyznet.utils.sympy_to_dreal(expr, dict(zip(system.symbolic_vars, x)))
            for expr in row
        ]
        for row in system.symbolic_g.tolist()
    ]

    # print("h: ", h)
    h_dreal = lyznet.utils.sympy_to_dreal(h, dict(zip(system.symbolic_vars, x)))
    # print("h in dreal: ", h_dreal)

    # gradient in dReal
    grad_h_dr = [[h_dreal.Differentiate(xi) for xi in x]]   # shape 1 x d

    # Lie derivatives
    Lf_h = dreal.Expression(0)
    for i in range(len(x)):
        Lf_h += f[i] * grad_h_dr[0][i]

    LgH = lyznet.utils.matrix_multiply_dreal(grad_h_dr, g)  # 1 x m
    LgH_zero = dreal.And(*(expr == dreal.Expression(0) for row in LgH for expr in row))

    # domain bounds and boundary h==1
    h_boundary = lyznet.utils.get_boundary(x, system.domain, h_dreal)

    # CBF boundary condition (when control has no effect): Lf h <= -eps
    cbf_condition = dreal.logical_imply(
        dreal.And(h_boundary, LgH_zero),
        Lf_h <= -tol
    )

    print('_' * 50)
    print("Verifying CBF condition on h=1 ...")

    start_time = time.time()
    result = dreal.CheckSatisfiability(dreal.logical_not(cbf_condition), config)
    end_time = time.time()

    if result is None: 
        print("CBF condition verified!")
        print(f"Time taken for verifying CBF condition: " 
              f"{end_time - start_time} seconds.\n")
        return True, None
    else:
        print("CBF condition cannot be verified! Counterexample found: ")
        print(result)
        print(f"Time taken for verifying CBF condition: " 
              f"{end_time - start_time} seconds.\n")
        cex = _box_midpoint(result, x)
        return False, cex


def compatible_clf_verifier(
    system,
    V_sympy,                # SymPy scalar function V(x)
    h,                      # SymPy scalar function h(x) defining safe set {h<=1}
    c2_V=None,              # optional: check CLF on {h<=1 and V>=c2_V}
    mu_clf=1e-4,            # strictness for CLF part in compatibility cut: LfV <= -mu_clf
    mu_cbf=1e-4,            # strictness for CBF part in compatibility cut: Lfh <= -mu_cbf
    u_domain=None,          # optional box bounds for inputs: [(u1_lo,u1_hi),...]
    tol=1e-4, number_of_jobs=32,
    band=False,             # False: check on h==1; True: bisection on 1-ε ≤ h ≤ 1
    band_cap=0.5,           # cap for ε
    accuracy=1e-4
):
    """
    Generic compatible-CLF verification with dReal.
    If band=False:
      - Returns (verified, x_cex, lam_cex, (band_verified, scale))
        where x_cex is a list of floats, lam_cex is [lam1, lam2] or None.
    If band=True:
      - Returns (verified, None, None, (band_verified, scale))
    """
    import dreal
    import sympy as sp

    def _box_midpoint(box, xs):
        def _mid(iv): return 0.5 * (float(iv.lb()) + float(iv.ub()))
        return [_mid(box[xi]) for xi in xs]

    x_sy = list(system.symbolic_vars)
    d = len(x_sy)

    # dReal setup
    x = [dreal.Variable(f"x{i}") for i in range(1, d+1)]
    subst = dict(zip(x_sy, x))
    config = lyznet.utils.config_dReal(number_of_jobs=number_of_jobs, tol=tol)

    # dynamics
    f = [lyznet.utils.sympy_to_dreal(expr, subst) for expr in system.symbolic_f]
    g = [[lyznet.utils.sympy_to_dreal(expr, subst) for expr in row]
         for row in system.symbolic_g.tolist()]
    m = len(g[0]) if g and g[0] else 1

    # V, ∇V, LfV, LgV
    V_dr = lyznet.utils.sympy_to_dreal(V_sympy, subst)
    gradV = [V_dr.Differentiate(xi) for xi in x]
    LfV = sum(f[i] * gradV[i] for i in range(d))
    LgV_row = lyznet.utils.matrix_multiply_dreal([gradV], g)[0]  # length m

    # h, ∇h, Lf h, Lg h
    h_dr = lyznet.utils.sympy_to_dreal(h, subst)
    gradh = [h_dr.Differentiate(xi) for xi in x]
    Lfh = sum(f[i] * gradh[i] for i in range(d))
    Lgh_row = lyznet.utils.matrix_multiply_dreal([gradh], g)[0]  # length m

    # rows for Au <= b (CLF, CBF w/ strict μ)
    A_rows = [LgV_row, Lgh_row]
    b_rows = [-(LfV + dreal.Expression(mu_clf)), -(Lfh + dreal.Expression(mu_cbf))]

    # input bounds (optional)
    if u_domain is not None:
        for j in range(m):
            lo, hi = u_domain[j]
            e_hi = [dreal.Expression(0)] * m; e_hi[j] = dreal.Expression(1)
            e_lo = [dreal.Expression(0)] * m; e_lo[j] = dreal.Expression(-1)
            A_rows += [e_hi, e_lo]
            b_rows += [dreal.Expression(hi), dreal.Expression(-lo)]

    # Farkas λ ≥ 0, Σλ = 1, λ^T A = 0, λ^T b <= 0
    r = len(A_rows)
    lam = [dreal.Variable(f"lam{k}") for k in range(r)]
    lam_nonneg  = dreal.And(*((lk >= 0) for lk in lam))
    lam_sum     = sum(lam, dreal.Expression(0))
    lam_simplex = (lam_sum == dreal.Expression(1))
    lamTA = [dreal.Expression(0) for _ in range(m)]
    for k in range(r):
        for j in range(m):
            lamTA[j] += lam[k] * A_rows[k][j]
    lamTA_zero  = dreal.And(*((comp == dreal.Expression(0)) for comp in lamTA))
    lamTb = sum((lam[k] * b_rows[k]) for k in range(r))
    lamTb_neg = (lamTb <= dreal.Expression(0))

    # domain box
    in_domain = dreal.logical_and(*[
        dreal.logical_and(x[i] >= lo, x[i] <= hi)
        for i, (lo, hi) in enumerate(system.domain)
    ])

    def compat_formula(eps_band):
        on_set = (h_dr == dreal.Expression(1)) if eps_band is None else \
                 dreal.logical_and(h_dr <= dreal.Expression(1),
                                   h_dr >= dreal.Expression(1 - eps_band))
        return dreal.logical_and(
            in_domain,
            dreal.logical_and(
                on_set,
                dreal.logical_and(
                    lam_nonneg,
                    dreal.logical_and(lam_simplex, dreal.logical_and(lamTA_zero, lamTb_neg))
                )
            )
        )

    print('_' * 50)
    print("Compatible-CLF verification (dReal)")
    print("V(x) =", sp.simplify(V_sympy))

    # --- Compatibility verification ---
    start_time = time.time()
    if not band:
        print("Checking compatibility on the boundary h(x) = 1 ...")
        res = dreal.CheckSatisfiability(compat_formula(None), config)
        if res is None:
            print("Compatibility verified on h=1.")
            compat_verified = True
            x_cex = None
            lam_cex = None
            band_verified = 0.0
            scale = None
        else:
            print("Compatibility failed on h=1. Counterexample (box midpoints):")
            x_cex = _box_midpoint(res, x)
            print("x* =", x_cex)
            # report λ for CLF/CBF rows (first two)
            lam1_mid = 0.5 * (float(res[lam[0]].lb()) + float(res[lam[0]].ub()))
            lam2_mid = 0.5 * (float(res[lam[1]].lb()) + float(res[lam[1]].ub())) if r >= 2 else 0.0
            lam_cex = [lam1_mid, lam2_mid]
            print(f"λ (CLF, CBF) ≈ {lam_cex}")
            compat_verified = False
            band_verified = None
            scale = None
    else:
        print(f"Searching a compatibility band {{1-ε ≤ h ≤ 1}} for ε ∈ [0, {band_cap}]...")
        def chk(eps):  # SAT ⇒ conflict exists (bad), UNSAT ⇒ verified (good)
            return dreal.CheckSatisfiability(compat_formula(eps), config)
        band_verified = lyznet.utils.bisection_glb(chk, 0.0, band_cap, accuracy)
        if band_verified is None or band_verified <= 0.0:
            print("No positive compatability band ε verified for 1-ε ≤ h ≤ 1.")
            compat_verified = False
            scale = None
        else:
            print(f"Verified compatability band up to ε = {band_verified}")
            compat_verified = True
            # estimate Vmax on the thin band to get a scale
            t_lo, t_hi = 0.0, 1.0
            def SAT_for_t(t):
                cond = dreal.logical_and(
                    in_domain,
                    dreal.logical_and(
                        h_dr >= dreal.Expression(1 - band_verified),
                        dreal.logical_and(h_dr <= dreal.Expression(1), V_dr >= dreal.Expression(t))
                    )
                )
                return dreal.CheckSatisfiability(cond, config)
            # grow t_hi
            grew_flag = False
            while SAT_for_t(t_hi) is not None:
                grew_flag = True
                t_hi *= 2.0
                if t_hi > 1e6:
                    break
            if grew_flag and SAT_for_t(t_hi) is not None:
                print(f"[WARN] t_hi={t_hi} still SAT; Vmax may be underestimated.")
            Vmax = lyznet.utils.bisection_lub(SAT_for_t, t_lo, t_hi, accuracy)
            if Vmax and Vmax > 0:
                scale = (1.0 - float(band_verified)) / float(Vmax)
                print(f"[INFO] ε={band_verified}, Vmax={Vmax}, scale={scale}")
            else:
                print("[WARN] No positive Vmax; scaling skipped.")
                scale = None
        x_cex = None
        lam_cex = None

    if c2_V is not None:
        print(f"CLF condition already verified on {{V(x)>={c2_V}}} ...")
        print(f"Checking CLF condition on {{h<=1}} and {{V(x)>={c2_V}}} ...")
        LgV_zero = dreal.And(*((comp == dreal.Expression(0)) for comp in LgV_row))
        sub_level_h = (h_dr <= dreal.Expression(1))
        verified_V = (V_dr >= dreal.Expression(c2_V))
        x_bound = dreal.logical_and(in_domain, dreal.logical_and(sub_level_h, verified_V))
        clf_cond = dreal.logical_imply(dreal.And(x_bound, LgV_zero), LfV < 0)
        res2 = dreal.CheckSatisfiability(dreal.logical_not(clf_cond), config)
        if res2 is None:
            print("CLF condition verified!")
        else:
            print("CLF condition failed! Counterexample (box midpoints):")
            x_cex2 = _box_midpoint(res2, x)
            print("x* =", x_cex2)
            return (False, x_cex2, None, (band_verified, scale))

    end_time = time.time()
    print(f"Time taken for verifying compatibility condition: " 
          f"{end_time - start_time} seconds.\n")

    return (compat_verified, x_cex, lam_cex, (band_verified, scale))


def compatible_quadratic_clf_verifier(system, h, c2_P=None, **kwargs):
    """
    Wrapper: build V(x)=x^T P x from system.P, then call compatible_clf_verifier.
    Optionally enforces V(x) >= c2_P on {h<=1}.
    
    Returns (band_verified, scale).
    """
    assert system.P is not None, "Set system.P (quadratic CLF P)."
    x_sy = list(system.symbolic_vars)
    P = sympy.Matrix(system.P)
    V_sy = (sympy.Matrix(x_sy).T * P * sympy.Matrix(x_sy))[0]

    # Pass c2_P as c2_V if provided
    if c2_P is not None:
        kwargs["c2_V"] = c2_P

    _, _, _, (band_verified, scale) = compatible_clf_verifier(system, V_sy, h, **kwargs)
    return band_verified, scale

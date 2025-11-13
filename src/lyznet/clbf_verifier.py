import time 
import dreal
import lyznet
import sympy


def cbf_verifier(system, h, tol=1e-4, number_of_jobs=32):
    """
    Verify the CBF boundary condition on h(x)=1 for a control-affine system ẋ=f+g u.

    Input constraint priority:
      1) If system.u_norm_bound is not None → use L2-ball {||u||₂ ≤ u_norm_bound}.
      2) Else if system.u_domain is a box Π_j[ℓ_j, u_j] → use exact box minimum.
      3) Else → unbounded-input check (Lg h == 0 ⇒ Lf h ≤ -tol).

    Returns:
        (verified: bool, counterexample_x: list|None)
    """
    def _box_midpoint(box, xs):
        return [0.5 * (float(box[v].lb()) + float(box[v].ub())) for v in xs]

    config = lyznet.utils.config_dReal(number_of_jobs=number_of_jobs, tol=tol)

    # Variables
    x_sy = list(system.symbolic_vars)
    x = [dreal.Variable(f"x{i}") for i in range(1, len(x_sy) + 1)]
    subs = dict(zip(x_sy, x))

    # Dynamics
    f = [lyznet.utils.sympy_to_dreal(expr, subs) for expr in system.symbolic_f]
    g = [[lyznet.utils.sympy_to_dreal(expr, subs) for expr in row]
         for row in system.symbolic_g.tolist()]
    m = len(g[0])
    assert m >= 1, "Expected at least one control input (m >= 1)."

    # h, ∇h
    h_dr = lyznet.utils.sympy_to_dreal(h, subs)
    grad_h_row = [h_dr.Differentiate(xi) for xi in x]  # ∇h(x)

    # Lie derivatives
    Lf_h = sum(f[i] * grad_h_row[i] for i in range(len(x)))
    LgH = lyznet.utils.matrix_multiply_dreal([grad_h_row], g)  # 1×m
    LgH_row = LgH[0]
    LgH_zero = dreal.And(*(col == dreal.Expression(0) for col in LgH_row))

    # Boundary predicate: (x in domain) ∧ (h(x) == 1)
    h_boundary = lyznet.utils.get_boundary(x, system.domain, h_dr)

    print('_' * 50)
    print("Verifying CBF condition on h=1 ...")

    # ----- input constraint handling -----
    u_dom = getattr(system, "u_domain", None)
    u_norm_bound = system.u_norm_bound

    if (u_norm_bound is not None) and (u_dom is not None):
        # L2-ball takes precedence if both are given
        pass

    if (u_norm_bound is not None) and (u_norm_bound >= 0):
        print(f"Control bound: ||u||_2 ≤ {u_norm_bound}")
        # L2-ball exact minimum:  Lf h - B * ||Lg h||₂
        norm_LgH_sq = sum(Bj * Bj for Bj in LgH_row)
        min_expr = Lf_h - dreal.Expression(float(u_norm_bound)) * dreal.sqrt(norm_LgH_sq)
        cbf_condition = dreal.logical_imply(h_boundary, min_expr <= -tol)

    elif u_dom is None:
        # Unbounded (original)
        cbf_condition = dreal.logical_imply(dreal.And(h_boundary, LgH_zero), Lf_h <= -tol)

    else:
        print("Control bounds:", ", ".join([f"[{umin}, {umax}]" for (umin, umax) in u_dom]))
        # Box-bounded inputs: analytic min over each u_j ∈ [ℓ_j, u_j]
        if not (isinstance(u_dom, (list, tuple)) and all(len(p) == 2 for p in u_dom) and len(u_dom) >= m):
            raise ValueError(f"u_domain must provide at least {m} [umin, umax] pairs.")
        bounds = [tuple(map(float, p)) for p in u_dom[:m]]

        min_expr = Lf_h
        for j, Bj in enumerate(LgH_row):
            lj, uj = bounds[j]
            mj = 0.5 * (lj + uj)
            rj = 0.5 * (uj - lj)
            min_expr = min_expr + dreal.Expression(mj) * Bj - dreal.Expression(rj) * dreal.sqrt(Bj * Bj)

        cbf_condition = dreal.logical_imply(h_boundary, min_expr <= -tol)
    # -------------------------------------

    start_time = time.time()
    result = dreal.CheckSatisfiability(dreal.logical_not(cbf_condition), config)
    end_time = time.time()

    if result is None:
        print("CBF condition verified!")
        print(f"Time taken: {end_time - start_time:.3f} s\n")
        return True, None
    else:
        print("CBF condition not verified. Counterexample box:")
        print(result)
        print(f"Time taken: {end_time - start_time:.3f} s\n")
        cex = _box_midpoint(result, x)
        return False, cex


def compatible_clf_verifier(
    system,
    V_sympy,                # SymPy scalar function V(x)
    h,                      # SymPy scalar function h(x) defining safe set {h<=1}
    c2_V=None,              # optional: check CLF on {h<=1 and V>=c2_V}
    mu_clf=1e-4,
    mu_cbf=1e-4,
    tol=1e-4, number_of_jobs=32,
    band=False,
    band_cap=0.5,
    accuracy=1e-4
):
    """
    Compatible-CLF (CLF ∧ CBF) feasibility via Farkas.

    Cases:
      - L2 ball: conic Farkas (SOC, exact).
      - Box: linear Farkas with appended rows.
      - Unbounded: original case.

    Returns:
      (compat_verified, x_cex, lam_cex, (band_verified, scale))
    """
    def _box_midpoint(box, xs):
        def _mid(iv): return 0.5 * (float(iv.lb()) + float(iv.ub()))
        return [_mid(box[xi]) for xi in xs]

    u_dom = getattr(system, "u_domain", None)
    u_norm_bound = system.u_norm_bound
    use_ball = (u_norm_bound is not None) and (float(u_norm_bound) >= 0.0)

    # symbols & config
    x_sy = list(system.symbolic_vars); d = len(x_sy)
    x = [dreal.Variable(f"x{i}") for i in range(1, d+1)]
    subst = dict(zip(x_sy, x))
    config = lyznet.utils.config_dReal(number_of_jobs=number_of_jobs, tol=tol)

    # dynamics
    f = [lyznet.utils.sympy_to_dreal(expr, subst) for expr in system.symbolic_f]
    g = [[lyznet.utils.sympy_to_dreal(expr, subst) for expr in row]
         for row in system.symbolic_g.tolist()]
    m = len(g[0]) if (g and g[0]) else 1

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

    # Base rows for Au <= b (CLF, CBF with strict μ)
    A_rows = [LgV_row, Lgh_row]
    b_rows = [-(LfV + dreal.Expression(mu_clf)), -(Lfh + dreal.Expression(mu_cbf))]

    # Append box bounds if using box (and not ball)
    if (u_dom is not None) and (not use_ball):
        if len(u_dom) < m:
            raise ValueError(f"u_domain needs at least {m} (lo,hi) pairs, got {len(u_dom)}.")
        for j in range(m):
            lo, hi = map(float, u_dom[j])
            e_hi = [dreal.Expression(0)] * m; e_hi[j] = dreal.Expression(1)   # +u_j ≤ hi
            e_lo = [dreal.Expression(0)] * m; e_lo[j] = dreal.Expression(-1)  # -u_j ≤ -lo
            A_rows += [e_hi, e_lo]
            b_rows += [dreal.Expression(hi), dreal.Expression(-lo)]

    # domain box
    in_domain = dreal.logical_and(*[
        dreal.logical_and(x[i] >= lo, x[i] <= hi)
        for i, (lo, hi) in enumerate(system.domain)
    ])

    # ---------- Farkas certificate (linear or conic) ----------
    if use_ball:
        # Conic Farkas for: ∃u: A u ≤ b, ||u||_2 ≤ B
        B = float(u_norm_bound)
        r = len(A_rows)

        lam = [dreal.Variable(f"lam{k}") for k in range(r)]  # λ >= 0
        tau = dreal.Variable("tau")                          # τ >= 0
        y   = [dreal.Variable(f"y{j}") for j in range(m)]    # y ∈ R^m

        lam_nonneg  = dreal.And(*((lk >= 0) for lk in lam))
        tau_nonneg  = (tau >= 0)

        # y + A^T λ = 0
        y_plus_ATlam_zero = dreal.And(*(
            y[j] + sum(lam[k] * A_rows[k][j] for k in range(r)) == dreal.Expression(0)
            for j in range(m)
        ))
        # ||y||_2 <= τ  (τ^2 >= Σ y_j^2)
        norm_y_sq = sum(yj*yj for yj in y)
        soc_dual  = (tau * tau >= norm_y_sq)
        # λ^T b + B τ <= 0
        lamTb_plus_Btau_le0 = (sum(lam[k] * b_rows[k] for k in range(r)) + dreal.Expression(B) * tau) <= dreal.Expression(0)
        # normalization: Σλ + τ = 1
        lam_tau_simplex = (sum(lam, dreal.Expression(0)) + tau == dreal.Expression(1))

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
                        dreal.logical_and(
                            tau_nonneg,
                            dreal.logical_and(
                                y_plus_ATlam_zero,
                                dreal.logical_and(soc_dual,
                                    dreal.logical_and(lamTb_plus_Btau_le0, lam_tau_simplex)
                                )
                            )
                        )
                    )
                )
            )
    else:
        # Linear Farkas for: ∃u: A u ≤ b
        r = len(A_rows)
        lam = [dreal.Variable(f"lam{k}") for k in range(r)]
        lam_nonneg  = dreal.And(*((lk >= 0) for lk in lam))
        lam_sum     = sum(lam, dreal.Expression(0))
        lam_simplex = (lam_sum == dreal.Expression(1))
        lamTA = [dreal.Expression(0) for _ in range(m)]
        for k in range(r):
            for j in range(m):
                lamTA[j] = lamTA[j] + lam[k] * A_rows[k][j]
        lamTA_zero  = dreal.And(*((comp == dreal.Expression(0)) for comp in lamTA))
        lamTb = sum((lam[k] * b_rows[k]) for k in range(r))
        lamTb_neg = (lamTb <= dreal.Expression(0))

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
    # ---------------------------------------------------------

    print('_' * 50)
    print("Compatible-CLF verification (dReal)")
    print("V(x) =", sympy.simplify(V_sympy))

    if use_ball:
        print(f"Control bound: ||u||_2 <= {u_norm_bound}")
    elif u_dom is not None:
        print("Control bounds:", ", ".join([f"[{umin}, {umax}]" for (umin, umax) in u_dom]))

    # --- Compatibility verification ---
    start_time = time.time()
    if not band:
        print("Checking compatibility on the boundary h(x) = 1 ...")
        res = dreal.CheckSatisfiability(compat_formula(None), config)
        if res is None:
            print("Compatibility verified on h=1.")
            compat_verified, x_cex, lam_cex = True, None, None
            band_verified, scale = 0.0, None
        else:
            print("Compatibility failed on h=1. Counterexample (box midpoints):")
            x_cex = _box_midpoint(res, x)
            print("x* =", x_cex)
            # report first two λ's if present
            if r >= 1:
                lam1_mid = 0.5 * (float(res[lam[0]].lb()) + float(res[lam[0]].ub()))
                lam2_mid = 0.5 * (float(res[lam[1]].lb()) + float(res[lam[1]].ub())) if r >= 2 else 0.0
                lam_cex = [lam1_mid, lam2_mid]
            else:
                lam_cex = None
            compat_verified, band_verified, scale = False, None, None
    else:
        print(f"Searching a compatibility band {{1-ε ≤ h ≤ 1}} for ε ∈ [0, {band_cap}]...")
        def chk(eps):  # SAT ⇒ conflict exists (bad), UNSAT ⇒ verified (good)
            return dreal.CheckSatisfiability(compat_formula(eps), config)
        band_verified = lyznet.utils.bisection_glb(chk, 0.0, band_cap, accuracy)
        if band_verified is None or band_verified <= 0.0:
            print("No positive compatibility band ε verified.")
            compat_verified, scale = False, None
            x_cex, lam_cex = None, None
        else:
            print(f"Verified compatibility band up to ε = {band_verified}")
            compat_verified = True
            x_cex, lam_cex = None, None
            # V_max on the thin band (unchanged)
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
            while SAT_for_t(t_hi) is not None:
                t_hi *= 2.0
                if t_hi > 1e6:
                    break
            Vmax = lyznet.utils.bisection_lub(SAT_for_t, t_lo, t_hi, accuracy)
            if Vmax and Vmax > 0:
                scale = (1.0 - float(band_verified)) / float(Vmax)
                print(f"[INFO] ε={band_verified}, Vmax={Vmax}, scale={scale}")
            else:
                scale = None

    # --- Optional: verify CLF alone on {h≤1, V≥c2_V} (respects bounds) ---
    if c2_V is not None:
        print(f"Checking CLF on {{h≤1}} ∧ {{V≥{c2_V}}} ...")
        V_dr = lyznet.utils.sympy_to_dreal(V_sympy, subst)  # ensure defined in scope
        sub_level_h = (h_dr <= dreal.Expression(1))
        verified_V  = (V_dr >= dreal.Expression(c2_V))
        x_set = dreal.logical_and(in_domain, dreal.logical_and(sub_level_h, verified_V))

        if len(LgV_row) == 0:
            clf_cond = dreal.logical_imply(dreal.And(x_set, True), LfV < 0)
        else:
            if use_ball:
                # min Vdot on ball: LfV - B ||LgV||_2
                norm_sq = sum(Bj*Bj for Bj in LgV_row)
                minVdot = LfV - dreal.Expression(float(u_norm_bound)) * dreal.sqrt(norm_sq)
            elif u_dom is not None:
                # min Vdot on box: Σ (mj*Bj - rj*|Bj|)
                minVdot = LfV
                for j in range(len(LgV_row)):
                    lo, hi = map(float, u_dom[j])
                    mj = 0.5 * (lo + hi)
                    rj = 0.5 * (hi - lo)
                    Bj = LgV_row[j]
                    minVdot = minVdot + dreal.Expression(mj) * Bj - dreal.Expression(rj) * dreal.sqrt(Bj * Bj)
            else:
                # unbounded fallback if LgV==0
                LgV_zero = dreal.And(*((comp == dreal.Expression(0)) for comp in LgV_row))
                clf_cond = dreal.logical_imply(dreal.And(x_set, LgV_zero), LfV < 0)
                res2 = dreal.CheckSatisfiability(dreal.logical_not(clf_cond), config)
                if res2 is None:
                    print("CLF condition verified on the set.")
                else:
                    print("CLF condition failed! Counterexample (box midpoints):")
                    x_cex2 = _box_midpoint(res2, x)
                    print("x* =", x_cex2)
                    return (False, x_cex2, None, (band_verified, scale))
                end_time = time.time()
                print(f"Time taken for verifying compatibility condition: {end_time - start_time} seconds.\n")
                return (compat_verified, x_cex, lam_cex, (band_verified, scale))

            clf_cond = dreal.logical_imply(x_set, minVdot < 0)

        res2 = dreal.CheckSatisfiability(dreal.logical_not(clf_cond), config)
        if res2 is None:
            print("CLF condition verified on the set.")
        else:
            print("CLF condition failed! Counterexample (box midpoints):")
            x_cex2 = _box_midpoint(res2, x)
            print("x* =", x_cex2)
            return (False, x_cex2, None, (band_verified, scale))

    end_time = time.time()
    print(f"Time taken for verifying compatibility condition: {end_time - start_time} seconds.\n")
    return (compat_verified, x_cex, lam_cex, (band_verified, scale))


def compatible_quadratic_clf_verifier(system, h, c2_P=None, accuracy=None,
                                      **kwargs):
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
    if accuracy is not None:
        kwargs["accuracy"] = accuracy

    _, _, _, (band_verified, scale) = compatible_clf_verifier(
        system, V_sy, h, **kwargs)
    return band_verified, scale

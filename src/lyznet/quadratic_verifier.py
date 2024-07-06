import time 

import dreal
import lyznet


def reach_verifier_dreal(system, x, V, f, c1, c_max=100, 
                         tol=1e-4, accuracy=1e-4, number_of_jobs=32):
    config = lyznet.utils.config_dReal(number_of_jobs=number_of_jobs, tol=tol)
    xlim = system.domain
    epsilon = 1e-4

    lie_derivative_of_V = dreal.Expression(0)
    for i in range(len(x)):
        lie_derivative_of_V += f[i] * V.Differentiate(x[i])

    def Check_reachability(c2):    
        x_bound = lyznet.utils.get_bound(x, xlim, V, c1_V=c1, c2_V=c2)
        x_boundary = dreal.logical_or(x[0] == xlim[0][0], x[0] == xlim[0][1])
        for i in range(1, len(x)):
            x_boundary = dreal.logical_or(x[i] == xlim[i][0], x_boundary)
            x_boundary = dreal.logical_or(x[i] == xlim[i][1], x_boundary)
        set_inclusion = dreal.logical_imply(
            x_bound, dreal.logical_not(x_boundary)
            )
        reach = dreal.logical_imply(x_bound, lie_derivative_of_V <= -epsilon)
        condition = dreal.logical_and(reach, set_inclusion)
        return dreal.CheckSatisfiability(dreal.logical_not(condition), config)

    c_best = lyznet.utils.bisection_glb(Check_reachability, 
                                        c1, c_max, accuracy)
    return c_best


def quadratic_reach_verifier(system, c1_P, tol=1e-4, accuracy=1e-4,
                             number_of_jobs=32):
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
    print("Verifying ROA using quadratic Lyapunov function:")
    print("x^TPx = ", V)

    # Create dReal expressions for f based on the symbolic expressions
    f = [
        lyznet.utils.sympy_to_dreal(
            expr, dict(zip(system.symbolic_vars, x))
            )
        for expr in system.symbolic_f
        ]

    start_time = time.time()
    c2_P = reach_verifier_dreal(system, x, V, f, c1_P, c_max=100, 
                                tol=tol, accuracy=accuracy,
                                number_of_jobs=number_of_jobs)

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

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


# def find_ep(system, method="symbolic", num_attempts=10, u_value=None):
#     """
#     Find equilibrium points of a dynamical or control affine system.

#     Parameters:
#     - system: DynamicalSystem or ControlAffineSystem
#     - method: str, "symbolic" or "numerical"
#     - num_attempts: int, number of random initial guesses for numerical method
#     - u_value: Control input value(s) to be used during equilibrium computation.
#                If None, defaults to zero control input.

#     Returns:
#     - list of equilibrium points as lists of floats (x_e for control systems)
#     """
#     is_control_system = system.system_type == "ControlAffineSystem"

#     if is_control_system:
#         f = system.symbolic_f
#         g = system.symbolic_g
#         symbolic_vars = system.symbolic_vars

#         # Handle control input
#         if u_value is None:
#             u_value = [0] * g.shape[1]  # Default to zero control input
#         elif isinstance(u_value, (int, float)):
#             u_value = [u_value] * g.shape[1]  # If scalar, replicate for all controls
#         elif len(u_value) != g.shape[1]:
#             raise ValueError("Length of u_value must match number of control inputs.")

#         # Substitute control inputs into the dynamics
#         control_vars = [sympy.symbols(f'u{i+1}') for i in range(g.shape[1])]
#         control_subs = dict(zip(control_vars, u_value))
#         full_dynamics = f + g @ sympy.Matrix(control_vars)
#         full_dynamics = full_dynamics.subs(control_subs)
#     else:
#         f = system.symbolic_f
#         symbolic_vars = system.symbolic_vars
#         full_dynamics = f

#     domain = system.domain

#     if method == "symbolic":
#         try:
#             solutions = sympy.solve(full_dynamics, symbolic_vars, dict=True)
#             if not solutions:
#                 raise ValueError("No symbolic solutions found. Switching to numerical solving.")
#             # Extract solutions within the domain
#             equilibrium_points = []
#             for sol in solutions:
#                 # force simplification into rationals if possible
#                 point_dict = {var: sympy.nsimplify(sol[var], rational=True) for var in symbolic_vars}

#                 # use float for domain check only
#                 point_vals = [float(point_dict[var].evalf()) for var in symbolic_vars]
#                 if all(d[0] <= val <= d[1] for val, d in zip(point_vals, domain)):
#                     equilibrium_points.append(point_dict)

#             print("Equilibrium points found (symbolic):", equilibrium_points)
#             return equilibrium_points

#         except (NotImplementedError, ValueError) as e:
#             print(f"Symbolic solving failed: {e}. Proceeding with numerical solving.")
#             method = "numerical"

#     if method == "numerical":
#         if domain is None:
#             raise ValueError("Domain must be specified for numerical method.")

#         # Convert sympy expressions to numerical functions
#         full_dynamics_numeric = sympy.lambdify(symbolic_vars, full_dynamics, modules='numpy')

#         def wrapped_f_numeric(variables):
#             return numpy.squeeze(full_dynamics_numeric(*variables))  # Unpack array into individual arguments

#         equilibrium_points = []

#         for _ in range(num_attempts):
#             # Generate random initial guess within the domain
#             initial_guess = numpy.array([numpy.random.uniform(d[0], d[1]) for d in domain])

#             # Solve using a numerical root finder
#             sol = scipy.optimize.root(wrapped_f_numeric, initial_guess)

#             if sol.success:
#                 eq_point = numpy.round(sol.x, decimals=6).tolist()
#                 # Check if the solution is within the domain and unique
#                 if all(d[0] <= val <= d[1] for val, d in zip(eq_point, domain)):
#                     if eq_point not in equilibrium_points:
#                         equilibrium_points.append(eq_point)

#         print("Equilibrium points found: ", equilibrium_points)
#         return equilibrium_points

#     else:
#         raise ValueError("Method must be 'symbolic' or 'numerical'.")


# def find_ep(f, vars, domain, method="symbolic", num_attempts=10, tol=1e-6):
#     """
#     Returns: list[dict] each like {x1: val1, x2: val2, ...}
#              - symbolic branch: SymPy numbers/expressions
#              - numerical branch: Python floats
#     """
#     f = sympy.Matrix(f) if isinstance(f, list) else f
#     symbolic_vars = vars
#     domain = domain

#     if is_control_system:
#         g = system.symbolic_g
#         if u_value is None:
#             u_value = [0] * g.shape[1]
#         elif isinstance(u_value, (int, float)):
#             u_value = [u_value] * g.shape[1]
#         elif len(u_value) != g.shape[1]:
#             raise ValueError("Length of u_value must match number of control inputs.")
#         u_syms = [sympy.symbols(f'u{i+1}') for i in range(g.shape[1])]
#         full_dynamics = (f + g @ sympy.Matrix(u_syms)).subs(dict(zip(u_syms, u_value)))
#     else:
#         full_dynamics = f

#     def in_domain(vals):
#         return all(lo <= v <= hi for v, (lo, hi) in zip(vals, domain))

#     if method == "symbolic":
#         try:
#             sols = sympy.solve(full_dynamics, symbolic_vars, dict=True)
#             if not sols:
#                 raise ValueError("No symbolic solutions.")
#             eqs = []
#             for sol in sols:
#                 pt = {v: sympy.nsimplify(sol[v], rational=True) for v in symbolic_vars}
#                 vals = [float(pt[v]) for v in symbolic_vars]
#                 if in_domain(vals):
#                     eqs.append(pt)
#             return eqs
#         except (NotImplementedError, ValueError) as e:
#             print(f"Symbolic solving failed: {e}. Falling back to numerical.")
#             method = "numerical"

#     if method == "numerical":
#         if domain is None:
#             raise ValueError("Domain must be specified for numerical method.")
#         f_num = sympy.lambdify(symbolic_vars, full_dynamics, modules='numpy')

#         def wrapped_f_numeric(x):
#             return numpy.squeeze(f_num(*x))  # x is 1D

#         eqs = []
#         seen = set()  # for de-dup
#         for _ in range(num_attempts):
#             x0 = numpy.array([numpy.random.uniform(lo, hi) for (lo, hi) in domain], dtype=float)
#             sol = scipy.optimize.root(wrapped_f_numeric, x0)
#             if sol.success:
#                 x = sol.x.astype(float)
#                 if in_domain(x):
#                     # round for stable uniqueness check
#                     key = tuple(numpy.round(x, int(max(0, -numpy.log10(tol)))))
#                     if key not in seen:
#                         seen.add(key)
#                         eqs.append({v: float(val) for v, val in zip(symbolic_vars, x)})
#         return eqs

#     raise ValueError("Method must be 'symbolic' or 'numerical'.")


import sympy as sp
import numpy as np
import scipy.optimize as opt

def find_ep(f, vars, domain, method="symbolic", num_attempts=10, tol=1e-6):
    """
    Find equilibria of \dot{x} = f(x) within a box domain.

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
    f = sp.Matrix(f) if isinstance(f, list) else f
    vars = list(vars)

    def in_domain(vals):
        return all(lo <= v <= hi for v, (lo, hi) in zip(vals, domain))

    if method == "symbolic":
        try:
            sols = sp.solve(f, vars, dict=True)
            if not sols:
                raise ValueError("No symbolic solutions.")
            eqs = []
            for sol in sols:
                pt = {v: sp.nsimplify(sol[v], rational=True) for v in vars}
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
        f_num = sp.lambdify(vars, f, modules="numpy")

        def wrapped_f_numeric(x):
            return np.squeeze(f_num(*x))

        eqs, seen = [], set()
        round_digits = int(max(0, -np.log10(tol)))
        for _ in range(num_attempts):
            x0 = np.array([np.random.uniform(lo, hi) for (lo, hi) in domain], dtype=float)
            sol = opt.root(wrapped_f_numeric, x0)
            if sol.success:
                x = sol.x.astype(float)
                if in_domain(x):
                    key = tuple(np.round(x, round_digits))
                    if key not in seen:
                        seen.add(key)
                        eqs.append({v: float(val) for v, val in zip(vars, x)})
        return eqs

    raise ValueError("Method must be 'symbolic' or 'numerical'.")


def shift_system_to_origin(f, vars, ep, g=None):
    """
    Return shifted fields f̃(z)=f(z+ep) and (optionally) g̃(z)=g(z+ep).
    - f: sympy.Matrix or list of sympy Expr
    - vars: list/tuple of sympy Symbols [x1, x2, ...]
    - ep: dict {xi: val} or sequence [val_i] matching vars
    - g: optional sympy.Matrix or list (same shape as g(x))
    """
    f = sp.Matrix(f) if not isinstance(f, sp.MatrixBase) else f
    vars = list(vars)

    # normalize ep → dict {xi: value}
    if isinstance(ep, dict):
        ep_map = {xi: sp.nsimplify(ep[xi]) for xi in vars}
    else:
        if len(ep) != len(vars):
            raise ValueError("ep length must match number of state variables.")
        ep_map = {xi: sp.nsimplify(val) for xi, val in zip(vars, ep)}

    # substitution x = z + ep (we reuse the same symbol names for z)
    subs_x = {xi: xi + ep_map[xi] for xi in vars}

    f_shifted = sp.simplify(f.subs(subs_x))
    
    if g is None: 
        return f_shifted
    else: 
        g_shifted = None if g is None else sp.simplify(sp.Matrix(g).subs(subs_x))
        return f_shifted, g_shifted


def scale_system(f, vars, M):
    """
    Scale system \\dot{x} = f(x) on [-M,M]^n into [-1,1]^n, 
    but keep the same variable names (x1, x2, ...).

    Args:
        f (sympy.Matrix or list): vector field f(x)
        vars (list[sympy.Symbol]): [x1, x2, ...]
        M (float): scaling factor

    Returns:
        f_scaled (sympy.Matrix) in the same variables
    """
    f = sp.Matrix(f)

    # make dummy symbols to avoid clash: z1, z2, ...
    z_vars = [sp.symbols(f'z{i+1}') for i in range(len(vars))]

    # substitute x -> M*z
    subs_x = {x: M*z for x, z in zip(vars, z_vars)}
    f_scaled_tmp = (1.0/M) * f.subs(subs_x)

    # relabel z back to x
    back_subs = {z: x for x, z in zip(vars, z_vars)}
    f_scaled = sp.simplify(f_scaled_tmp.subs(back_subs))

    return f_scaled


# def shift_system_to_origin(
#     f, symbolic_vars, ep, *, g=None, domain=None
# ):
#     """
#     Create z-coordinates with z = x - ep and return dynamics evaluated at x = z + ep.

#     Args:
#         f (sympy.Matrix or list): vector field f(x)
#         symbolic_vars (list[sympy.Symbol]): [x1, x2, ...]
#         ep (dict or sequence): equilibrium point; preferably {x_i: val_i}
#         g (sympy.Matrix or list or None): input matrix g(x) (optional)
#         domain (list[[lo, hi]] or None): state bounds (optional)

#     Returns:
#         f_shifted (sympy.Matrix)
#         g_shifted (sympy.Matrix or None)
#         domain_shifted (list[[lo, hi]] or None)
#     """
#     # normalise ep to a dict {x_i: val_i}
#     if isinstance(ep, dict):
#         ep_map = {v: sympy.nsimplify(ep[v]) for v in symbolic_vars}
#     else:
#         if len(ep) != len(symbolic_vars):
#             raise ValueError("ep length must match number of state variables.")
#         ep_map = {v: sympy.nsimplify(val) for v, val in zip(symbolic_vars, ep)}

#     subs_x = {v: v + ep_map[v] for v in symbolic_vars}

#     # shift f
#     f = sympy.Matrix(f)
#     f_shifted = sympy.simplify(f.subs(subs_x))

#     # shift g if provided
#     g_shifted = None
#     if g is not None:
#         g_shifted = sympy.simplify(sympy.Matrix(g).subs(subs_x))

#     # shift domain if provided: z = x - ep → bounds shift by (-ep)
#     domain_shifted = None
#     if domain is not None:
#         ep_vals = [float(sympy.N(ep_map[v])) for v in symbolic_vars]
#         if len(domain) != len(ep_vals):
#             raise ValueError("domain length must match number of state variables.")
#         domain_shifted = [
#             [float(lo - e), float(hi - e)]
#             for (lo, hi), e in zip(domain, ep_vals)
#         ]

#     return f_shifted, g_shifted, domain_shifted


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


# def make_patched_clbf_numpy(V_numpy, H_numpy, eps, scale):
#     assert 0.0 < eps < 1.0
#     inv_eps2 = 1.0 / (eps * eps)

#     def _stack_inputs(*args):
#         # Accept (N,d) or (x1, x2, ..., xd)
#         if len(args) == 1:
#             return numpy.atleast_2d(args[0])
#         return numpy.column_stack([numpy.asarray(a).ravel() for a in args])

#     def _call_vec(func, X):
#         """Call func on X (N,d) even if func expects separate coords."""
#         try:
#             y = func(X)  # funcs that already accept (N,d)
#         except TypeError:
#             # funcs like sympy.lambdify expecting (x1, x2, ...)
#             cols = [X[:, i] for i in range(X.shape[1])]
#             y = func(*cols)
#         return numpy.asarray(y, dtype=float).reshape(-1)

#     def bump_of_H(H):
#         b = numpy.zeros_like(H)
#         mid = (H > 1.0 - eps) & (H < 1.0)
#         t = (eps * eps) - (H - 1.0) ** 2
#         b[mid] = numpy.exp(-1.0 / t[mid] + inv_eps2)
#         b[H >= 1.0] = 1.0
#         return b

#     def W_numpy(*args):
#         X = _stack_inputs(*args)         # (N,d)
#         H = _call_vec(H_numpy, X)        # (N,)
#         V2 = scale * _call_vec(V_numpy, X)
#         b = bump_of_H(H)
#         return (1.0 - b) * V2 + b * H    # (N,)

#     return W_numpy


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
    

# def make_patched_clbf_torch(V_torch, H_torch, eps, scale):
#     assert 0.0 < eps < 1.0
#     inv_eps2 = 1.0 / (eps * eps)

#     def bump_of_H(H):
#         b = torch.zeros_like(H)
#         mid = (H > 1.0 - eps) & (H < 1.0)
#         t = (eps * eps) - (H[mid] - 1.0) ** 2
#         b[mid] = torch.exp(-1.0 / t + inv_eps2)
#         b = torch.where(H >= 1.0, torch.ones_like(b), b)
#         return b

#     def W_torch(X):
#         H = H_torch(*(X.unbind(-1)))           # scalar per sample
#         V2 = scale * V_torch(X)
#         b = bump_of_H(H)
#         return (1.0 - b) * V2 + b * H

#     return W_torch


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


# def u_func_numpy_from_sontag_numpy(system, W_numpy, h_fd=1e-6, eps_div=1e-12):
#     """
#     Sontag CLF controller using a *NumPy* CLF callable W_numpy.
#     Works with system.symbolic_f (d×1) and system.symbolic_g (d×m).

#     Returns: u_func(x) that accepts (N,d) or (x1,x2,...,xd) and returns (N,m)
#     """

#     # ---- helpers ----
#     def _stack_inputs(*args):
#         if len(args) == 1:
#             return numpy.atleast_2d(args[0]).astype(float)
#         return numpy.column_stack([numpy.asarray(a, float).ravel() for a in args])

#     def _call_vec(func, X):
#         try:
#             y = func(X)
#         except TypeError:
#             cols = [X[:, i] for i in range(X.shape[1])]
#             y = func(*cols)
#         return numpy.asarray(y, float).reshape(-1)

#     # ---- lambdify f, g to NumPy ----
#     x_syms = list(system.symbolic_vars)  # (x1,...,xd)
#     f_syms = list(system.symbolic_f)     # length d
#     g_syms = numpy.asarray(system.symbolic_g, dtype=object)  # (d×m)

#     f_np_cols = [sympy.lambdify(x_syms, f_syms[i], modules=["numpy"]) for i in range(len(x_syms))]
#     m = g_syms.shape[1] if g_syms.ndim == 2 else 1
#     g_np_cols = [[sympy.lambdify(x_syms, g_syms[i, j], modules=["numpy"]) for j in range(m)]
#                  for i in range(len(x_syms))]

#     def f_numpy(X):
#         # (N,d)
#         cols = [f_np_cols[i](*[X[:, k] for k in range(X.shape[1])]) for i in range(X.shape[1])]
#         return numpy.stack(cols, axis=1).astype(float)  # (N,d)

#     def g_numpy(X):
#         # (N,d,m)
#         out = numpy.empty((X.shape[0], X.shape[1], m), dtype=float)
#         xcols = [X[:, k] for k in range(X.shape[1])]
#         for i in range(X.shape[1]):
#             for j in range(m):
#                 out[:, i, j] = g_np_cols[i][j](*xcols)
#         return out

#     # ---- gradient of W via central finite differences (vectorized over N, loop over d) ----
#     def grad_W_numpy(X):
#         N, d = X.shape
#         G = numpy.empty((N, d), dtype=float)
#         for i in range(d):
#             E = numpy.zeros_like(X)
#             E[:, i] = h_fd
#             Wp = _call_vec(W_numpy, X + E)
#             Wm = _call_vec(W_numpy, X - E)
#             G[:, i] = (Wp - Wm) / (2.0 * h_fd)
#         return G  # (N,d)

#     # ---- final controller ----
#     def u_func(*args):
#         X = _stack_inputs(*args)              # (N,d)
#         gradW = grad_W_numpy(X)               # (N,d)
#         f_val = f_numpy(X)                    # (N,d)
#         g_val = g_numpy(X)                    # (N,d,m)

#         a = numpy.einsum("nd,nd->n", gradW, f_val)           # (N,)
#         b = numpy.einsum("nd,ndm->nm", gradW, g_val)         # (N,m)
#         b_norm_sq = numpy.einsum("nm,nm->n", b, b)           # (N,)
#         denom = b_norm_sq + eps_div                        # (N,)

#         # Sontag's formula (scalar term times b-vector)
#         scalar = - (a + numpy.sqrt(a*a + b_norm_sq*b_norm_sq)) / denom   # (N,)
#         u = (scalar[:, None] * b)                                     # (N,m)
#         return u

#     u_func.is_numpy_func = True
#     return u_func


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


# def closed_loop_system_from_CLF_controller(net, system, clf_gain=1.0):
#     # V and ∇V
#     V = extract_sympy_Net(net)
#     x = sympy.Matrix(system.symbolic_vars)
#     gradV = sympy.Matrix([V]).jacobian(x).T  # (n×1)

#     # u = -0.5 * clf_gain * R^{-1} g(x)^T ∇V  → (m×1)
#     R_inv = sympy.Matrix(system.R).inv()
#     g = sympy.Matrix(system.symbolic_g)       # (n×m)
#     lyznet.tik()
#     u_expr = -sympy.Rational(1, 2) * clf_gain * (R_inv * g.T * gradV)
#     print("Symbolic expression of u computed!")
#     lyznet.tok()

#     lyznet.tik()
#     # f_cl(x) = f(x) + g(x) u(x) (via helper to handle dreal-friendly mult)
#     f_u = get_closed_loop_f_expr(system.symbolic_f, system.symbolic_g, u_expr, system.symbolic_vars)

#     print("Symbolic expression of f_u computed!")
#     lyznet.tok()

#     lyznet.tik()
#     sys_name = f"{system.name}_closed_loop_CLF_gain={clf_gain}"
#     closed_loop_sys = lyznet.DynamicalSystem(f_u, system.domain, sys_name)
#     lyznet.tok()

#     return closed_loop_sys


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

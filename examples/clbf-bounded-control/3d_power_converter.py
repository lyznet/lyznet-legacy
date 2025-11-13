import sympy as sp
import numpy as np
import lyznet

lyznet.utils.set_random_seed(47)

# --- symbols ---
x1, x2, x3 = sp.symbols('x1 x2 x3')

# --- control-affine dynamics f(x) + g(x) u ---
f = sp.Matrix([
    -0.05*x1 - 57.9*x2 + 0.00919*x3,
    1710*x1 + 314*x3,
    -0.271*x1 - 314*x2
])
g = sp.Matrix([
    [0.05 - 57.9*x2,   -57.9*x3],
    [1710 + 1710*x1,        0],
    [0,          1710 + 1710*x1]
])

domain = [[-2, 2]] * 3

u_domain = [[-2.0, 2.0]] * 2; u_norm_bound = None
# u_norm_bound = 2.0; u_domain = None

sys_name = "3d_power_converter"
system = lyznet.ControlAffineSystem(
    f, g, domain, sys_name,    
    u_domain=u_domain, u_norm_bound=u_norm_bound
    )

# --- unsafe set:  { -x1+0.2 ≤ 0,  x1+0.8 ≤ 0,  -(x2-0.001)^2 - x2^3 + 1.22 ≤ 0 }
# Map to our convention "unsafe ⇔ h_i ≥ 1" using h_i = 1 - g_i
h_sympy = [
    1 + x1 - 0.2,                               # 1 - (-x1+0.2)
    1 - x1 - 0.8,                               # 1 - (x1+0.8)
    1 + (x2 - 0.001)**2 + x3**2 - 1.2**2          # 1 - (-(...)+1.22)
]
# (optional) also add domain faces as constraints:
h_sympy = lyznet.add_domain_constraints(h_sympy, (x1, x2, x3), domain)

# --- build exact/soft versions of h (safe set = {h<1}; we shade h≥1 as unsafe) ---
tau = 3.1
h_numpy, h_softmax_numpy, h_softmax_sympy, grad_h_softmax_numpy = lyznet.build_constraints(
    h_sympy, (x1, x2, x3), tau=tau,
    return_grad=True
    )

# update system name for file saving
system.name = f"3d_power_converter_softmax_tau={tau}"

# system.P = np.diag([1, 1, 1])
lyznet.z3_global_quadratic_clf_verifier(system)

c1_P = lyznet.local_stabilization_verifier(system, h=h_sympy) 
c2_P = lyznet.quadratic_clf_verifier(system, c1_P, h=h_sympy) 

# # --- CBF boundary verification on h=1 (dReal) ---
lyznet.cbf_verifier(system, h_softmax_sympy)
eps, scale = lyznet.compatible_quadratic_clf_verifier(
    system, h_softmax_sympy, c2_P=c2_P, band=True)

# # expected result
# eps = 0.0025634765625
# scale = 66.97540983606558

# find stationary pt of h (a non-zero stationary pt meaning h can't be a CLF)
lyznet.seek_softmax_gradient(h_softmax_sympy, (x1, x2, x3), domain, tau=tau, runs=3)


# create patched clbf from V and h
def V_numpy(x):
    X = np.atleast_2d(x)
    return np.sum((X @ system.P) * X, axis=1)


def grad_V_numpy(x):
    X = np.atleast_2d(x)
    return 2.0 * (X @ system.P)


patched_clbf_numpy, grad_patched_clbf_numpy = lyznet.utils.make_patched_clbf_numpy(
    V_numpy, h_softmax_numpy, eps, scale,
    grad_V_numpy=grad_V_numpy, 
    grad_H_numpy=grad_h_softmax_numpy
    )

# u_func_numpy = lyznet.utils.u_func_numpy_from_sontag_numpy(
#     system, patched_clbf_numpy)


# # lin-sontag formula (bounded input, ||u||_2<=u_norm_bound)
# u_func_numpy = lyznet.utils.u_func_numpy_from_lin_sontag_numpy(
#     system, patched_clbf_numpy, 
#     grad_W_numpy=grad_patched_clbf_numpy,
#     )

u_func_numpy = lyznet.utils.u_func_numpy_from_leyva_numpy(
    system, patched_clbf_numpy, 
    grad_W_numpy=grad_patched_clbf_numpy,
    )


system.closed_loop_f_numpy = lyznet.get_closed_loop_f_numpy(
    system, system.f_numpy_vectorized, system.g_numpy_vectorized, u_func_numpy
)

lyznet.plot_V(system, 
              model_path=f"results/{system.name}",
              phase_portrait=True,
              plot_trajectories=True,
              plot_control=True,
              # c2_P=c2_P, 
              u_func=u_func_numpy,
              V_list=[patched_clbf_numpy], 
              c_lists=[[1]], 
              h=h_numpy, 
              surface_func=patched_clbf_numpy,
              proj=(1, 0),
              barrier=patched_clbf_numpy,
              title_surface="Patched CLBF",
              title_contour="Phase Portrait",
              T=0.2, N=50,
              data_paths=["3d_power.csv"],
              plot_barrier=True,
              # data_labels=["SOS CBF-CLF"]              
              )

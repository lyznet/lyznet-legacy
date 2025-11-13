import sympy as sp
import numpy as np
import lyznet

lyznet.utils.set_random_seed(123)

x1, x2 = sp.symbols('x1 x2')

f = sp.Matrix([x1+x2, -2*x1+3*x2])
g = sp.Matrix([[1, 0], [0, 1]])

domain = [[-10, 10]] * 2

sys_name = "2d_linear_clbf"
system = lyznet.ControlAffineSystem(f, g, domain, sys_name)

h_sympy = [- 2 - x1 - x2]
h_sympy = lyznet.add_domain_constraints(h_sympy, (x1, x2), domain)

# translate hard constraints to softmax under-approximations {h_softmax<=1}
tau = 10.0
h_numpy, h_softmax_numpy, h_softmax_sympy, grad_h_numpy = lyznet.build_constraints(
    h_sympy, (x1, x2), tau=tau, return_grad=True
    )

# update system name for file saving
system.name = f"{system.name}_tau={tau}"

# find the largest level set of quadratic CLF that is safe w.r.t. h
c1_P = lyznet.local_stabilization_verifier(system, h=h_sympy) 
c2_P = lyznet.quadratic_clf_verifier(system, c1_P, h=h_sympy) 

# # visualize the constraint
# lyznet.plot_V(system, V_list=[h_softmax_numpy], c_lists=[[1]], 
#               c2_P=c2_P,
#               h=h_numpy, surface_func=h_softmax_numpy)

# verify that the under-approximation {h_softmax<=1} is a CBF
# note that h_softmax cannot be a CLF because it has a non-zero stationary pt.
# see test_gradient_softmax.py (gradient descent to find the
# vanishing gradient point)
lyznet.cbf_verifier(system, h_softmax_sympy)

# verify that h_softmax and the quadratic CLF is strictly compatible
eps, scale = lyznet.compatible_quadratic_clf_verifier(system, h_softmax_sympy, band=True)

# find stationary pt of h (a non-zero stationary pt meaning h can't be a CLF)
lyznet.seek_softmax_gradient(h_softmax_sympy, (x1, x2), domain, tau=tau, runs=3)


# create patched clbf from V and h
def V_numpy(x):
    X = np.atleast_2d(x)
    return np.sum((X @ system.P) * X, axis=1)


def grad_V_numpy(x):
    X = np.atleast_2d(x)
    return 2.0 * (X @ system.P)


patched_clbf_numpy, grad_patched_clbf_numpy = lyznet.utils.make_patched_clbf_numpy(
    V_numpy, h_softmax_numpy, eps, scale, 
    grad_V_numpy=grad_V_numpy, grad_H_numpy=grad_h_numpy
)

# forming closed-loop system for simulation
u_func_numpy = lyznet.utils.u_func_numpy_from_sontag_numpy(
    system, patched_clbf_numpy)

# # if you fancy a QP controller
# u_func_numpy = lyznet.optimization.get_QP_controller(
#     system, patched_clbf_numpy, grad_patched_clbf_numpy
#     )

system.closed_loop_f_numpy = lyznet.get_closed_loop_f_numpy(
    system, system.f_numpy_vectorized, system.g_numpy_vectorized, u_func_numpy
)

# use a slightly larger domain for plotting/simulation
system.domain = [[x[0] - 2, x[1] + 2] for x in domain]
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
              barrier=patched_clbf_numpy,
              title_surface="Patched CLBF",
              title_contour="Phase Portrait",
              data_paths=["2d_linear.csv"],
              T=10, N=50, method='LSODA'
              )

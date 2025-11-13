from matplotlib import rc
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import torch
import numpy as np
import os
from scipy.integrate import solve_ivp
import random
import pandas as pd
import lyznet
from tqdm import tqdm
from matplotlib.lines import Line2D 

plt.rcParams['pdf.fonttype'] = 42

device = 'cuda' if torch.cuda.is_available() else 'cpu'


def plot_accumulated_cost(system, model_path, elm_model, u_func, Q, R, T=10, 
                          step_size=0.02, save_csv=True, 
                          closed_loop_f_numpy=None):
    domain = system.domain

    if system.system_type == "DynamicalSystem":
        f_np = lambda t, x: system.f_numpy_vectorized(x) 
    else: 
        # For non-autonomous systems, ensure closed_loop_f_numpy is provided
        if closed_loop_f_numpy is None:
            # raise ValueError("The system is not autonomous, "
            #                  "but a closed-loop vector field is not given.")
            closed_loop_f_numpy = system.closed_loop_f_numpy
        f_np = lambda t, x: closed_loop_f_numpy(x)

    initial_conditions = [d[0]/3 for d in domain]

    fig, ax = plt.subplots()

    # Solve the differential equation from the given initial conditions
    sol = solve_ivp(f_np, [0, T], initial_conditions, method='RK45', 
                    t_eval=np.linspace(0, T, int(T/step_size)))

    # Calculate cost at each time step
    cost_values = []
    for x in sol.y.T:
        x_np = np.array(x)
        # print("x: ", x_np.shape)
        if hasattr(u_func, 'is_numpy_func') and u_func.is_numpy_func:
            u_np = u_func(x_np).T
            Q = system.Q
            R = system.R
        elif elm_model is None:
            x_tensor = torch.tensor(x_np, dtype=torch.float32).view(1, -1)
            u_np = u_func(x_tensor).squeeze(0).detach().numpy()  
        else:
            u_np = u_func(x_np).T 

        # print("Q: ", Q.shape)
        # print("x: ", x_np.shape)
        # print("R: ", R.shape)
        # print("u: ", u_np.shape)        
        cost = x_np.T @ Q @ x_np + u_np.T @ R @ u_np
        cost_values.append(cost)

    accumulated_cost = np.cumsum(np.array(cost_values) * step_size)

    ax.plot(sol.t, accumulated_cost, label='Accumulated Cost')

    ax.set_xlabel('Time')
    ax.set_ylabel('Accumulated Cost')
    ax.set_title('Accumulated Cost Over Time')

    if not os.path.exists('results'):
        os.makedirs('results')
    plt.savefig(f'{model_path}_cost.pdf', format='pdf', dpi=300)
    plt.close(fig)

    if save_csv:
        cost_data = pd.DataFrame({'Time': sol.t, 'Cost': accumulated_cost})
        csv_file_path = f'{model_path}_cost.csv'
        cost_data.to_csv(csv_file_path, index=False)


# def simulate_trajectories(system, model_path, n=50, T=20, 
#                           closed_loop_f_numpy=None, plot_control=False,
#                           u_func=None, barrier=None, max_trials=5000,
#                           plot_barrier=False, debug=False,
#                           method='RK45', rtol=1e-4, atol=1e-8,
#                           max_step=0.2):

#     print(f"Simulating {n} trajectories from random initial conditions...")
#     fig, ax = plt.subplots()
#     domain = system.domain

#     if system.system_type == "DynamicalSystem":
#         f = lambda t, x: system.f_numpy_vectorized(x)
#     else:
#         if closed_loop_f_numpy is None:
#             closed_loop_f_numpy = system.closed_loop_f_numpy
#         f = lambda t, x: closed_loop_f_numpy(x)

#     all_u_values, all_h_values, all_t_values = [], [], []
#     lyznet.tik()

#     # for _ in range(n):
#     for _ in tqdm(range(n), desc="Trajectories", unit="traj"):
#         # --- pick initial_conditions ---
#         if barrier is None:
#             # conservative shrunken box
#             half_domain = [[d[0] / 3.0, d[1] / 3.0] for d in domain]
#             initial_conditions = [random.uniform(*d) for d in half_domain]
#         else:
#             # full domain but require barrier(x0) <= 1.0; fallback to conservative box
#             found = False
#             for _try in range(max_trials):
#                 x0 = [random.uniform(*d) for d in domain]
#                 try:
#                     # val = float(np.asarray(barrier(x0)).squeeze())
#                     val = float(np.asarray(barrier(*x0)).squeeze())
#                 except Exception:
#                     val = np.inf
#                 if np.isfinite(val) and val <= 1.0:
#                     initial_conditions = x0
#                     found = True
#                     break
#             if not found:
#                 print("[WARN] No IC with barrier<=1 found; using conservative domain.")
#                 half_domain = [[d[0] / 3.0, d[1] / 3.0] for d in domain]
#                 initial_conditions = [random.uniform(*d) for d in half_domain]
#         # --- end IC selection ---

#         # debug = True
#         if debug:
#             print(f"[DEBUG] Trajectory {_+1}/{n}: x0={np.round(initial_conditions,4)}")
#             if barrier is not None:
#                 print(f"[DEBUG] barrier(x0)={val:.4f}")
#             evals = {'n': 0}

#         def rhs(t, y):
#             out = f(t, y)
#             out = np.asarray(out, float).reshape(-1)   # <-- ensure 1-D
#             if debug:
#                 evals['n'] += 1
#                 if (evals['n'] % 5000) == 0:
#                     print(f"[DEBUG] f evals={evals['n']}, t={t:.4f}")
#             return out

#         sol = solve_ivp(rhs, [0, T], initial_conditions,
#                         method=method, rtol=rtol, atol=atol, max_step=max_step)

#         # sol = solve_ivp(rhs, [0, T], initial_conditions,
#         #                 method='LSODA', rtol=1e-4, atol=1e-8, max_step=0.2)

#         # sol = solve_ivp(rhs, [0, T], initial_conditions,
#         #                 method='Radau', rtol=1e-3, atol=1e-6, max_step=0.02)

#         # sol = solve_ivp(rhs, [0, T], initial_conditions, 
#         #                 method='RK45', rtol=1e-3, atol=1e-6, max_step=0.1, 
#         #                 # t_eval=np.linspace(0, T, 500)
#         #                 )

#         if debug:
#             print(f"[DEBUG] t_end={sol.t[-1]:.4f}, steps={len(sol.t)}, status={sol.status}")

#         for i in range(sol.y.shape[0]):
#             ax.plot(sol.t, sol.y[i], linewidth=1,
#                     label=f'Dimension {i+1}' if _ == 0 else "")

#         if plot_control and u_func is not None:
#             u_values = [u_func(x) for x in sol.y.T]
#             all_u_values.append(u_values)
#             all_t_values.append(sol.t)

#         if plot_barrier and barrier is not None:
#             # h_vals = [float(np.asarray(barrier(x)).squeeze()) for x in sol.y.T]
#             h_vals = [float(np.asarray(barrier(*x)).squeeze()) for x in sol.y.T]
#             all_h_values.append((sol.t, np.array(h_vals)))

#     ax.set_xlabel('Time')
#     ax.set_ylabel('States')
#     ax.set_title('States Over Time')

#     if not os.path.exists('results'):
#         os.makedirs('results')
#     plt.tight_layout() 
#     plt.savefig(f'{model_path}_{n}_trajectories_[0,{T}].pdf', format='pdf', dpi=300)
#     plt.close(fig)

#     if plot_control and u_func is not None:
#         fig_u, ax_u = plt.subplots()
#         for u_vals, t_vals in zip(all_u_values, all_t_values):
#             u_vals = np.array(u_vals)
#             ax_u.plot(t_vals, u_vals[:, 0], label="Control Input $u(t)$")
#         ax_u.set_xlabel('Time')
#         ax_u.set_ylabel('Control Inputs') 
#         ax_u.set_title('Control Inputs Over Time')
#         plt.tight_layout() 
#         plt.savefig(f'{model_path}_{n}_control_inputs_[0,{T}].pdf', format='pdf', dpi=300)
#         plt.close(fig_u)

#     # Plot barrier values along trajectories
#     if barrier is not None and all_h_values:
#         fig_h, ax_h = plt.subplots()
#         for t_vals, h_vals in all_h_values:
#             ax_h.plot(t_vals, h_vals, linewidth=1)
#         ax_h.axhline(1.0, linestyle='--', color='k', linewidth=1.5)  # h=1 reference
#         ax_h.set_xlabel('Time')
#         ax_h.set_ylabel('$h(x(t))$')
#         ax_h.set_title('Barrier values along trajectories')
#         plt.tight_layout()
#         plt.savefig(f'{model_path}_{n}_barrier_[0,{T}].pdf', format='pdf', dpi=300)
#         plt.close(fig_h)

#     lyznet.tok()


def simulate_trajectories(system, model_path, n=50, T=20, 
                          closed_loop_f_numpy=None, plot_control=False,
                          u_func=None, barrier=None, max_trials=5000,
                          plot_barrier=False, debug=False,
                          method='RK45', rtol=1e-4, atol=1e-8, max_step=0.2,
                          initial_conditions=None,        # NEW
                          save_trajectories=False):       # NEW
    """
    initial_conditions:
        - None -> fallback to sampling as before
        - list/tuple of length d -> one fixed IC
        - list of iterables -> multiple fixed ICs
    save_trajectories:
        - True -> save each trajectory to both CSV and NPZ
    """
    print(f"Simulating {n if initial_conditions is None else (1 if isinstance(initial_conditions[0], (int, float)) else len(initial_conditions))} trajectories...")
    fig, ax = plt.subplots()
    domain = system.domain

    if system.system_type == "DynamicalSystem":
        f = lambda t, x: system.f_numpy_vectorized(x)
    else:
        if closed_loop_f_numpy is None:
            closed_loop_f_numpy = system.closed_loop_f_numpy
        f = lambda t, x: closed_loop_f_numpy(x)

    def eval_u(x_np):
        if u_func is None:
            return None
        if hasattr(u_func, 'is_numpy_func') and u_func.is_numpy_func:
            u = u_func(x_np)
            return np.asarray(u, dtype=float).ravel()
        x_tensor = torch.tensor(x_np, dtype=torch.float32).view(1, -1)
        u = u_func(x_tensor).squeeze(0).detach().cpu().numpy()
        return np.asarray(u, dtype=float).ravel()

    # normalise initial_conditions into a list of vectors
    if initial_conditions is None:
        runs = range(n)
    else:
        if isinstance(initial_conditions, (list, tuple)) and len(initial_conditions) > 0 and isinstance(initial_conditions[0], (int, float)):
            runs = [list(map(float, initial_conditions))]
        else:
            runs = [list(map(float, ic)) for ic in initial_conditions]

    all_u_values, all_h_values, all_t_values = [], [], []

    lyznet.tik()
    for idx, item in enumerate(runs):
        # pick IC
        if initial_conditions is None:
            if barrier is None:
                half_domain = [[d[0] / 3.0, d[1] / 3.0] for d in domain]
                x0 = [random.uniform(*d) for d in half_domain]
            else:
                found = False
                for _try in range(max_trials):
                    x0_try = [random.uniform(*d) for d in domain]
                    try:
                        val = float(np.asarray(barrier(*x0_try)).squeeze())
                    except Exception:
                        val = np.inf
                    if np.isfinite(val) and val <= 1.0:
                        x0 = x0_try
                        found = True
                        break
                if not found:
                    print("[WARN] No IC with barrier<=1 found; using conservative domain.")
                    half_domain = [[d[0] / 3.0, d[1] / 3.0] for d in domain]
                    x0 = [random.uniform(*d) for d in half_domain]
        else:
            x0 = item

        if debug:
            print(f"[DEBUG] Trajectory {idx+1}: x0={np.round(x0,4)}")

        def rhs(t, y):
            out = f(t, y)
            return np.asarray(out, float).reshape(-1)

        sol = solve_ivp(rhs, [0, T], x0,
                        method=method, rtol=rtol, atol=atol, max_step=max_step)

        # plot states
        for i in range(sol.y.shape[0]):
            ax.plot(sol.t, sol.y[i], linewidth=1, label=f'Dimension {i+1}' if idx == 0 else "")

        # control and barrier along the path
        U = None
        if plot_control and u_func is not None:
            U = np.vstack([eval_u(x) for x in sol.y.T])
            all_u_values.append(U)
            all_t_values.append(sol.t)

        H = None
        if plot_barrier and barrier is not None:
            H = np.array([float(np.asarray(barrier(*x)).squeeze()) for x in sol.y.T])
            all_h_values.append((sol.t, H))

        # save both CSV and NPZ if requested
        if save_trajectories:
            base_csv = f"{model_path}_traj{idx:03d}.csv"
            base_npz = f"{model_path}_traj{idx:03d}.npz"
            os.makedirs(os.path.dirname(model_path), exist_ok=True)

            df = pd.DataFrame(sol.y.T, columns=[f"x{i+1}" for i in range(sol.y.shape[0])])
            df.insert(0, "t", sol.t)
            if U is not None:
                for k in range(U.shape[1]):
                    df[f"u{k+1}"] = U[:, k]
            if H is not None:
                df["h"] = H
            df.to_csv(base_csv, index=False)

            np.savez(base_npz, t=sol.t, X=sol.y.T, U=U, H=H, x0=np.array(x0, dtype=float), status=sol.status)

    ax.set_xlabel('Time')
    ax.set_ylabel('States')
    ax.set_title('States Over Time')
    os.makedirs('results', exist_ok=True)
    plt.tight_layout()
    plt.savefig(f'{model_path}_{len(runs) if initial_conditions is not None else n}_trajectories_[0,{T}].pdf', format='pdf', dpi=300)
    plt.close(fig)

    if plot_control and u_func is not None and all_u_values:
        fig_u, ax_u = plt.subplots()
        for U, t_vals in zip(all_u_values, all_t_values):
            ax_u.plot(t_vals, U[:, 0], label="Control Input $u_1(t)$")
        ax_u.set_xlabel('Time')
        ax_u.set_ylabel('Control Inputs')
        ax_u.set_title('Control Inputs Over Time')
        plt.tight_layout()
        plt.savefig(f'{model_path}_{len(all_u_values)}_control_inputs_[0,{T}].pdf', format='pdf', dpi=300)
        plt.close(fig_u)

    if barrier is not None and all_h_values:
        fig_h, ax_h = plt.subplots()
        for t_vals, h_vals in all_h_values:
            ax_h.plot(t_vals, h_vals, linewidth=1)
        ax_h.axhline(1.0, linestyle='--', color='k', linewidth=1.5)
        ax_h.set_xlabel('Time')
        ax_h.set_ylabel('$h(x(t))$')
        ax_h.set_title('Barrier values along trajectories')
        plt.tight_layout()
        plt.savefig(f'{model_path}_{len(all_h_values)}_barrier_[0,{T}].pdf', format='pdf', dpi=300)
        plt.close(fig_h)

    lyznet.tok()


# def simulate_trajectories(system, model_path, n=50, T=20, 
#                           closed_loop_f_numpy=None, plot_control=False,
#                           u_func=None):
#     print(f"Simulating {n} trajectories from random intitial conditions...")
#     fig, ax = plt.subplots() 
#     domain = system.domain  
#     if system.system_type == "DynamicalSystem":
#         f = lambda t, x: system.f_numpy_vectorized(x) 
#     else: 
#         # For non-autonomous systems, ensure closed_loop_f_numpy is provided
#         if closed_loop_f_numpy is None:
#             # raise ValueError("The system is not autonomous, "
#             #                  "but a closed-loop vector field is not given.")
#             closed_loop_f_numpy = system.closed_loop_f_numpy
#         f = lambda t, x: closed_loop_f_numpy(x)

#     all_u_values = []
#     all_t_values = []

#     lyznet.tik()
#     for _ in range(n):
#         # Random initial conditions within the full domain
#         # initial_conditions = [random.uniform(*d) for d in domain]

#         # Try initial conditions within a smaller domain
#         half_domain = [[d[0] / 3, d[1] / 3] for d in domain]
#         initial_conditions = [random.uniform(*d) for d in half_domain]

#         # Solve differential equation using RK45
#         sol = solve_ivp(f, [0, T], initial_conditions, method='RK45', 
#                         t_eval=np.linspace(0, T, 500))
#         # Plot each dimension of the solution against time
#         for i in range(sol.y.shape[0]):
#             ax.plot(sol.t, sol.y[i], linewidth=1, 
#                     label=f'Dimension {i+1}' if _ == 0 else "")

#         # Calculate and store u_func values if plot_control is True
#         if plot_control and u_func is not None:
#             u_values = []
#             for x in sol.y.T:
#                 u_np = u_func(x)
#                 u_values.append(u_np)
#             all_u_values.append(u_values)
#             all_t_values.append(sol.t)

#     ax.set_xlabel('Time')
#     ax.set_ylabel('States')
#     ax.set_title('States Over Time')

#     if not os.path.exists('results'):
#         os.makedirs('results')
#     plt.savefig(f'{model_path}_{n}_trajectories_[0,{T}].pdf', 
#                 format='pdf', dpi=300)
#     plt.close(fig)

#     # If plot_control is True, create a separate figure for control inputs
#     if plot_control and u_func is not None:
#         fig_u, ax_u = plt.subplots(figsize=(10, 6))
#         for u_vals, t_vals in zip(all_u_values, all_t_values):
#             u_vals = np.array(u_vals)
#             ax_u.plot(t_vals, u_vals[:, 0], label="Control Input u(t)")
        
#         ax_u.set_xlabel('Time')
#         ax_u.set_ylabel('Control Inputs')
#         ax_u.set_title('Control Inputs Over Time')

#         plt.savefig(f'{model_path}_{n}_control_inputs_[0,{T}].pdf', 
#                     format='pdf', dpi=300)
#         plt.close(fig_u)

#     lyznet.tok()


# def evaluate_vector_field(x1, x2, system, closed_loop_f_numpy, proj=(0, 1)):
#     d = len(system.symbolic_vars)
#     zero_dims = d - 2
#     x_dims = [np.zeros_like(x1) for _ in range(zero_dims)]
#     input_array = np.vstack(
#         [x1.ravel(), x2.ravel()] + [x_dim.ravel() for x_dim in x_dims]
#     ).T
#     # print("input_array: ", input_array.shape)
#     # f_values = [f_np(*input_array.T) for f_np in system.f_numpy]
#     # f_values = system.f_numpy(*input_array.T)
#     if system.system_type == "DynamicalSystem":
#         f_values = system.f_numpy_vectorized(input_array).T 
#         # print(f_values.shape)
#     else: 
#         # # For non-autonomous systems, ensure closed_loop_f_numpy is provided
#         if closed_loop_f_numpy is None:
#             # raise ValueError("The system is not autonomous, "
#             #                  "but a closed-loop vector field is not given.")
#             closed_loop_f_numpy = system.closed_loop_f_numpy
#         f_values = closed_loop_f_numpy(input_array).T
#     f_values = np.array(f_values)[:2]  # Only taking first two dimensions
#     # print("f_values: ", f_values.shape)
#     return f_values[0].reshape(x1.shape), f_values[1].reshape(x2.shape)


def evaluate_vector_field(xa, xb, system, closed_loop_f_numpy, proj=(0, 1)):
    d = len(system.symbolic_vars)
    i, j = proj

    # build the slice on the (i,j) plane with other dims = 0
    coord_list = []
    for k in range(d):
        if k == i:
            coord_list.append(xa.ravel())
        elif k == j:
            coord_list.append(xb.ravel())
        else:
            coord_list.append(np.zeros_like(xa.ravel()))
    input_array = np.vstack(coord_list).T  # (N, d)

    if system.system_type == "DynamicalSystem":
        F = system.f_numpy_vectorized(input_array).T  # (d, N)
    else:
        if closed_loop_f_numpy is None:
            closed_loop_f_numpy = system.closed_loop_f_numpy
        F = closed_loop_f_numpy(input_array).T  # (d, N)

    DX = F[i].reshape(xa.shape)
    DY = F[j].reshape(xb.shape)
    return DX, DY


def plot_phase_portrait(Xd, Yd, system, closed_loop_f_numpy=None, proj=(0, 1)):
    DX, DY = evaluate_vector_field(Xd, Yd, system, closed_loop_f_numpy, proj)
    # print("DX: ", DX)
    # print("DY: ", DY)
    plt.streamplot(Xd, Yd, DX, DY, color='gray', linewidth=0.5, density=0.8, 
                   arrowstyle='-|>', arrowsize=1)


def evaluate_dynamics(f, x):
    x_split = torch.split(x, 1, dim=1)
    result = []
    for fi in f:
        args = [x_s.squeeze() for x_s in x_split]
        result.append(fi(*args))
    return result


def plot_lie_derivative(system, net, x_tensor, x1, x2, ax):
    # Calculate V and its gradient
    x_tensor.requires_grad = True
    V = net(x_tensor).squeeze()
    V_grad = torch.autograd.grad(V.sum(), x_tensor, create_graph=True)[0]

    # Calculate dynamics and V_dot
    f_values = evaluate_dynamics(system.f_torch, x_tensor)
    f_tensor = torch.stack(f_values, dim=1)
    V_dot = (V_grad * f_tensor).sum(dim=1)

    # Reshape V_dot for plotting
    V_dot_reshaped = V_dot.detach().cpu().numpy().reshape(x1.shape)

    # Overlay the lie derivative plot on the same axes
    ax.plot_surface(x1, x2, V_dot_reshaped, color='red', alpha=0.5, 
                    label="Lie Derivative")


def plot_obstacles(ax, obstacles):
    for obstacle in obstacles:
        if obstacle['type'] == 'rectangle':
            center = obstacle['center']
            width = obstacle['width']
            height = obstacle['height']
            lower_left_corner = (center[0] - width / 2, center[1] - height / 2)
            rect = Rectangle(lower_left_corner, width, height, color='grey', 
                             alpha=0.7)
            ax.add_patch(rect)
        elif obstacle['type'] == 'circle':
            center = obstacle['center']
            radius = obstacle['radius']
            circle = Circle(center, radius, color='grey', alpha=0.7)
            ax.add_patch(circle)


def plot_V(system, net=None, model_path=None, V_list=None, c_lists=None,
           V_labels=None, c1_V=None, c2_V=None, c1_P=None, c2_P=None, 
           phase_portrait=None, elm_model=None, lie_derivative=None, 
           plot_trajectories=None, N=50, T=20, plot_cost=None,
           u_func=None, Q=None, R=None, closed_loop_f_numpy=None,
           obstacles=None, plot_control=True, h=None, bias_correction=False,
           surface_func=None, proj=(0, 1), data=None, data_labels=None,
           data_paths=None, title_surface="Learned Lyapunov Function",
           title_contour="Level Sets", barrier=None, plot_barrier=None,
           method="RK45", rtol=1e-4, atol=1e-8, max_step=0.2,
           initial_conditions=None, save_trajectories=False):

    domain = system.domain
    d = len(system.symbolic_vars)

    print('_' * 50)
    print("Plotting...")
    lyznet.tik()

    # Compute bias correction if enabled
    V_bias = 0
    DV_bias = 0
    if bias_correction and net is not None:
        x_zero = torch.zeros((1, len(system.symbolic_vars)), dtype=torch.float32).to(device)
        x_zero.requires_grad = True
        V_zero = net(x_zero).squeeze()
        DV_bias = torch.autograd.grad(V_zero.sum(), x_zero, create_graph=False)[0].detach().cpu().numpy()
        V_bias = V_zero.item()

    if d == 1:
        x1 = np.linspace(*domain[0], 400)
        x1 = x1.reshape(-1, 1)  # Reshape to 2D array for consistency
        input_array = x1
        P = system.P

        if P is not None:
            def quad_V(x):
                return x.T @ P @ x

            quad_V_test = np.array(
                [quad_V(x) for x in input_array]
                ).reshape(x1.shape)

        if elm_model is not None: 
            weights, bias, beta = elm_model

            def elm_V(x):
                H = np.matmul(x, weights.T) + bias.T
                return np.tanh(H) @ beta
            V_test = np.array(
                [elm_V(x) for x in input_array]
                ).reshape(x1.shape)
        elif net is not None: 
            x_test = torch.tensor(input_array, dtype=torch.float32).to(device)
            V_net = net(x_test)
            V_test = V_net.detach().cpu().numpy().reshape(x1.shape)

            if bias_correction:
                V_test = V_test - (input_array @ DV_bias.T + V_bias)

        else: 
            if P is not None:
                V_test = quad_V_test
            else:
                V_test = None

        fig = plt.figure(figsize=(12, 6))  # Set figure size
        ax1 = fig.add_subplot(121)
        if V_test is not None:
            ax1.plot(x1, V_test, label="Learned Lyapunov Function")

        # Plotting level sets for 1D

        if c1_V is not None or c2_V is not None: 
            level_values = [c1_V, c2_V]  # Add other level values if needed
            for level in level_values:
                if level is not None:
                    level_points = x1[(V_test < level) 
                                      & (np.abs(V_test - level) < 1e-2)]
                    ax1.plot(level_points, [level] * len(level_points), 'ro')  

            for x_val in level_points:
                ax1.axvline(x=x_val, color='k', linestyle='--', alpha=0.7)

        ax1.set_xlabel(r"$x_1$", fontsize=24)
        ax1.set_ylabel("V(x)", fontsize=24)
        ax1.set_title("Learned Lyapunov Function")
        ax1.legend()

    else: 
        # projection indices
        i, j = proj

        # grid along axes i,j
        # Generate samples for contour plot
        x1 = np.linspace(*domain[i], 200)
        x2 = np.linspace(*domain[j], 200)
        x1, x2 = np.meshgrid(x1, x2)

        # other dims set to 0
        coord_list = []
        for k in range(d):
            if k == i:
                coord_list.append(x1.ravel())
            elif k == j:
                coord_list.append(x2.ravel())
            else:
                coord_list.append(np.zeros_like(x1.ravel()))
        input_array = np.vstack(coord_list).T

        if system.P is not None:
            P = system.P

            def quad_V(x):
                return x.T @ P @ x

            quad_V_test = np.array([quad_V(x) for x in input_array]).reshape(x1.shape)

        if elm_model is not None: 
            weights, bias, beta = elm_model

            def elm_V(x):
                H = np.matmul(x, weights.T) + bias.T
                return np.tanh(H) @ beta
            V_test = np.array([elm_V(x) for x in input_array]).reshape(x1.shape)
        elif net is not None: 
            x_test = torch.tensor(input_array, dtype=torch.float32).to(device)
            V_net = net(x_test)
            V_test = V_net.detach().cpu().numpy().reshape(x1.shape)
        
            if bias_correction:
                V_test = V_test - (input_array @ DV_bias.T + V_bias).reshape(x1.shape)

        elif surface_func is not None:
            func_input_split = np.split(input_array, input_array.shape[1], axis=1)
            V_test = surface_func(*func_input_split).reshape(x1.shape)        
        elif system.P is not None:
            V_test = quad_V_test
        else:
            V_test = None

        fig = plt.figure(figsize=(12, 6))  # Set figure size

        # Subplot 1: 3D surface plot of the learned function
        ax1 = fig.add_subplot(121, projection="3d")
        if V_test is not None:
            ax1.plot_surface(x1, x2, V_test)  # Plot the learned function
        ax1.set_xlabel(fr"$x_{i+1}$", fontsize=24)
        ax1.set_ylabel(fr"$x_{j+1}$", fontsize=24)

        # ax1.set_zlabel("V(x)")
        ax1.set_title(title_surface)

        if net is not None and lie_derivative is not None:
            plot_lie_derivative(system, net, x_test, x1, x2, ax1)

        # Subplot 2: Contour plot of target set and level sets
        ax2 = fig.add_subplot(122)
        handles, labels = [], []
        if V_list is not None and c_lists is not None:
            color_list = ['g', 'b', 'c', 'm', 'y', 'k']
            # handles, labels = [], []
            for k, (func, levels, color) in enumerate(zip(V_list, c_lists, color_list)):
                func_input_split = np.split(input_array, input_array.shape[1], axis=1)
                func_eval = func(*func_input_split).reshape(x1.shape)
                cs = ax2.contour(x1, x2, func_eval, levels=levels,
                                 colors=color, linewidths=2, linestyles='-.')

                handle = Line2D([0], [0], linestyle='-.', linewidth=2, color=color)
                if V_labels and len(V_labels) > 0 and k < len(V_labels):
                    handles.append(handle)
                    labels.append(V_labels[k])

        if c1_P is not None: 
            ax2.contour(x1, x2, quad_V_test, levels=[c1_P], 
                        colors='r', linewidths=2, linestyles='--')
        
        if c2_P is not None: 
            ax2.contour(x1, x2, quad_V_test, levels=[c2_P], 
                        colors='r', linewidths=2, linestyles='--')
        
        if c1_V is not None:
            cs1 = ax2.contour(x1, x2, V_test, colors='b', levels=[c1_V])
            ax2.clabel(cs1, inline=1, fontsize=6)
        
        if c2_V is not None:
            cs2 = ax2.contour(x1, x2, V_test, colors='b', levels=[c2_V], 
                              linewidths=3)    
            ax2.clabel(cs2, inline=1, fontsize=10)

        if phase_portrait is not None:
            plot_phase_portrait(x1, x2, system, 
                                closed_loop_f_numpy=closed_loop_f_numpy,
                                proj=proj
                                )

        # ax2.set_xlabel(r'$x_1$', fontsize=24)
        # ax2.set_ylabel(r'$x_2$', fontsize=24)
        ax2.set_xlabel(fr"$x_{i+1}$", fontsize=24)
        ax2.set_ylabel(fr"$x_{j+1}$", fontsize=24)
        
        ax2.set_title(title_contour)

    lyznet.tok()    

    if obstacles is not None:
        plot_obstacles(ax2, obstacles)

    if h is not None:
        h_values = np.array([h(xi) for xi in input_array]).reshape(x1.shape)
        ax2.contourf(x1, x2, h_values, levels=[1, np.inf], 
                     # colors=['grey'], 
                     colors=['lightcoral'],  # or 'salmon', 'pink', 'tomato'
                     alpha=0.7)

    if plot_trajectories is not None:
        simulate_trajectories(system, model_path, 
                              n=N, 
                              T=T,
                              closed_loop_f_numpy=closed_loop_f_numpy,
                              plot_control=plot_control,
                              u_func=u_func,
                              barrier=barrier,
                              plot_barrier=plot_barrier,
                              method=method, atol=atol, rtol=rtol, 
                              max_step=max_step,
                              initial_conditions=initial_conditions,
                              save_trajectories=save_trajectories
                              )

    if plot_cost is not None:
        plot_accumulated_cost(system, model_path, elm_model, 
                              u_func, Q, R, T=10, 
                              step_size=0.02, save_csv=True,
                              closed_loop_f_numpy=closed_loop_f_numpy)

    if data_paths:
        paths = data_paths if isinstance(data_paths, (list, tuple)) else [data_paths]
        path_labels = data_labels if isinstance(data_labels, (list, tuple)) else [None] * len(paths)
        for path, lbl in zip(paths, path_labels):
            df = pd.read_csv(path, header=None)
            xg, yg = df.iloc[:, 0], df.iloc[:, 1]
            hdl, = ax2.plot(xg, yg, ".", ms=3, color="red", label=lbl)
            if data_labels:
                handles.append(hdl)
                labels.append(hdl.get_label())

    if data is not None:
        arrays = data if isinstance(data, (list, tuple)) else [data]
        labels = data_labels if isinstance(data_labels, (list, tuple)) else [None] * len(arrays)
        for arr, lbl in zip(arrays, labels):
            arr = np.asarray(arr)
            i, j = proj
            hdl, = ax2.plot(arr[:, i], arr[:, j], ".", ms=3, color="red", label=lbl)

            if data_labels:
                handles.append(hdl)
                labels.append(hdl.get_label())

    if data_labels:
        ax2.legend(handles, labels, loc="best", fontsize=10)

    ax2.set_xlim(*domain[i])
    ax2.set_ylim(*domain[j])
    ax2.margins(x=0, y=0)

    plt.tight_layout()
    if not os.path.exists('results'):
        os.makedirs('results')
    plt.savefig(f'{model_path}.pdf', format='pdf', dpi=300)
    plt.close(fig)
    # plt.show()

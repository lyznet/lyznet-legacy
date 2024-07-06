import os
import time 

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from tqdm import tqdm
from joblib import Parallel, delayed
import torch


def generate_data(system, n_samples=None, v_max=200, 
                  overwrite=False, n_nodes=32, plot=True, 
                  transform="tanh", omega=None):
    domain = system.domain
    d = len(domain)  

    X_MAX = 1e+6
    eps = 1e-7
    T = 1

    def augmented_dynamics(t, z):
        # dz_ = [func(*z[:-1]) for func in system.f_numpy]
        dz_ = list(system.f_numpy(*z[:-1]))
        if omega is not None: 
            # data generation for Lyapunov equation Dv*f = -omega(x)
            # Makes it 2D with shape (1, len(z) - 1)
            z_tensor = torch.tensor([z[:-1]], dtype=torch.float32)  
            dz = omega(z_tensor).detach().numpy()
            # print("dz: ", dz)
        else: 
            dz = sum([s**2 for s in z[:-1]])
        return dz_ + [dz]

    def get_train_output(x, z, depth=0):
        # print("x: ", x)
        if np.linalg.norm(x) <= eps:
            if omega is not None:
                # data generation for Lyapunov equation
                y = z  # no transform needed
                z_T = z
            elif transform == "exp":
                # y = 1 - np.exp(-40/v_max*z)  # 1-exp(-40) is practically 1
                y = 1 - np.exp(-20/v_max*z) 
                z_T = z                
            else:
                y = np.tanh(20/v_max*z)  # tanh(20) is practically 1
                z_T = z
        elif z > v_max or np.linalg.norm(x) > X_MAX:
            y = 1.0
            z_T = v_max  # the largest recorded value for unstable initial cdts 
        else:
            sol = solve_ivp(lambda t, z: augmented_dynamics(t, z), [0, T], 
                            list(x) + [z], rtol=1e-6, atol=1e-9)
            current_x = np.array([sol.y[i][-1] for i in range(len(x))])
            current_z = sol.y[len(x)][-1]
            y, z_T = get_train_output(current_x, current_z, depth=depth+1)
        return [y, z_T]

    def generate_train_data(x):
        y, z_T = get_train_output(x, 0)
        return [x, y, z_T]

    if not os.path.exists('results'):
        os.makedirs('results')
    t_filename = (f'results/{system.name}_data_{n_samples}_samples'
                  f'_v_max_{v_max}.npy')
    z_values = None
    print('_' * 50)
    print("Generating training data from numerical integration:")
    if os.path.exists(t_filename) and not overwrite:
        print("Data exists. Loading training data...")
        t_data = np.load(t_filename)
        x_train, y_train = t_data[:, :-1], t_data[:, -1]
    else:
        print("Generating new training data...")
        start_time = time.time()    
        x_train = np.array([np.random.uniform(dim[0], dim[1], n_samples) 
                            for dim in domain]).T
        results = Parallel(n_jobs=n_nodes)(
            delayed(generate_train_data)(x) for x in tqdm(x_train)
            )
        x_train = np.array([res[0] for res in results])
        y_train = np.array([res[1] for res in results])
        z_values = np.array([res[2] for res in results])
        print("Saving training data...")
        t_data = np.column_stack((x_train, y_train))
        np.save(t_filename, t_data)
        end_time = time.time()
        print(f"Time taken for generating data: " 
              f"{end_time - start_time} seconds.\n")

    if plot:  
        plt.figure()    

        if d == 1:
            plt.scatter(x_train, np.zeros_like(x_train), c=y_train, 
                        cmap='coolwarm', s=1)  
        else:
            plt.scatter(x_train[:, 0], x_train[:, 1], c=y_train, 
                        cmap='coolwarm', s=1)  

        plt.savefig(
            f"results/{system.name}_data_{n_samples}_samples_v_max_{v_max}.pdf"
            )
        plt.close()

        if z_values is not None: 
            plt.figure()
            plt.scatter(z_values, np.zeros_like(z_values) + 0.5)
            plt.yticks([])
            plt.xlabel('Value')
            plt.xlim([0, v_max])
            plt.title('Z Values Clustering')
            plt.savefig(f'results/{system.name}_data_{n_samples}_samples'
                        f'_v_max_{v_max}_z_values.pdf')
            plt.close()

    return np.column_stack((x_train, y_train))


def generate_CM_data(system, n_samples=None, overwrite=False, n_nodes=32, plot=True, Q_func=None):
    domain = system.domain
    d = len(domain)

    X_MAX = 1e+6
    eps = 1e-7
    T = 100

    def augmented_dynamics(t, z):
        x = z[:d]
        Phi_flat = z[d:d + d * d].reshape((d, d))
        integral = z[d + d * d:].reshape((d, d))  

        # print("x: ", x)
        # print("Phi_flat: ", Phi_flat)
        # print("integral: ", integral)

        f_val = system.f_numpy(*x)
        A = system.compute_linearization(point=x)
        Phi = Phi_flat

        # print("f_val: ", f_val.shape)
        # print("A: ", A)
        # print("Phi: ", Phi)

        Phi_dot = A @ Phi
        if Q_func is not None:  
            integral_dot = Phi.T @ Q_func(x) @ Phi
        else:
            integral_dot = Phi.T @ Phi  

        return np.concatenate([f_val.flatten(), Phi_dot.flatten(), 
                               integral_dot.flatten()])  

    def solve_ode(x0):
        Phi0 = np.eye(d).flatten()
        integral0 = np.zeros((d, d)).flatten()
        z0 = np.concatenate([x0, Phi0, integral0])

        # terminate if the fundamental matrix solution converged
        def termination_criterion(t, z):
            Phi_flat = z[d:d + d * d]
            norm = np.linalg.norm(Phi_flat)
            # print(f"Termination check at time {t}: norm = {norm}")
            return norm - eps

        termination_criterion.terminal = True
        termination_criterion.direction = -1

        sol = solve_ivp(augmented_dynamics, [0, T], z0, 
                        events=termination_criterion, rtol=1e-6, atol=1e-9)
        return sol.y[:, -1]  

    def generate_train_data(x):
        result = solve_ode(x)
        x_data = x
        integral_matrix = result[-d * d:].reshape((d, d))  # Only the last dxd integral value
        y_data = integral_matrix[np.triu_indices(d)]  # Extract upper triangular elements
        return x_data, y_data

    # # Integrate a single trajectory for testing
    # # x0 = np.full(d, -0.3)
    # x0 = np.array([1.0, -1.0])
    # print(f"Integrating a single trajectory starting from {x0}:")
    # single_trajectory_result = solve_ode(x0)
    # print("Single trajectory result:", single_trajectory_result)

    if not os.path.exists('results'):
        os.makedirs('results')
    t_filename = f'results/{system.name}_contraction_metric_data_{n_samples}_samples.npy'

    print('_' * 50)
    print("Generating training data for neural contraction metric from numerical integration:")

    if os.path.exists(t_filename) and not overwrite:
        print("Data exists. Loading data...")
        contraction_data = np.load(t_filename)
    else:
        print("Generating new data...")
        x_train = np.array([np.random.uniform(dim[0], dim[1], n_samples) 
                            for dim in domain]).T
        results = Parallel(n_jobs=n_nodes)(delayed(generate_train_data)(x) 
                                           for x in tqdm(x_train))
        x_data = np.array([res[0] for res in results])
        # print("x_data: ", x_data.shape)
        y_data = np.array([res[1] for res in results])
        # print("y_data: ", y_data.shape)
        contraction_data = np.hstack((x_data, y_data))
        np.save(t_filename, contraction_data)

    return contraction_data

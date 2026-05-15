# Verifiable Error Bounds for PINN Solutions

This directory contains small pendulum examples for computing PINN/ELM
approximations of Lyapunov and Hamilton-Jacobi-Bellman solutions with
[LyZNet](https://git.uwaterloo.ca/hybrid-systems-lab/lyznet), then verifying
error bounds with
[alpha-beta-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN).

## Requirements

Install both dependencies before running these examples:

- [LyZNet](https://git.uwaterloo.ca/hybrid-systems-lab/lyznet), following the
  installation instructions in the LyZNet repository.
- [alpha-beta-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN),
  with its Python package/import path available as `abcrown`.

The scripts assume the required packages can be imported from the active Python
environment.

## Examples

Train the Lyapunov ELM model:

```bash
python3 lyap/compute_pendulum_lyap.py
```

Verify the Lyapunov residual and Hessian error:

```bash
python3 lyap/verify_pendulum_lyap_hessian_error_mixed.py
```

Train the HJB ELM policy-iteration model:

```bash
python3 hjb/compute_pendulum_elm_pi.py
```

Verify the HJB residual and Hessian error:

```bash
python3 hjb/verify_pendulum_hjb_hessian_error_mixed.py
```

Trained `.npz` files are saved under the corresponding `results/` directory and
the verification scripts load from those paths.

## References

These examples are related to:

Jun Liu, "Verifiable Error Bounds for Physics-Informed Neural Network Solutions
of Lyapunov and Hamilton-Jacobi-Bellman Equations," submitted to IEEE Control
Systems Letters, 2026.

Ruikun Zhou, Maxwell Fitzsimmons, Yiming Meng, and Jun Liu,
"Physics-Informed Extreme Learning Machine Lyapunov Functions," IEEE Control
Systems Letters, 2024.

Yiming Meng, Ruikun Zhou, Amartya Mukherjee, Maxwell Fitzsimmons, Christopher
Song, and Jun Liu, "Physics-Informed Neural Network Policy Iteration:
Algorithms, Convergence, and Verification," Proceedings of the 41st
International Conference on Machine Learning, 2024.

```bibtex
@article{liu2026verifiable,
  title = {Verifiable Error Bounds for Physics-Informed Neural Network Solutions of Lyapunov and Hamilton-Jacobi-Bellman Equations},
  author = {Jun Liu},
  journal = {IEEE Control Systems Letters},
  year = {2026},
}

@article{zhou2024physics,
  title = {Physics-Informed Extreme Learning Machine Lyapunov Functions},
  author = {Zhou, Ruikun and Fitzsimmons, Maxwell and Meng, Yiming and Liu, Jun},
  journal = {IEEE Control Systems Letters},
  volume = {8},
  pages = {1763--1768},
  year = {2024},
  doi = {10.1109/LCSYS.2024.3416407},
}

@inproceedings{meng2024physics,
  title = {Physics-Informed Neural Network Policy Iteration: Algorithms, Convergence, and Verification},
  author = {Meng, Yiming and Zhou, Ruikun and Mukherjee, Amartya and Fitzsimmons, Maxwell and Song, Christopher and Liu, Jun},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  pages = {35378--35403},
  year = {2024},
  volume = {235},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v235/meng24b.html},
}
```

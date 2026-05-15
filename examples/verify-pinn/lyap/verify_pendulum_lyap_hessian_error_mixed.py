from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import time

from abcrown import ABCrownSolver, ConfigBuilder, VerificationSpec, input_vars, output_vars


class VNet(nn.Module):
    def __init__(self, npz_path: str):
        super().__init__()
        data = np.load(npz_path, allow_pickle=True)
        W_np = data["W"].astype(np.float32)
        b_np = data["b"].astype(np.float32)
        beta_np = data["beta"].astype(np.float32)
        data.close()

        H = W_np.shape[0]
        assert W_np.shape[1] == 2

        self.hidden = nn.Linear(2, H, bias=True)
        self.out = nn.Linear(H, 1, bias=False)

        with torch.no_grad():
            self.hidden.weight.copy_(torch.tensor(W_np))
            self.hidden.bias.copy_(torch.tensor(b_np).view(-1))
            self.out.weight.copy_(torch.tensor(beta_np).view(1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.hidden(x)
        a = torch.tanh(z)
        return self.out(a)  # (B,1)


class PendulumLinearControlF(nn.Module):
    """
    f(x) = [x2, sin(x1) - x2 - (k0*x1 + k1*x2)]
    """
    def __init__(self):
        super().__init__()
        k = torch.tensor([4.4142, 2.3163], dtype=torch.float32)
        self.register_buffer("k", k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[:, 0:1]
        x2 = x[:, 1:2]
        f1 = x2
        f2 = torch.sin(x1) - x2 - (self.k[0] * x1 + self.k[1] * x2)
        return torch.cat([f1, f2], dim=1)  # (B,2)


class LyapunovResidualNetBias(nn.Module):
    """
    Output r(x) = (∇V(x) - ∇V(0)) · f(x) + ||x||^2
    """
    def __init__(self, V: VNet, f_module: PendulumLinearControlF):
        super().__init__()
        self.V = V
        self.f = f_module

        with torch.no_grad():
            b0 = self.V.hidden.bias.view(1, -1)
            a0 = torch.tanh(b0)
            d1_0 = 1.0 - a0 * a0

            W = self.V.hidden.weight
            beta = self.V.out.weight.view(-1)
            s1_0 = d1_0 * beta
            gradV0 = s1_0.matmul(W)

        self.register_buffer("gradV0", gradV0)  # (1,2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.V.hidden(x)                 # (B,H)
        a = torch.tanh(z)                    # (B,H)

        W = self.V.hidden.weight             # (H,2)
        beta = self.V.out.weight.view(-1)    # (H,)

        s1 = (1.0 - a * a) * beta            # (B,H)
        gradV = s1.matmul(W)                 # (B,2)
        g = gradV - self.gradV0              # (B,2)

        fx = self.f(x)                       # (B,2)
        dVdt = (g * fx).sum(dim=1, keepdim=True)  # (B,1)
        x_cost = (x * x).sum(dim=1, keepdim=True)  # (B,1)

        return dVdt + x_cost                 # (B,1)


class ResidualHessFrobSqNet(nn.Module):
    """
    Output: ||∇^2 r(x)||_F^2 where
      r(x) = (∇V(x) - ∇V(0)) · f(x) + ||x||^2.
    Uses only elementary ops (no einsum/bmm/abs/etc).
    """
    def __init__(self, V: VNet, f_module: PendulumLinearControlF):
        super().__init__()
        self.V = V
        self.f = f_module

        with torch.no_grad():
            b0 = self.V.hidden.bias.view(1, -1)
            a0 = torch.tanh(b0)
            d1_0 = 1.0 - a0 * a0

            W = self.V.hidden.weight
            w1 = W[:, 0]
            w2 = W[:, 1]
            beta = self.V.out.weight.view(-1)

            s1_0 = d1_0 * beta
            gradV0_1 = (s1_0 * w1).sum(dim=1, keepdim=True)
            gradV0_2 = (s1_0 * w2).sum(dim=1, keepdim=True)
            gradV0 = torch.cat([gradV0_1, gradV0_2], dim=1)

        self.register_buffer("gradV0", gradV0)  # (1,2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[:, 0:1]
        x2 = x[:, 1:2]

        z = self.V.hidden(x)                 # (B,H)
        a = torch.tanh(z)                    # (B,H)
        d1 = 1.0 - a * a
        d2 = -2.0 * a * d1
        d3 = -2.0 * d1 * (1.0 - 3.0 * a * a)

        W = self.V.hidden.weight
        w1 = W[:, 0]
        w2 = W[:, 1]
        beta = self.V.out.weight.view(-1)

        s1 = d1 * beta
        s2 = d2 * beta
        s3 = d3 * beta

        gradV1 = (s1 * w1).sum(dim=1, keepdim=True) - self.gradV0[:, 0:1]
        gradV2 = (s1 * w2).sum(dim=1, keepdim=True) - self.gradV0[:, 1:2]

        H11 = (s2 * (w1 * w1)).sum(dim=1, keepdim=True)
        H12 = (s2 * (w1 * w2)).sum(dim=1, keepdim=True)
        H22 = (s2 * (w2 * w2)).sum(dim=1, keepdim=True)

        T111 = (s3 * (w1 * w1 * w1)).sum(dim=1, keepdim=True)
        T112 = (s3 * (w1 * w1 * w2)).sum(dim=1, keepdim=True)
        T122 = (s3 * (w1 * w2 * w2)).sum(dim=1, keepdim=True)
        T222 = (s3 * (w2 * w2 * w2)).sum(dim=1, keepdim=True)

        k0 = self.f.k[0]
        k1 = self.f.k[1]

        f1 = x2
        f2 = torch.sin(x1) - x2 - (k0 * x1 + k1 * x2)

        J21 = torch.cos(x1) - k0
        J22 = (-1.0 - k1)

        A00 = T111 * f1 + T112 * f2
        A01 = T112 * f1 + T122 * f2
        A11 = T122 * f1 + T222 * f2

        HJ00 = H12 * J21
        HJ01 = H11 + H12 * J22
        HJ10 = H22 * J21
        HJ11 = H12 + H22 * J22

        B00 = (-torch.sin(x1)) * gradV2

        Hr00 = A00 + 2.0 * HJ00 + B00 + 2.0
        Hr01 = A01 + (HJ01 + HJ10)
        Hr11 = A11 + 2.0 * HJ11 + 2.0

        frob_sq = Hr00 * Hr00 + 2.0 * Hr01 * Hr01 + Hr11 * Hr11
        return frob_sq


class HybridLyapunovModel(nn.Module):
    """
    Output y = [r(x), ||x||^2, ||∇^2 r(x)||_F^2]
    """
    def __init__(self, npz_path: str):
        super().__init__()
        self.V = VNet(npz_path)
        self.f = PendulumLinearControlF()
        self.r = LyapunovResidualNetBias(self.V, self.f)
        self.frob = ResidualHessFrobSqNet(self.V, self.f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.r(x)                                   # (B,1)
        x_sq = (x * x).sum(dim=1, keepdim=True)         # (B,1)
        frob_sq = self.frob(x)                          # (B,1)
        return torch.cat([r, x_sq, frob_sq], dim=1)    # (B,3)


def pick_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")

    n = torch.cuda.device_count()
    best = 0
    best_free = -1
    for i in range(n):
        try:
            free, _total = torch.cuda.mem_get_info(i)
            if free > best_free:
                best_free = free
                best = i
        except Exception:
            pass

    torch.cuda.set_device(best)
    return torch.device(f"cuda:{best}")


def solve_spec(model: nn.Module, spec: VerificationSpec):
    cfg = ConfigBuilder.from_defaults()
    cfg = cfg.set(model__with_jacobian=False)
    cfg = cfg.set(bab__timeout=86400)

    solver = ABCrownSolver(spec, model, config=cfg)

    t0 = time.time()
    result = solver.solve()
    t1 = time.time()

    elapsed = t1 - t0
    return result.status, result.success, elapsed


def main() -> None:
    device = pick_device()
    print("device used:", device)

    m = 400
    N = 900
    THIS_DIR = Path(__file__).resolve().parent
    npz_path = str(
        THIS_DIR / f"results/pendulum_linear_control_numpy_elm_m={m}_loss_mode=Lyapunov_N={N}.npz"
    )

    domain = [[-1.0, 1.0]] * 2

    # ===== user parameters =====
    eps_res = 3.3e-5
    rho = 0.1
    # ===========================

    model = HybridLyapunovModel(npz_path=npz_path).to(device).eval()

    x = input_vars(2)
    y = output_vars(3)  # y[0]=r, y[1]=||x||^2, y[2]=||Hess r||_F^2

    input_constraint = (x >= [domain[0][0], domain[1][0]]) & (x <= [domain[0][1], domain[1][1]])

    rho2 = float(rho * rho)

    # 1) Inner region: ||x|| <= rho
    #    Verify: ||Hess r||_F <= 2 eps_res
    inner_output_constraint = (y[1] > rho2) | (y[2] < float((2.0 * eps_res) ** 2))

    inner_spec = VerificationSpec.build_spec(
        input_vars=x,
        output_vars=y,
        input_constraint=input_constraint,
        output_constraint=inner_output_constraint,
    )

    # 2) Outer region: ||x|| >= rho
    #    Verify: |r(x)| <= eps_res * ||x||^2
    outer_output_constraint = (y[1] < rho2) | ((y[0] < eps_res * y[1]) & (-y[0] < eps_res * y[1]))

    outer_spec = VerificationSpec.build_spec(
        input_vars=x,
        output_vars=y,
        input_constraint=input_constraint,
        output_constraint=outer_output_constraint,
    )

    print(f"\n[INNER] Verifying Hessian Frobenius bound on ||x||<={rho} ...")
    inner_status, inner_success, inner_time = solve_spec(model, inner_spec)

    print(f"\n[OUTER] Verifying |r| <= eps_res*||x||^2 on ||x||>={rho} ...")
    outer_status, outer_success, outer_time = solve_spec(model, outer_spec)

    print("\n========== SUMMARY ==========")
    print(f"PARAMS: rho={rho}, eps_res={eps_res}")
    print(f"INNER (||x||<={rho}): status={inner_status}, success={inner_success}, time={inner_time:.2f}s")
    print(f"OUTER (||x||>={rho}): status={outer_status}, success={outer_success}, time={outer_time:.2f}s")
    print(f"TOTAL verification time: {inner_time + outer_time:.2f}s")
    print("================================")


if __name__ == "__main__":
    main()

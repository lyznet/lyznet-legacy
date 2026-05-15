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


class PendulumF(nn.Module):
    """
    x1dot = x2
    x2dot = 19.6*sin(x1) - 4.0*x2 + 40.0*u
    """
    def forward(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        x1 = x[:, 0:1]
        x2 = x[:, 1:2]
        f1 = x2
        f2 = 19.6 * torch.sin(x1) - 4.0 * x2 + 40.0 * u
        return torch.cat([f1, f2], dim=1)  # (B,2)


class HJBResidualNetBias(nn.Module):
    """
    HJB residual with bias-corrected gradient g(x)=∇V(x)-∇V(0).

    u*(x) = -(40*g2)/(2R)

    r(x) = g·(f(x,u*)) + ||x||^2 + R (u*)^2
    """
    def __init__(self, V: VNet, f_module: nn.Module, R: float = 2.0):
        super().__init__()
        self.V = V
        self.f_module = f_module
        self.register_buffer("R", torch.tensor(float(R), dtype=torch.float32))

        # precompute gradV(0)
        with torch.no_grad():
            b0 = self.V.hidden.bias.view(1, -1)          # (1,H)
            a0 = torch.tanh(b0)                          # (1,H)
            d1_0 = 1.0 - a0 * a0                         # tanh'(b) (1,H)

            W = self.V.hidden.weight                     # (H,2)
            beta = self.V.out.weight.view(-1)            # (H,)
            s1_0 = d1_0 * beta                           # (1,H)
            gradV0 = s1_0.matmul(W)                      # (1,2)

        self.register_buffer("gradV0", gradV0)           # (1,2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.V.hidden(x)                 # (B,H)
        a = torch.tanh(z)                    # (B,H)

        W = self.V.hidden.weight             # (H,2)
        beta = self.V.out.weight.view(-1)    # (H,)

        s1 = (1.0 - a * a) * beta            # (B,H)
        gradV = s1.matmul(W)                 # (B,2)
        g = gradV - self.gradV0              # (B,2)

        g2 = g[:, 1:2]                       # (B,1)

        u_star = -(40.0 * g2) / (2.0 * self.R)           # (B,1)

        fxu = self.f_module(x, u_star)                   # (B,2)
        dVdt = (g * fxu).sum(dim=1, keepdim=True)        # (B,1)

        x_cost = (x * x).sum(dim=1, keepdim=True)        # (B,1)
        u_cost = self.R * (u_star * u_star)              # (B,1)

        return dVdt + x_cost + u_cost                    # (B,1)


class HJBResidualHessFrobSqNet(nn.Module):
    """
    Output: ||∇^2 r(x)||_F^2 for bias-corrected HJB residual.

    Using the simplified form (after substituting u*):
      r(x) = x2*g1 + s(x)*g2 + c*g2^2 + (x1^2 + x2^2),
      s(x)=19.6*sin(x1) - 4*x2,
      c = -400/R,
      g=∇V-∇V(0).

    Hessian is computed analytically using tanh derivatives.
    """
    def __init__(self, V: VNet, R: float = 2.0):
        super().__init__()
        self.V = V
        self.register_buffer("R", torch.tensor(float(R), dtype=torch.float32))
        self.register_buffer("c_quad", torch.tensor(float(-400.0 / R), dtype=torch.float32))

        # gradV(0)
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

        # V derivatives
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

        # g = ∇V - ∇V(0)
        g1 = (s1 * w1).sum(dim=1, keepdim=True) - self.gradV0[:, 0:1]
        g2 = (s1 * w2).sum(dim=1, keepdim=True) - self.gradV0[:, 1:2]

        # HessV entries
        H11 = (s2 * (w1 * w1)).sum(dim=1, keepdim=True)
        H12 = (s2 * (w1 * w2)).sum(dim=1, keepdim=True)
        H22 = (s2 * (w2 * w2)).sum(dim=1, keepdim=True)

        # third derivative components
        T111 = (s3 * (w1 * w1 * w1)).sum(dim=1, keepdim=True)
        T112 = (s3 * (w1 * w1 * w2)).sum(dim=1, keepdim=True)  # = g1_12 = g2_11
        T122 = (s3 * (w1 * w2 * w2)).sum(dim=1, keepdim=True)  # = g1_22 = g2_12
        T222 = (s3 * (w2 * w2 * w2)).sum(dim=1, keepdim=True)

        # s(x)=19.6 sin(x1) - 4 x2
        s = 19.6 * torch.sin(x1) - 4.0 * x2
        s1p = 19.6 * torch.cos(x1)
        s2p = -4.0 * torch.ones_like(x2)
        s11 = -19.6 * torch.sin(x1)

        c = self.c_quad

        # Hessian of r = x2*g1 + s*g2 + c*g2^2 + x1^2 + x2^2

        # A = x2*g1
        A11 = x2 * T111
        A12 = H11 + x2 * T112
        A22 = 2.0 * H12 + x2 * T122

        # B = s*g2
        B11 = s11 * g2 + 2.0 * s1p * H12 + s * T112
        B12 = s1p * H22 + s2p * H12 + s * T122
        B22 = 2.0 * s2p * H22 + s * T222

        # C = c*g2^2
        C11 = 2.0 * c * (H12 * H12 + g2 * T112)
        C12 = 2.0 * c * (H12 * H22 + g2 * T122)
        C22 = 2.0 * c * (H22 * H22 + g2 * T222)

        # D = x1^2 + x2^2
        Hr11 = A11 + B11 + C11 + 2.0
        Hr12 = A12 + B12 + C12
        Hr22 = A22 + B22 + C22 + 2.0

        frob_sq = Hr11 * Hr11 + 2.0 * Hr12 * Hr12 + Hr22 * Hr22
        return frob_sq  # (B,1)


class HybridModel(nn.Module):
    """
    Output y = [r(x), ||x||^2, ||∇^2 r(x)||_F^2]
    """
    def __init__(self, npz_path: str, R: float = 2.0):
        super().__init__()
        self.V = VNet(npz_path)
        self.f = PendulumF()
        self.r = HJBResidualNetBias(self.V, self.f, R=R)
        self.frob = HJBResidualHessFrobSqNet(self.V, R=R)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.r(x)                                   # (B,1)
        x_sq = (x * x).sum(dim=1, keepdim=True)         # (B,1)
        frob_sq = self.frob(x)                          # (B,1)
        return torch.cat([r, x_sq, frob_sq], dim=1)      # (B,3)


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


def solve_spec(model: nn.Module, spec: VerificationSpec) -> None:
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
    model_path = f"pendulum_elm_pi_m={m}_N={N}"
    npz_path = str(THIS_DIR / "results" / f"{model_path}.npz")

    domain = [[-1.0, 1.0]] * 2
    R = 2.0

    # ===== user parameters =====
    eps = 2.2e-4
    rho = 0.1  # in (0,1)
    # ===========================

    model = HybridModel(npz_path=npz_path, R=R).to(device).eval()

    x = input_vars(2)
    y = output_vars(3)  # y[0]=r, y[1]=||x||^2, y[2]=||Hess r||_F^2

    input_constraint = (x >= [domain[0][0], domain[1][0]]) & (x <= [domain[0][1], domain[1][1]])

    rho2 = float(rho * rho)

    # ---------------------------
    # 1) Inner region: ||x|| <= rho  (implemented as ||x||^2 <= rho^2)
    #    Verify: ||Hess r||_F <= 2 eps  <=>  ||Hess r||_F^2 <= (2 eps)^2
    # ---------------------------
    inner_output_constraint = (y[1] > rho2) | (y[2] < float((2.0 * eps) ** 2))

    inner_spec = VerificationSpec.build_spec(
        input_vars=x,
        output_vars=y,
        input_constraint=input_constraint,
        output_constraint=inner_output_constraint,
    )

    # ---------------------------
    # 2) Outer region: ||x|| > rho  (implemented as ||x||^2 >= rho^2)
    #    Verify: |r(x)| <= eps * ||x||^2
    #    i.e. r <= eps*x_sq and -r <= eps*x_sq
    # ---------------------------
    outer_output_constraint = (y[1] < rho2) | (y[0] < eps * y[1]) & (-y[0] < eps * y[1])

    outer_spec = VerificationSpec.build_spec(
        input_vars=x,
        output_vars=y,
        input_constraint=input_constraint,
        output_constraint=outer_output_constraint,
    )

    print(f"\n[INNER] Verifying Hessian Frobenius bound on ||x||<={rho} ...")
    inner_status, inner_success, inner_time = solve_spec(model, inner_spec)

    print(f"\n[OUTER] Verifying |r| <= eps*||x||^2 on ||x||>={rho} ...")
    outer_status, outer_success, outer_time = solve_spec(model, outer_spec)

    print("\n========== SUMMARY ==========")
    print(f"PARAMS: rho={rho}, epsilon={eps}")
    print(f"INNER (||x||<={rho}): status={inner_status}, success={inner_success}, time={inner_time:.2f}s")
    print(f"OUTER ||x||>={rho}: status={outer_status}, success={outer_success}, time={outer_time:.2f}s")
    print(f"TOTAL verification time: {inner_time + outer_time:.2f}s")
    print("================================")

if __name__ == "__main__":
    main()

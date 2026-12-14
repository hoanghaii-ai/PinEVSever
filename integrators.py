"""Các bộ giải hệ bài toán giá trị ban đầu (IVP) bám sát mục 7.6:

- RK4 dạng vector (7.81): chính xác bậc 4 cho hệ không cứng (non-stiff).
- Hình thang ẩn + Newton–Jacobian (7.80): ổn định A-stable cho hệ cứng (stiff) như mạng nhiệt CPU–tản nhiệt
  hoặc phản ứng tỏa nhiệt dây chuyền (Thermal Runaway) ở bước thời gian lớn.
- Velocity Verlet (7.88)-(7.89): bộ giải symplectic bảo toàn năng lượng cho cơ hệ bảo toàn m y'' = F(y).
"""
from __future__ import annotations

import numpy as np


def _validate_horizon(t0: float, t_end: float, k: float) -> int:
    if k <= 0:
        raise ValueError(f"Bước thời gian k phải > 0, nhận {k}.")
    if t_end < t0:
        raise ValueError(f"Thời gian kết thúc t_end ({t_end}) phải >= t0 ({t0}).")
    return int(round((t_end - t0) / k))


# ----------------------------------------------------------------------------
# 7.6.2  Runge–Kutta bậc 4 dạng vector (7.81)
# ----------------------------------------------------------------------------
def rk4_step(f, t, y, k):
    """Một bước RK4 cho hệ y' = f(t, y)."""
    y = np.asarray(y, dtype=float)
    k1 = k * np.asarray(f(t, y), dtype=float)
    k2 = k * np.asarray(f(t + k / 2, y + k1 / 2), dtype=float)
    k3 = k * np.asarray(f(t + k / 2, y + k2 / 2), dtype=float)
    k4 = k * np.asarray(f(t + k, y + k3), dtype=float)
    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6


def integrate_rk4(f, y0, t0, t_end, k):
    """Chạy RK4 từ t0 đến t_end với bước k. Trả về (t, Y) có shape (n_steps+1, n)."""
    y = np.atleast_1d(np.asarray(y0, dtype=float))
    n_steps = _validate_horizon(t0, t_end, k)
    t = t0 + k * np.arange(n_steps + 1)
    Y = np.empty((n_steps + 1, y.size))
    Y[0] = y
    for j in range(n_steps):
        y = rk4_step(f, t[j], y, k)
        Y[j + 1] = y
    return t, Y


# ----------------------------------------------------------------------------
# 7.6.2  Phương pháp Hình thang ẩn (7.80) giải hệ phi tuyến bằng Newton–Jacobian
# ----------------------------------------------------------------------------
def numerical_jacobian(f, t, y, f0=None, eps=1e-7):
    """Tính ma trận Jacobian ∂f/∂y bằng sai phân tiến ổn định tỷ lệ theo từng thành phần."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    n = y.size
    if f0 is None:
        f0 = np.atleast_1d(np.asarray(f(t, y), dtype=float))
    J = np.empty((n, n), dtype=float)
    for col in range(n):
        h = eps * max(1.0, abs(y[col]))
        y_pert = y.copy()
        y_pert[col] += h
        f_pert = np.atleast_1d(np.asarray(f(t, y_pert), dtype=float))
        J[:, col] = (f_pert - f0) / h
    return J


def trapezoidal_step(f, t, y, k, jac=None, tol=1e-9, max_iter=25, f_curr=None):
    """Một bước Hình thang ẩn (7.80):

        y_{j+1} = y_j + (k / 2) * [f(t_j, y_j) + f(t_{j+1}, y_{j+1})]

    Giải hệ phi tuyến g(z) = z - y_j - (k/2)*(f_j + f(t_{j+1}, z)) = 0
    bằng phương pháp Newton (mục 3.10 / 7.6.2) dùng Jacobian giải tích hoặc số.
    """
    y = np.atleast_1d(np.asarray(y, dtype=float))
    n = y.size
    t_next = t + k
    f_j = np.atleast_1d(np.asarray(f(t, y) if f_curr is None else f_curr, dtype=float))

    # Dự đoán khởi đầu: ưu tiên bước Euler, hạ nhẹ nếu vế phải quá dốc để Newton hội tụ êm
    z = y + k * f_j
    if not np.all(np.isfinite(z)):
        z = y.copy()

    ident = np.eye(n)
    f_next = np.atleast_1d(np.asarray(f(t_next, z), dtype=float))
    if not np.all(np.isfinite(f_next)):
        z = y.copy()
        f_next = f_j.copy()

    for _ in range(max_iter):
        g = z - y - 0.5 * k * (f_j + f_next)
        if np.linalg.norm(g, ord=np.inf) <= tol * (1.0 + np.linalg.norm(z, ord=np.inf)):
            return z, f_next

        J_f = jac(t_next, z) if jac is not None else numerical_jacobian(f, t_next, z, f0=f_next)
        J_g = ident - 0.5 * k * J_f
        try:
            delta = np.linalg.solve(J_g, -g)
        except np.linalg.LinAlgError:
            delta, *_ = np.linalg.lstsq(J_g, -g, rcond=None)

        # Tìm kiếm đường lùi đơn giản (backtracking) đảm bảo chuẩn phần dư giảm
        step_scale = 1.0
        g_norm = np.linalg.norm(g)
        for _ in range(6):
            z_cand = z + step_scale * delta
            if np.all(np.isfinite(z_cand)):
                f_cand = np.atleast_1d(np.asarray(f(t_next, z_cand), dtype=float))
                if np.all(np.isfinite(f_cand)):
                    g_cand = z_cand - y - 0.5 * k * (f_j + f_cand)
                    if np.linalg.norm(g_cand) <= g_norm or step_scale < 0.1:
                        z = z_cand
                        f_next = f_cand
                        break
            step_scale *= 0.5
        else:
            z = z + step_scale * delta
            f_next = np.atleast_1d(np.asarray(f(t_next, z), dtype=float))

        if np.linalg.norm(step_scale * delta, ord=np.inf) <= tol * (1.0 + np.linalg.norm(z, ord=np.inf)):
            return z, f_next

    return z, f_next


def integrate_trapezoidal(f, y0, t0, t_end, k, jac=None, tol=1e-9, max_iter=25):
    """Chạy phương pháp Hình thang ẩn từ t0 đến t_end với bước k. Trả về (t, Y)."""
    y = np.atleast_1d(np.asarray(y0, dtype=float))
    n_steps = _validate_horizon(t0, t_end, k)
    t = t0 + k * np.arange(n_steps + 1)
    Y = np.empty((n_steps + 1, y.size))
    Y[0] = y
    f_curr = np.atleast_1d(np.asarray(f(t[0], y), dtype=float))
    for j in range(n_steps):
        y, f_curr = trapezoidal_step(f, t[j], y, k, jac=jac, tol=tol, max_iter=max_iter, f_curr=f_curr)
        Y[j + 1] = y
    return t, Y


# ----------------------------------------------------------------------------
# 7.6.3  Velocity Verlet cho m y'' = F(y)
# ----------------------------------------------------------------------------
def velocity_verlet_step(force, y, v, k, m=1.0, F_y=None):
    """Một bước Velocity Verlet (1 lần tính lực/bước)."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    v = np.atleast_1d(np.asarray(v, dtype=float))
    if F_y is None:
        F_y = np.atleast_1d(np.asarray(force(y), dtype=float))
    y_new = y + k * v + (k**2 / (2.0 * m)) * F_y
    F_new = np.atleast_1d(np.asarray(force(y_new), dtype=float))
    v_new = v + (k / (2.0 * m)) * (F_y + F_new)
    return y_new, v_new, F_new


def integrate_verlet(force, y0, v0, t0, t_end, k, m=1.0):
    """Chạy Velocity Verlet từ t0 đến t_end. Trả về (t, Y, V)."""
    y = np.atleast_1d(np.asarray(y0, dtype=float))
    v = np.atleast_1d(np.asarray(v0, dtype=float))
    n_steps = _validate_horizon(t0, t_end, k)
    t = t0 + k * np.arange(n_steps + 1)
    Y = np.empty((n_steps + 1, y.size))
    V = np.empty((n_steps + 1, v.size))
    Y[0], V[0] = y, v
    F = np.atleast_1d(np.asarray(force(y), dtype=float))
    for j in range(n_steps):
        y, v, F = velocity_verlet_step(force, y, v, k, m=m, F_y=F)
        Y[j + 1], V[j + 1] = y, v
    return t, Y, V

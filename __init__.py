"""Thư viện giải hệ IVP nâng cao cho bài toán Quản lý nhiệt pin xe điện & làm mát server.

Kế thừa form của ttkh-ivps-code (mục 7.6) và mở rộng thêm bộ giải ẩn Hình thang + Newton–Jacobian (7.80).
"""
from .integrators import (
    rk4_step,
    integrate_rk4,
    numerical_jacobian,
    trapezoidal_step,
    integrate_trapezoidal,
    velocity_verlet_step,
    integrate_verlet,
)
from . import models
from . import planner

__all__ = [
    "rk4_step",
    "integrate_rk4",
    "numerical_jacobian",
    "trapezoidal_step",
    "integrate_trapezoidal",
    "velocity_verlet_step",
    "integrate_verlet",
    "models",
    "planner",
]

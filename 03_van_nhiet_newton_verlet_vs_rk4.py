"""Ví dụ 3: Van giảm áp nhiệt hệ thống làm mát — Định luật II Newton & Verlet vs RK4 vs Hình thang.

Áp dụng mục 7.6.1.2 (hạ bậc m x'' = F(t, x, x')) và mục 7.6.3 (Velocity Verlet bảo toàn năng lượng):
- Khi van ở chế độ dao động tự do không ma sát (c = 0): hệ là bảo toàn Hamilton.
  Chạy 500 s với bước k = 0.04 s: RK4 bị tắt dần nhân tạo làm mất năng lượng,
  trong khi Velocity Verlet (chỉ 1 lần tính lực/bước) giữ dao động ổn định quanh H0.
- Khi bật giảm chấn dầu (c > 0) dưới xung áp nhiệt F_th(t): dùng RK4 / Hình thang ẩn
  vì lực phụ thuộc vận tốc & thời gian.
"""
import numpy as np
from _common import plt, save
from ivp import integrate_rk4, integrate_trapezoidal, integrate_verlet
from ivp.models import make_thermal_valve_force, make_thermal_valve_rhs, thermal_valve_energy


def main():
    mass, k1, k3 = 0.5, 40.0, 120.0
    x0, v0 = 0.18, 0.0
    t_end, k = 500.0, 0.04

    force = make_thermal_valve_force(k_linear=k1, k_cubic=k3)
    rhs_undamped = make_thermal_valve_rhs(mass=mass, k_linear=k1, k_cubic=k3, damping=0.0)

    t_rk, y_rk = integrate_rk4(rhs_undamped, np.array([x0, v0]), 0.0, t_end, k)
    t_vv, x_vv, v_vv = integrate_verlet(force, [x0], [v0], 0.0, t_end, k, m=mass)
    t_tr, y_tr = integrate_trapezoidal(rhs_undamped, np.array([x0, v0]), 0.0, t_end, k)

    h0 = thermal_valve_energy(x0, v0, mass=mass, k_linear=k1, k_cubic=k3)
    h_rk = thermal_valve_energy(y_rk[:, 0], y_rk[:, 1], mass=mass, k_linear=k1, k_cubic=k3)
    h_vv = thermal_valve_energy(x_vv[:, 0], v_vv[:, 0], mass=mass, k_linear=k1, k_cubic=k3)
    h_tr = thermal_valve_energy(y_tr[:, 0], y_tr[:, 1], mass=mass, k_linear=k1, k_cubic=k3)

    # Kịch bản thực tế có giảm chấn nhớt + xung áp suất làm mát
    rhs_damped = make_thermal_valve_rhs(
        mass=mass,
        k_linear=k1,
        k_cubic=k3,
        damping=1.4,
        pressure_force_fn=lambda t: 6.0 * np.exp(-((t - 1.5) ** 2) / 0.2),
    )
    t_d, y_d = integrate_trapezoidal(rhs_damped, np.array([0.0, 0.0]), 0.0, 6.0, 0.02)

    print("[Van giảm áp làm mát m x'' = F(t, x, x'), k = 0.04 s, T = 500 s]")
    print(f"  Cơ năng lý thuyết H0 = {h0:.5f} J")
    print(f"  RK4               H: {h_rk[0]:.5f} -> {h_rk[-1]:.5f} J (lệch {100*(h_rk[-1]/h0-1):+.2f}%)")
    print(f"  Velocity Verlet   H trong [{h_vv.min():.5f}; {h_vv.max():.5f}] J (không trôi)")
    print(f"  Hình thang ẩn     H trong [{h_tr.min():.5f}; {h_tr.max():.5f}] J")
    print(f"  Đáp ứng có giảm chấn dưới xung áp suất: độ mở cực đại = {y_d[:, 0].max()*100:.2f} cm")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
    tail = slice(-int(8.0 / k), None)
    axes[0].plot(t_rk[tail], y_rk[tail, 0], "--", label="RK4 (bị suy giảm)")
    axes[0].plot(t_vv[tail], x_vv[tail, 0], label="Velocity Verlet", alpha=0.85)
    axes[0].set_title("Dao động van gần t = 500 s (c = 0)")
    axes[0].set_xlabel("giây")
    axes[0].set_ylabel("Độ mở van x (m)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    sub = slice(None, None, 25)
    axes[1].plot(t_rk[sub], h_rk[sub], "--", label="RK4")
    axes[1].plot(t_vv[sub], h_vv[sub], label="Velocity Verlet", alpha=0.85)
    axes[1].plot(t_tr[sub], h_tr[sub], ":", label="Hình thang ẩn")
    axes[1].axhline(h0, color="k", ls=":", lw=1.2, label="H0 chính xác")
    axes[1].set_title("Bảo toàn cơ năng van nhiệt")
    axes[1].set_xlabel("giây")
    axes[1].set_ylabel("H (J)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    axes[2].plot(t_d, y_d[:, 0] * 100.0, color="tab:purple", lw=2, label="Độ mở van (cm)")
    axes[2].set_title("Đáp ứng có giảm chấn khi tăng áp nhiệt")
    axes[2].set_xlabel("giây")
    axes[2].set_ylabel("x (cm)")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)
    save(fig, "van_nhiet_verlet_vs_rk4.png")


if __name__ == "__main__":
    main()

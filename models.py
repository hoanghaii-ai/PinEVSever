"""Các mô hình IVP thực tế cho quản lý nhiệt pin xe điện, làm mát server và van nhiệt cơ khí.

Liên hệ trực tiếp với mục 7.6:
1. Pin xe điện (4 biến): Định luật tác dụng khối lượng Arrhenius cho phản ứng phân hủy SEI (7.6.1.1)
   ghép nối truyền nhiệt 2 nút lõi–vỏ và nhiệt Joule I^2 R(T).
2. Server CPU–Tản nhiệt–Chất làm mát (3 biến): Hệ IVP cứng (stiff) do nhiệt dung die silicon rất nhỏ
   (tau_die ~ 0.44 s), minh họa sự cần thiết của Hình thang ẩn + Newton–Jacobian (7.80).
3. Van giảm áp nhiệt làm mát (cấp 2 -> hạ bậc 2 biến): m x'' = F(t, x, x') (7.77)-(7.79)
   dùng cho so sánh Velocity Verlet (bảo toàn năng lượng khi không tắt dần) và RK4/Hình thang ẩn.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

R_GAS = 8.314462618  # J / (mol * K)


@dataclass(frozen=True)
class BatteryParams:
    """Thông số vật lý cho một cell/module pin Lithium-ion quy mô thực tế."""

    capacity_ah: float = 100.0
    r_int_25c_ohm: float | None = None
    c_core_j_k: float | None = None
    c_surf_j_k: float | None = None
    r_cs_k_w: float = 0.12
    g_passive_w_k: float = 0.6
    max_fan_watts: float = 20.0
    cooling_gain_w_k_per_watt: float = 0.28
    # Phản ứng tỏa nhiệt SEI (Law of Mass Action + Arrhenius)
    sei_freq_s: float = 1.0e10
    sei_ea_j_mol: float = 98_000.0
    sei_total_energy_j: float | None = None

    def resolved(self) -> "BatteryParams":
        scale = max(self.capacity_ah, 1.0) / 100.0
        return BatteryParams(
            capacity_ah=self.capacity_ah,
            r_int_25c_ohm=(
                self.r_int_25c_ohm if self.r_int_25c_ohm is not None else 0.0022 / scale
            ),
            c_core_j_k=self.c_core_j_k if self.c_core_j_k is not None else 1400.0 * scale,
            c_surf_j_k=self.c_surf_j_k if self.c_surf_j_k is not None else 450.0 * scale,
            r_cs_k_w=self.r_cs_k_w,
            g_passive_w_k=self.g_passive_w_k * (scale**0.6),
            max_fan_watts=self.max_fan_watts,
            cooling_gain_w_k_per_watt=self.cooling_gain_w_k_per_watt,
            sei_freq_s=self.sei_freq_s,
            sei_ea_j_mol=self.sei_ea_j_mol,
            sei_total_energy_j=(
                self.sei_total_energy_j if self.sei_total_energy_j is not None else 220_000.0 * scale
            ),
        )


def battery_internal_resistance(t_core_c: float, soc: float, p: BatteryParams) -> float:
    """Nội trở phụ thuộc nhiệt độ (tăng khi lạnh, giảm nhẹ khi ấm) và vùng SoC cao."""
    p = p.resolved()
    temp_clamped = float(np.clip(t_core_c, -20.0, 200.0))
    t_factor = np.exp(500.0 * (1.0 / (temp_clamped + 273.15) - 1.0 / 298.15))
    soc_factor = 1.0 + 0.25 * max(0.0, soc - 0.8) / 0.2
    return p.r_int_25c_ohm * t_factor * soc_factor


def cooling_conductance(fan_duty: float, p_fan_max_w: float, g_passive: float, gain_per_w: float) -> float:
    """Độ dẫn nhiệt ra môi trường (W/K) theo mức quạt u_fan trong [0, 1]."""
    u = float(np.clip(fan_duty, 0.0, 1.0))
    return g_passive + gain_per_w * p_fan_max_w * (u**0.75)


def make_battery_rhs(
    params: BatteryParams,
    current_fn,
    fan_duty_fn,
    ambient_fn,
):
    """Tạo vế phải f(t, y) cho hệ pin xe điện 4 biến y = [SoC, T_core, T_surf, c_SEI]."""
    p = params.resolved()

    def f(t, y):
        soc, t_core, t_surf, c_sei = y
        current_a = float(current_fn(t, y)) if callable(current_fn) else float(current_fn)
        fan_u = float(fan_duty_fn(t, y)) if callable(fan_duty_fn) else float(fan_duty_fn)
        t_amb = float(ambient_fn(t)) if callable(ambient_fn) else float(ambient_fn)

        # Ngừng nạp thêm nếu đã đầy 100%
        effective_i = current_a if (soc < 1.0 or current_a < 0.0) else 0.0
        dsoc = effective_i / (3600.0 * p.capacity_ah)

        r_int = battery_internal_resistance(t_core, soc, p)
        q_joule = (effective_i**2) * r_int

        # Định luật tác dụng khối lượng + Arrhenius cho phản ứng phân hủy SEI
        t_k = float(np.clip(t_core + 273.15, 220.0, 900.0))
        k_sei = p.sei_freq_s * np.exp(-p.sei_ea_j_mol / (R_GAS * t_k))
        d_c_sei = -k_sei * float(c_sei)
        q_exo = p.sei_total_energy_j * k_sei * max(0.0, float(c_sei))

        q_cs = (t_core - t_surf) / p.r_cs_k_w
        g_cool = cooling_conductance(
            fan_u, p.max_fan_watts, p.g_passive_w_k, p.cooling_gain_w_k_per_watt
        )
        q_amb = g_cool * (t_surf - t_amb)

        d_t_core = (q_joule + q_exo - q_cs) / p.c_core_j_k
        d_t_surf = (q_cs - q_amb) / p.c_surf_j_k
        return np.array([dsoc, d_t_core, d_t_surf, d_c_sei], dtype=float)

    return f


# ----------------------------------------------------------------------------
# Mô hình 2: Server CPU Die – Tản nhiệt – Chất làm mát (Hệ IVP cứng / stiff)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ServerThermalParams:
    """Thông số nhiệt nút máy chủ hiệu năng cao (đặc trưng độ cứng ~ 100x)."""

    p_idle_w: float = 55.0
    p_max_w: float = 420.0
    p_leak_ref_w: float = 18.0
    leak_coeff_per_k: float = 0.024
    c_die_j_k: float = 8.0
    c_sink_j_k: float = 350.0
    c_coolant_j_k: float = 1800.0
    r_die_sink_k_w: float = 0.055  # tau_die = 0.055 * 8.0 = 0.44 s -> hệ rất cứng!
    max_fan_watts: float = 60.0
    g_sc_base_w_k: float = 3.0
    g_sc_fan_w_k: float = 28.0
    g_ca_base_w_k: float = 14.0
    g_ca_fan_w_k: float = 46.0


def server_cpu_power(load_ratio: float, throttle_ratio: float, t_die_c: float, p: ServerThermalParams) -> float:
    """Công suất tỏa nhiệt CPU gồm tải tính toán + dòng rò tăng theo nhiệt độ."""
    u_load = float(np.clip(load_ratio, 0.0, 1.0)) * float(np.clip(throttle_ratio, 0.2, 1.0))
    p_dyn = p.p_idle_w + (p.p_max_w - p.p_idle_w) * u_load
    dt_leak = float(np.clip(t_die_c - 60.0, -40.0, 120.0))
    p_leak = p.p_leak_ref_w * np.exp(p.leak_coeff_per_k * dt_leak)
    return p_dyn + p_leak


def make_server_rhs(
    params: ServerThermalParams,
    load_fn,
    fan_duty_fn,
    ambient_fn,
    throttle_fn=1.0,
):
    """Tạo vế phải f(t, y) cho hệ nhiệt server 3 biến y = [T_die, T_sink, T_coolant]."""

    def f(t, y):
        t_die, t_sink, t_cool = y
        load = float(load_fn(t)) if callable(load_fn) else float(load_fn)
        fan_u = float(np.clip(fan_duty_fn(t, y) if callable(fan_duty_fn) else fan_duty_fn, 0.0, 1.0))
        t_amb = float(ambient_fn(t)) if callable(ambient_fn) else float(ambient_fn)
        throt = float(throttle_fn(t, y)) if callable(throttle_fn) else float(throttle_fn)

        p_cpu = server_cpu_power(load, throt, t_die, params)
        fan_scale = params.max_fan_watts / 60.0
        g_sc = params.g_sc_base_w_k + params.g_sc_fan_w_k * fan_scale * (fan_u**0.8)
        g_ca = params.g_ca_base_w_k + params.g_ca_fan_w_k * fan_scale * (fan_u**0.8)

        q_ds = (t_die - t_sink) / params.r_die_sink_k_w
        q_sc = g_sc * (t_sink - t_cool)
        q_ca = g_ca * (t_cool - t_amb)

        d_die = (p_cpu - q_ds) / params.c_die_j_k
        d_sink = (q_ds - q_sc) / params.c_sink_j_k
        d_cool = (q_sc - q_ca) / params.c_coolant_j_k
        return np.array([d_die, d_sink, d_cool], dtype=float)

    return f


# ----------------------------------------------------------------------------
# Mô hình 3: Van xả áp nhiệt làm mát (Phương trình Newton cấp 2: 7.6.1.2 & 7.6.3)
# ----------------------------------------------------------------------------
def make_thermal_valve_force(k_linear: float = 40.0, k_cubic: float = 120.0):
    """Lực hồi phục phi tuyến (lò xo cứng khi đóng chốt) cho mô hình bảo toàn F(x)."""

    def F(x):
        return -k_linear * x - k_cubic * (x**3)

    return F


def make_thermal_valve_rhs(
    mass: float = 0.25,
    k_linear: float = 40.0,
    k_cubic: float = 120.0,
    damping: float = 0.0,
    pressure_force_fn=None,
):
    """Hạ bậc m x'' = -k1 x - k3 x^3 - c x' + F_th(t) về hệ cấp 1 (x, v)."""

    def f(t, y):
        x, v = y
        f_ext = float(pressure_force_fn(t)) if callable(pressure_force_fn) else 0.0
        a = (-k_linear * x - k_cubic * (x**3) - damping * v + f_ext) / mass
        return np.array([v, a], dtype=float)

    return f


def thermal_valve_energy(x, v, mass: float = 0.25, k_linear: float = 40.0, k_cubic: float = 120.0):
    """Cơ năng toàn phần H(x, v) = 1/2 m v^2 + 1/2 k1 x^2 + 1/4 k3 x^4."""
    return 0.5 * mass * (v**2) + 0.5 * k_linear * (x**2) + 0.25 * k_cubic * (x**4)

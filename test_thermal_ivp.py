"""Kiểm thử tự động cho các bộ giải IVP và bài toán quản lý nhiệt thực tế. Chạy: pytest -q"""
import csv
import json
from pathlib import Path
import numpy as np
import pytest

from ivp import (
    integrate_rk4,
    integrate_trapezoidal,
    integrate_verlet,
    numerical_jacobian,
)
from ivp.models import (
    BatteryParams,
    ServerThermalParams,
    make_battery_rhs,
    make_server_rhs,
    make_thermal_valve_force,
    make_thermal_valve_rhs,
    thermal_valve_energy,
)
from ivp.planner import (
    export_schedule_outputs,
    load_server_csv,
    plan_battery_charging,
    plan_server_cooling,
)

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------ Bộ giải vector (7.6.2 & 7.6.3)
def test_rk4_fourth_order_on_linear_system():
    f = lambda t, y: np.array([y[1], -y[0]])
    y0 = np.array([1.0, 0.0])
    errs = []
    for k in [0.2, 0.1, 0.05]:
        _, Y = integrate_rk4(f, y0, 0.0, 10.0, k)
        errs.append(abs(Y[-1, 0] - np.cos(10.0)))
    assert 12 < errs[0] / errs[1] < 20
    assert 12 < errs[1] / errs[2] < 20


def test_trapezoidal_second_order_and_analytical_jacobian():
    """Hình thang ẩn (7.80) đạt hội tụ bậc 2 và khớp khi dùng Jacobian giải tích vs số."""
    lam = 3.0
    f = lambda t, y: np.array([-lam * y[0] + np.sin(t)])
    jac = lambda t, y: np.array([[-lam]])
    exact_1 = (
        np.exp(-lam * 1.0)
        + (lam * np.sin(1.0) - np.cos(1.0) + np.exp(-lam * 1.0)) / (lam**2 + 1.0)
    )
    errs = []
    for k in [0.2, 0.1, 0.05]:
        _, Y_num = integrate_trapezoidal(f, np.array([1.0]), 0.0, 1.0, k)
        _, Y_ana = integrate_trapezoidal(f, np.array([1.0]), 0.0, 1.0, k, jac=jac)
        assert Y_num[-1, 0] == pytest.approx(Y_ana[-1, 0], abs=1e-7)
        errs.append(abs(Y_num[-1, 0] - exact_1))
    assert 3.0 < errs[0] / errs[1] < 5.0
    assert 3.0 < errs[1] / errs[2] < 5.0


def test_trapezoidal_handles_stiff_ode_where_rk4_diverges():
    """Hệ cứng y' = -500 (y - cos t) - sin t với bước k = 0.05: RK4 nổ, Hình thang ổn định."""
    f = lambda t, y: np.array([-500.0 * (y[0] - np.cos(t)) - np.sin(t)])
    y0 = np.array([1.0])
    _, Y_rk = integrate_rk4(f, y0, 0.0, 2.0, 0.05)
    _, Y_tr = integrate_trapezoidal(f, y0, 0.0, 2.0, 0.05)
    assert not np.all(np.isfinite(Y_rk)) or np.max(np.abs(Y_rk)) > 1e6
    assert np.all(np.isfinite(Y_tr))
    assert Y_tr[-1, 0] == pytest.approx(np.cos(2.0), abs=5e-3)


def test_numerical_jacobian_matches_exact():
    f = lambda t, y: np.array([y[0] * y[1], y[0] ** 2 - 3.0 * y[1]])
    y = np.array([2.0, -1.5])
    J_num = numerical_jacobian(f, 0.0, y)
    J_exact = np.array([[y[1], y[0]], [2.0 * y[0], -3.0]])
    assert np.allclose(J_num, J_exact, atol=1e-5)


# -------------------------------------------- Van nhiệt: Newton cấp 2 & Verlet
def test_thermal_valve_verlet_conserves_energy_better_than_rk4():
    mass, k1, k3 = 0.5, 40.0, 120.0
    x0, v0, T, k = 0.18, 0.0, 500.0, 0.04
    F = make_thermal_valve_force(k1, k3)
    rhs = make_thermal_valve_rhs(mass, k1, k3, damping=0.0)

    _, Y_rk = integrate_rk4(rhs, np.array([x0, v0]), 0.0, T, k)
    _, X_vv, V_vv = integrate_verlet(F, [x0], [v0], 0.0, T, k, m=mass)

    h0 = thermal_valve_energy(x0, v0, mass, k1, k3)
    h_rk = thermal_valve_energy(Y_rk[:, 0], Y_rk[:, 1], mass, k1, k3)
    h_vv = thermal_valve_energy(X_vv[:, 0], V_vv[:, 0], mass, k1, k3)

    assert h_rk[-1] < h0 * 0.90
    assert np.max(np.abs(h_vv - h0)) / h0 < 0.04


# --------------------------------------------------- Pin xe điện & Thermal Runaway
def test_battery_sei_mass_action_runaway_when_uncooled_vs_safe_planner(tmp_path):
    res = plan_battery_charging(
        capacity_ah=100.0,
        charge_current_a=320.0,
        ambient_c=34.0,
        max_fan_watts=22.0,
        t_limit_c=52.0,
        soc0=0.10,
        target_soc=0.90,
        max_minutes=60.0,
        k=5.0,
        solver="trapezoidal",
        baseline_fan_duty=0.0,
    )
    rep = res["report"]
    assert rep["baseline_runaway"] is True
    assert rep["baseline_peak_t_core_c"] > 120.0
    assert rep["peak_t_core_c"] <= 54.0
    assert rep["sei_loss_pct"] < 1.0
    assert res["baseline"][-1]["c_sei"] < 0.10
    assert rep["verdict"] in {"SAFE_FULL_SPEED", "SAFE_WITH_DERATING"}

    csv_path, json_path = export_schedule_outputs(res, tmp_path, "ev_test")
    assert csv_path.exists() and json_path.exists()
    with open(json_path, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["verdict"] == rep["verdict"]
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(res["schedule"])


def test_battery_sei_stays_bounded_even_under_runaway():
    params = BatteryParams(capacity_ah=100.0)
    rhs = make_battery_rhs(params, current_fn=350.0, fan_duty_fn=0.0, ambient_fn=40.0)
    _, Y = integrate_trapezoidal(rhs, np.array([0.1, 40.0, 40.0, 1.0]), 0.0, 2400.0, 5.0)
    assert np.all(np.isfinite(Y))
    assert Y[:, 1].max() > 120.0
    assert np.all((Y[:, 3] >= -1.0) & (Y[:, 3] <= 1.0 + 1e-6))
    assert abs(Y[-1, 3]) < 0.01

    res = plan_battery_charging(
        capacity_ah=100.0,
        charge_current_a=350.0,
        ambient_c=40.0,
        max_fan_watts=10.0,
        k=5.0,
        baseline_fan_duty=0.0,
    )
    assert all(0.0 <= r["c_sei"] <= 1.0 for r in res["baseline"])


# -------------------------------------------- Server CPU: độ cứng & lập lịch CSV
def test_server_stiff_rk4_blows_up_at_5s_while_trapezoidal_matches_ref():
    params = ServerThermalParams()
    rhs = make_server_rhs(params, load_fn=1.0, fan_duty_fn=0.6, ambient_fn=28.0)
    y0 = np.array([45.0, 35.0, 30.0])

    _, y_ref = integrate_rk4(rhs, y0, 0.0, 60.0, 0.25)
    _, y_rk5 = integrate_rk4(rhs, y0, 0.0, 60.0, 5.0)
    _, y_tr5 = integrate_trapezoidal(rhs, y0, 0.0, 60.0, 5.0)

    assert not np.all(np.isfinite(y_rk5)) or np.max(np.abs(y_rk5[:, 0])) > 500.0
    assert np.all(np.isfinite(y_tr5))
    assert y_tr5[-1, 0] == pytest.approx(y_ref[-1, 0], abs=0.5)


def test_server_24h_csv_cooling_schedule_keeps_safe_die_temp():
    times_s, loads, ambients = load_server_csv(ROOT / "data" / "server_cpu_load_24h.csv")
    res = plan_server_cooling(
        times_s,
        loads,
        ambients,
        max_fan_watts=60.0,
        max_cpu_watts=420.0,
        t_die_limit_c=85.0,
        k=30.0,
        solver="trapezoidal",
        baseline_fan_duty=0.25,
    )
    rep = res["report"]
    assert rep["solver_diverged"] is False
    assert rep["peak_t_die_c"] <= 87.0
    assert rep["baseline_peak_t_die_c"] > rep["peak_t_die_c"]


def test_input_validation_and_unsorted_csv(tmp_path):
    with pytest.raises(ValueError):
        integrate_rk4(lambda t, y: -y, [1.0], 0.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        plan_battery_charging(capacity_ah=0.0)

    csv_file = tmp_path / "unsorted.csv"
    csv_file.write_text("time_min,cpu_load_pct,ambient_c\n10,80,27\n0,20,25\n", encoding="utf-8")
    t_s, loads, ambs = load_server_csv(csv_file)
    assert list(t_s) == [0.0, 600.0]
    assert list(loads) == pytest.approx([0.2, 0.8])
    assert list(ambs) == pytest.approx([25.0, 27.0])

"""Bộ lập lịch điều chỉnh dòng sạc pin & công suất quạt làm mát thực tế.

Nhận đầu vào cấu hình vật lý hoặc chuỗi tải CSV -> chạy mô phỏng IVP so sánh
(RK4 và Hình thang ẩn) -> xuất lịch điều khiển an toàn (CSV) và báo cáo JSON.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

from .integrators import rk4_step, trapezoidal_step
from .models import (
    BatteryParams,
    ServerThermalParams,
    make_battery_rhs,
    make_server_rhs,
)


def _step_solver(solver_name: str, f, t: float, y: np.ndarray, k: float) -> np.ndarray:
    if solver_name == "rk4":
        return rk4_step(f, t, y, k)
    if solver_name == "trapezoidal":
        y_next, _ = trapezoidal_step(f, t, y, k)
        return y_next
    raise ValueError(f"Bộ giải không hỗ trợ: {solver_name!r}. Chọn 'rk4' hoặc 'trapezoidal'.")


def _battery_control_law(
    soc: float,
    t_core: float,
    target_current_a: float,
    target_soc: float,
    t_limit_c: float,
    t_amb_c: float,
) -> tuple[float, float, str]:
    """Luật điều chỉnh dòng sạc và quạt làm mát theo biên độ an toàn nhiệt.

    Trả về (current_a, fan_duty, status_label).
    """
    if soc >= target_soc:
        fan_cool = float(np.clip((t_core - t_amb_c - 5.0) / 25.0, 0.1, 0.5))
        return 0.0, fan_cool, "COMPLETED"

    # Quạt tăng tuyến tính sớm trước khi chạm ngưỡng nóng để tiết kiệm điện lúc pin mát
    t_fan_on = min(t_amb_c + 4.0, t_limit_c - 16.0)
    t_fan_full = t_limit_c - 4.0
    fan_duty = float(np.clip((t_core - t_fan_on) / max(4.0, t_fan_full - t_fan_on), 0.15, 1.0))

    # Vùng giảm dòng mượt (soft thermal derating) trong [t_limit - 7°C, t_limit]
    t_soft = t_limit_c - 7.0
    if t_core <= t_soft:
        thermal_scale = 1.0
    elif t_core >= t_limit_c:
        # Cắt dòng xuống mức duy trì nhỏ để làm nguội nhanh, tránh quá nhiệt
        thermal_scale = 0.15
    else:
        frac = (t_core - t_soft) / (t_limit_c - t_soft)
        thermal_scale = 1.0 - 0.85 * (frac**1.2)

    # Giảm dòng ở đoạn cuối gần đầy (CC-CV đơn giản hóa) khi SoC > 85%
    cv_scale = 1.0 if soc < 0.85 else float(np.clip(1.0 - 0.65 * ((soc - 0.85) / 0.15), 0.35, 1.0))
    cmd_i = target_current_a * min(thermal_scale, cv_scale)

    if t_core >= 85.0:
        status = "CRITICAL_RUNAWAY_RISK"
    elif thermal_scale < 0.99:
        status = "THERMAL_DERATED"
    else:
        status = "FAST_CHARGING"
    return cmd_i, fan_duty, status


def plan_battery_charging(
    capacity_ah: float = 100.0,
    charge_current_a: float = 300.0,
    ambient_c: float = 32.0,
    max_fan_watts: float = 20.0,
    t_limit_c: float = 52.0,
    soc0: float = 0.10,
    target_soc: float = 0.90,
    t0_c: float | None = None,
    max_minutes: float = 60.0,
    k: float = 5.0,
    solver: str = "trapezoidal",
    baseline_fan_duty: float = 0.05,
) -> dict:
    """Lập lịch sạc pin xe điện: chạy đối chứng không kiểm soát và lịch tối ưu an toàn."""
    if capacity_ah <= 0 or max_minutes <= 0 or k <= 0:
        raise ValueError("capacity_ah, max_minutes và k phải > 0.")
    params = BatteryParams(capacity_ah=capacity_ah, max_fan_watts=max_fan_watts).resolved()
    t_init = ambient_c if t0_c is None else t0_c
    y0 = np.array([soc0, t_init, t_init, 1.0], dtype=float)
    n_steps = int(round((max_minutes * 60.0) / k))

    # 1) Kịch bản đối chứng: sạc thẳng dòng cố định với quạt yếu cố định
    y_base = y0.copy()
    base_rows = []
    base_runaway = False
    for j in range(n_steps + 1):
        t_s = j * k
        base_rows.append(
            {
                "time_s": t_s,
                "soc": float(y_base[0]),
                "t_core_c": float(y_base[1]),
                "t_surf_c": float(y_base[2]),
                "c_sei": float(y_base[3]),
            }
        )
        if y_base[1] >= 120.0:
            base_runaway = True
        if j < n_steps:
            i_cmd = charge_current_a if y_base[0] < target_soc else 0.0
            rhs = make_battery_rhs(params, i_cmd, baseline_fan_duty, ambient_c)
            y_base = _step_solver(solver, rhs, t_s, y_base, k)
            y_base[0] = float(np.clip(y_base[0], 0.0, 1.0))
            y_base[3] = float(np.clip(y_base[3], 0.0, 1.0))

    # 2) Kịch bản tối ưu: điều chỉnh dòng sạc I(t) và quạt u_fan(t) theo thời gian thực
    y_opt = y0.copy()
    schedule = []
    fan_energy_j = 0.0
    reached_time_min = None

    for j in range(n_steps + 1):
        t_s = j * k
        cmd_i, fan_u, status = _battery_control_law(
            y_opt[0], y_opt[1], charge_current_a, target_soc, t_limit_c, ambient_c
        )
        fan_w = fan_u * max_fan_watts
        if reached_time_min is None and y_opt[0] >= target_soc - 1e-4:
            reached_time_min = t_s / 60.0

        schedule.append(
            {
                "time_s": round(t_s, 2),
                "time_min": round(t_s / 60.0, 3),
                "soc_pct": round(float(y_opt[0]) * 100.0, 2),
                "charge_current_a": round(cmd_i, 2),
                "fan_duty_pct": round(fan_u * 100.0, 1),
                "fan_power_w": round(fan_w, 2),
                "t_core_c": round(float(y_opt[1]), 2),
                "t_surf_c": round(float(y_opt[2]), 2),
                "sei_remaining": round(float(y_opt[3]), 6),
                "status": status,
            }
        )

        if j < n_steps:
            fan_energy_j += fan_w * k
            rhs = make_battery_rhs(params, cmd_i, fan_u, ambient_c)
            y_opt = _step_solver(solver, rhs, t_s, y_opt, k)
            y_opt[0] = float(np.clip(y_opt[0], 0.0, 1.0))
            y_opt[3] = float(np.clip(y_opt[3], 0.0, 1.0))

    peak_opt = max(r["t_core_c"] for r in schedule)
    peak_surf = max(r["t_surf_c"] for r in schedule)
    peak_base = max(r["t_core_c"] for r in base_rows)
    final_sei = schedule[-1]["sei_remaining"]
    derated_steps = sum(1 for r in schedule if r["status"] == "THERMAL_DERATED")

    if peak_opt >= 90.0:
        verdict = "THERMAL_RUNAWAY_RISK"
    elif peak_opt <= t_limit_c + 1.0 and derated_steps == 0:
        verdict = "SAFE_FULL_SPEED"
    elif peak_opt <= t_limit_c + 2.0:
        verdict = "SAFE_WITH_DERATING"
    else:
        verdict = "OVER_TEMP_WARNING"

    report = {
        "mode": "ev_battery",
        "solver": solver,
        "step_s": k,
        "inputs": {
            "capacity_ah": capacity_ah,
            "requested_charge_current_a": charge_current_a,
            "ambient_c": ambient_c,
            "max_fan_watts": max_fan_watts,
            "t_limit_c": t_limit_c,
            "soc0_pct": round(soc0 * 100.0, 1),
            "target_soc_pct": round(target_soc * 100.0, 1),
        },
        "verdict": verdict,
        "peak_t_core_c": round(peak_opt, 2),
        "peak_t_surf_c": round(peak_surf, 2),
        "final_soc_pct": schedule[-1]["soc_pct"],
        "charge_time_min": round(reached_time_min, 2) if reached_time_min is not None else None,
        "fan_energy_wh": round(fan_energy_j / 3600.0, 2),
        "sei_loss_pct": round((1.0 - final_sei) * 100.0, 5),
        "derated_ratio_pct": round(100.0 * derated_steps / len(schedule), 1),
        "baseline_peak_t_core_c": round(peak_base, 2),
        "baseline_runaway": base_runaway,
    }
    return {"report": report, "schedule": schedule, "baseline": base_rows}


def load_server_csv(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Đọc file CSV tải CPU server: cột time_min (hoặc time_s), cpu_load_pct (0..100), ambient_c."""
    times_s, loads, ambients = [], [], []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "time_s" in row and row["time_s"] != "":
                t_val = float(row["time_s"])
            elif "time_min" in row and row["time_min"] != "":
                t_val = float(row["time_min"]) * 60.0
            else:
                t_val = float(row["hour"]) * 3600.0
            load_raw = float(row["cpu_load_pct"]) if "cpu_load_pct" in row else float(row["cpu_load"]) * 100.0
            amb_val = float(row["ambient_c"]) if "ambient_c" in row else 26.0
            times_s.append(t_val)
            loads.append(np.clip(load_raw / 100.0, 0.0, 1.0))
            ambients.append(amb_val)
    if len(times_s) < 2:
        raise ValueError("File CSV cần ít nhất 2 dòng dữ liệu thời gian.")
    t_arr = np.asarray(times_s, dtype=float)
    l_arr = np.asarray(loads, dtype=float)
    a_arr = np.asarray(ambients, dtype=float)
    order = np.argsort(t_arr, kind="stable")
    return t_arr[order], l_arr[order], a_arr[order]


def _server_control_law(t_die: float, t_die_limit_c: float, load_ratio: float) -> tuple[float, float, str]:
    """Điều chỉnh tốc độ quạt và hạ xung CPU (khi cần) để giữ T_die <= t_die_limit_c."""
    t_fan_on = t_die_limit_c - 32.0
    t_fan_full = t_die_limit_c - 6.0
    fan_u = float(
        np.clip(
            max(
                (t_die - t_fan_on) / max(5.0, t_fan_full - t_fan_on),
                0.20 + 0.35 * load_ratio,
            ),
            0.20,
            1.0,
        )
    )

    if t_die <= t_die_limit_c - 4.0:
        throttle = 1.0
        status = "NORMAL"
    elif t_die >= t_die_limit_c:
        throttle = 0.55
        status = "THERMAL_THROTTLED"
    else:
        frac = (t_die - (t_die_limit_c - 4.0)) / 4.0
        throttle = 1.0 - 0.45 * frac
        status = "PREVENTIVE_THROTTLE"
    return fan_u, throttle, status


def plan_server_cooling(
    times_s: np.ndarray,
    cpu_loads: np.ndarray,
    ambient_temps: np.ndarray,
    max_fan_watts: float = 60.0,
    max_cpu_watts: float = 420.0,
    t_die_limit_c: float = 85.0,
    k: float = 5.0,
    solver: str = "trapezoidal",
    baseline_fan_duty: float = 0.25,
) -> dict:
    """Mô phỏng mạng nhiệt server (hệ cứng) và tạo lịch điều khiển quạt tối ưu."""
    if k <= 0:
        raise ValueError(f"Bước thời gian k phải > 0, nhận {k}.")
    if len(times_s) < 2 or float(times_s[-1]) <= float(times_s[0]):
        raise ValueError("Chuỗi thời gian CSV phải có ít nhất 2 mốc tăng dần.")
    params = ServerThermalParams(p_max_w=max_cpu_watts, max_fan_watts=max_fan_watts)
    t_start, t_end = float(times_s[0]), float(times_s[-1])
    n_steps = int(round((t_end - t_start) / k))

    def load_at(t):
        return float(np.interp(t, times_s, cpu_loads))

    def amb_at(t):
        return float(np.interp(t, times_s, ambient_temps))

    t0_amb = amb_at(t_start)
    y0 = np.array([t0_amb + 12.0, t0_amb + 6.0, t0_amb + 2.0], dtype=float)

    # 1) Đối chứng: quạt cố định thấp
    y_base = y0.copy()
    base_rows = []
    base_diverged = False
    for j in range(n_steps + 1):
        t_s = t_start + j * k
        base_rows.append(
            {
                "time_s": t_s,
                "t_die_c": float(y_base[0]),
                "t_sink_c": float(y_base[1]),
                "t_coolant_c": float(y_base[2]),
            }
        )
        if not np.all(np.isfinite(y_base)) or abs(y_base[0]) > 500.0:
            base_diverged = True
            break
        if j < n_steps:
            rhs = make_server_rhs(params, load_at, baseline_fan_duty, amb_at, 1.0)
            y_base = _step_solver(solver, rhs, t_s, y_base, k)

    # 2) Lập lịch điều khiển thông minh
    y_opt = y0.copy()
    schedule = []
    fan_energy_j = 0.0
    throttled_s = 0.0
    opt_diverged = False

    for j in range(n_steps + 1):
        t_s = t_start + j * k
        load_now = load_at(t_s)
        amb_now = amb_at(t_s)
        if not np.all(np.isfinite(y_opt)) or abs(y_opt[0]) > 500.0:
            opt_diverged = True
            break

        fan_u, throttle, status = _server_control_law(y_opt[0], t_die_limit_c, load_now)
        fan_w = fan_u * max_fan_watts
        if throttle < 0.995:
            throttled_s += k

        schedule.append(
            {
                "time_s": round(t_s, 2),
                "time_min": round(t_s / 60.0, 3),
                "cpu_load_pct": round(load_now * 100.0, 1),
                "ambient_c": round(amb_now, 2),
                "fan_duty_pct": round(fan_u * 100.0, 1),
                "fan_power_w": round(fan_w, 2),
                "throttle_pct": round(throttle * 100.0, 1),
                "t_die_c": round(float(y_opt[0]), 2),
                "t_sink_c": round(float(y_opt[1]), 2),
                "t_coolant_c": round(float(y_opt[2]), 2),
                "status": status,
            }
        )
        if j < n_steps:
            fan_energy_j += fan_w * k
            rhs = make_server_rhs(params, load_at, fan_u, amb_at, throttle)
            y_opt = _step_solver(solver, rhs, t_s, y_opt, k)

    if opt_diverged or not schedule:
        peak_die = float("inf")
        verdict = "SOLVER_UNSTABLE_REDUCE_STEP"
    else:
        peak_die = max(r["t_die_c"] for r in schedule)
        if peak_die <= t_die_limit_c + 1.0 and throttled_s == 0:
            verdict = "SAFE_FULL_PERFORMANCE"
        elif peak_die <= t_die_limit_c + 2.0:
            verdict = "SAFE_WITH_THROTTLING"
        else:
            verdict = "OVER_TEMP_WARNING"

    report = {
        "mode": "server_cooling",
        "solver": solver,
        "step_s": k,
        "inputs": {
            "duration_min": round((t_end - t_start) / 60.0, 2),
            "max_cpu_watts": max_cpu_watts,
            "max_fan_watts": max_fan_watts,
            "t_die_limit_c": t_die_limit_c,
        },
        "verdict": verdict,
        "peak_t_die_c": round(peak_die, 2) if np.isfinite(peak_die) else None,
        "avg_fan_power_w": round((fan_energy_j / max(1.0, t_end - t_start)), 2),
        "fan_energy_wh": round(fan_energy_j / 3600.0, 2),
        "throttled_minutes": round(throttled_s / 60.0, 2),
        "baseline_peak_t_die_c": (
            round(max(r["t_die_c"] for r in base_rows), 2) if not base_diverged else None
        ),
        "solver_diverged": opt_diverged or base_diverged,
    }
    return {"report": report, "schedule": schedule, "baseline": base_rows}


def export_schedule_outputs(result: dict, out_dir: str | Path, prefix: str) -> tuple[Path, Path]:
    """Lưu lịch điều khiển ra CSV và báo cáo an toàn ra JSON."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_file = out_path / f"{prefix}_schedule.csv"
    json_file = out_path / f"{prefix}_report.json"

    rows = result["schedule"]
    if rows:
        with open(csv_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(result["report"], f, ensure_ascii=False, indent=2)

    return csv_file, json_file

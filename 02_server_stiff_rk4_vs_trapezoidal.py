"""Ví dụ 2: Làm mát server từ CSV tải CPU 24h — Bài toán cứng (Stiff IVP).

Áp dụng trực tiếp nhận xét ở mục 7.6.2 (slide / sách trang 307):
- Vì nhiệt dung silicon die rất nhỏ (tau_die ~ 0.44 s) so với khung giờ mô phỏng dài,
  hệ nhiệt server có độ cứng cao.
- Với bước thực tế k = 5 s: RK4 mất ổn định và phát nổ ngay lập tức, trong khi
  phương pháp Hình thang ẩn + Newton–Jacobian (7.80) ổn định và bám sát nghiệm chuẩn (k = 0.25 s).
- Từ đó lập lịch quạt làm mát theo tải CSV 24 giờ và xuất CSV/JSON sản phẩm.
"""
import os
import numpy as np
from _common import DATA_DIR, OUT_DIR, plt, save
from ivp import integrate_rk4, integrate_trapezoidal
from ivp.models import ServerThermalParams, make_server_rhs
from ivp.planner import export_schedule_outputs, load_server_csv, plan_server_cooling


def compare_stiffness():
    """Chứng minh trên cửa sổ 120 s tải cao: RK4 k=5s nổ, Hình thang ẩn k=5s ổn định."""
    params = ServerThermalParams()
    rhs = make_server_rhs(params, load_fn=1.0, fan_duty_fn=0.6, ambient_fn=28.0)
    y0 = np.array([45.0, 35.0, 30.0])

    t_ref, y_ref = integrate_rk4(rhs, y0, 0.0, 120.0, 0.25)
    t_rk5, y_rk5 = integrate_rk4(rhs, y0, 0.0, 120.0, 5.0)
    t_tr5, y_tr5 = integrate_trapezoidal(rhs, y0, 0.0, 120.0, 5.0)

    rk_exploded = not np.all(np.isfinite(y_rk5)) or np.max(np.abs(y_rk5[:, 0])) > 500.0
    err_tr = abs(y_tr5[-1, 0] - y_ref[-1, 0])
    print("[So sánh độ cứng hệ nhiệt Server (tau_die ≈ 0.44 s), bước k = 5.0 s]")
    print(f"  Nghiệm chuẩn (RK4 k = 0.25 s) tại t = 120 s: T_die = {y_ref[-1, 0]:.2f}°C")
    print(f"  RK4          (k = 5.0 s)                  : {'PHÁT NỔ / NaN' if rk_exploded else f'{y_rk5[-1, 0]:.2f}°C'}")
    print(f"  Hình thang ẩn + Newton (k = 5.0 s)        : T_die = {y_tr5[-1, 0]:.2f}°C (sai lệch {err_tr:.3f}°C)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(t_ref, y_ref[:, 0], "k-", lw=2, label="Chuẩn (RK4 k=0.25s)")
    axes[0].plot(t_tr5, y_tr5[:, 0], "o-", ms=3, color="tab:green", label="Hình thang ẩn (k=5s)")
    rk_clip = np.clip(y_rk5[:, 0], -50, 200)
    axes[0].plot(t_rk5[:8], rk_clip[:8], "--x", color="tab:red", label="RK4 (k=5s) mất ổn định")
    axes[0].set_title("Minh họa hệ cứng: RK4 k=5s vượt vùng ổn định")
    axes[0].set_xlabel("giây")
    axes[0].set_ylabel("T_die (°C)")
    axes[0].set_ylim(20, 160)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(t_ref, y_ref[:, 0], "k-", lw=2, label="T_die chuẩn")
    axes[1].plot(t_tr5, y_tr5[:, 0], "o", ms=3, color="tab:green", label="T_die Hình thang (k=5s)")
    axes[1].plot(t_tr5, y_tr5[:, 1], "--", color="tab:orange", label="T_sink Hình thang (k=5s)")
    axes[1].plot(t_tr5, y_tr5[:, 2], ":", color="tab:blue", label="T_coolant Hình thang (k=5s)")
    axes[1].set_title("Độ khớp Hình thang ẩn + Newton–Jacobian")
    axes[1].set_xlabel("giây")
    axes[1].set_ylabel("°C")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    save(fig, "server_stiff_rk4_vs_trapezoidal.png")


def run_24h_schedule():
    csv_in = os.path.join(DATA_DIR, "server_cpu_load_24h.csv")
    times_s, loads, ambients = load_server_csv(csv_in)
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
    csv_out, json_out = export_schedule_outputs(res, OUT_DIR, "server_24h")
    rep = res["report"]
    sched = res["schedule"]
    base = res["baseline"]

    print("\n[Lập lịch làm mát Server 24h từ data/server_cpu_load_24h.csv (k = 30 s)]")
    print(f"  Quạt cố định 25% : đỉnh T_die = {rep['baseline_peak_t_die_c']:.1f}°C")
    print(f"  Lịch tối ưu ({rep['verdict']}): đỉnh T_die = {rep['peak_t_die_c']:.1f}°C | Công suất quạt TB = {rep['avg_fan_power_w']} W ({rep['fan_energy_wh']} Wh)")
    print(f"  Thời gian phải giảm xung (throttle): {rep['throttled_minutes']} phút")
    print(f"  -> đã xuất lịch: {csv_out}")
    print(f"  -> đã xuất báo cáo: {json_out}")

    hr_opt = [r["time_min"] / 60.0 for r in sched]
    hr_base = [r["time_s"] / 3600.0 for r in base]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].plot(hr_base, [r["t_die_c"] for r in base], "--", color="tab:red", label="Quạt cố định 25% (T_die)")
    axes[0].plot(hr_opt, [r["t_die_c"] for r in sched], color="tab:blue", lw=1.8, label="Lịch tối ưu (T_die)")
    axes[0].plot(hr_opt, [r["t_sink_c"] for r in sched], color="tab:cyan", lw=1.2, label="T_sink")
    axes[0].axhline(85.0, color="k", ls=":", label="Ngưỡng giới hạn 85°C")
    axes[0].set_title("Nhiệt độ CPU 24h (Hình thang ẩn k=30s)")
    axes[0].set_xlabel("giờ")
    axes[0].set_ylabel("°C")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(hr_opt, [r["cpu_load_pct"] for r in sched], color="tab:gray", alpha=0.7, label="Tải CPU (%)")
    axes[1].plot(hr_opt, [r["fan_duty_pct"] for r in sched], color="tab:green", lw=1.8, label="Lịch quạt (%)")
    axes[1].plot(hr_opt, [r["throttle_pct"] for r in sched], color="tab:orange", ls="-.", label="Giới hạn xung (%)")
    axes[1].set_title("Lịch điều khiển quạt theo tải thực tế")
    axes[1].set_xlabel("giờ")
    axes[1].set_ylabel("%")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    save(fig, "server_24h_lich_lam_mat.png")


def main():
    compare_stiffness()
    run_24h_schedule()


if __name__ == "__main__":
    main()

"""Ví dụ 1: Quản lý nhiệt sạc nhanh pin xe điện & phòng chống Thermal Runaway.

Áp dụng:
- Hệ IVP 4 biến y = [SoC, T_core, T_surf, c_SEI] (mục 7.6).
- Định luật tác dụng khối lượng Arrhenius cho phản ứng tỏa nhiệt SEI (mục 7.6.1.1).
- So sánh: sạc thẳng không điều khiển (dẫn tới quá nhiệt / Thermal Runaway) vs
  lịch điều chỉnh dòng sạc I(t) và quạt u_fan(t) tối ưu (xuất CSV/JSON thực tế).
"""
import json
import os
from _common import DATA_DIR, OUT_DIR, plt, save
from ivp.planner import export_schedule_outputs, plan_battery_charging


def main():
    with open(os.path.join(DATA_DIR, "ev_fast_charge_profile.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    res = plan_battery_charging(
        capacity_ah=cfg["capacity_ah"],
        charge_current_a=cfg["charge_current_a"],
        ambient_c=cfg["ambient_c"],
        max_fan_watts=cfg["max_fan_watts"],
        t_limit_c=cfg["t_limit_c"],
        soc0=cfg["soc0"],
        target_soc=cfg["target_soc"],
        max_minutes=cfg["max_minutes"],
        k=cfg["step_s"],
        solver="trapezoidal",
        baseline_fan_duty=0.0,
    )

    csv_path, json_path = export_schedule_outputs(res, OUT_DIR, "ev_fast_charge")
    rep = res["report"]
    sched = res["schedule"]
    base = res["baseline"]

    print(f"[Pin xe điện {cfg['capacity_ah']} Ah | yêu cầu sạc {cfg['charge_current_a']} A | môi trường {cfg['ambient_c']}°C]")
    print(f"  Không điều khiển (quạt tắt): đỉnh T_core = {rep['baseline_peak_t_core_c']:.1f}°C | Thermal Runaway: {rep['baseline_runaway']}")
    print(f"  Lịch tối ưu ({rep['verdict']}): đỉnh T_core = {rep['peak_t_core_c']:.1f}°C, SoC cuối = {rep['final_soc_pct']:.1f}%")
    print(f"  Thời gian đạt {cfg['target_soc']*100:.0f}% SoC: {rep['charge_time_min']} phút | Điện quạt: {rep['fan_energy_wh']} Wh | Hao hụt SEI: {rep['sei_loss_pct']}%")
    print(f"  -> đã xuất lịch: {csv_path}")
    print(f"  -> đã xuất báo cáo: {json_path}")

    t_opt = [r["time_min"] for r in sched]
    t_base = [r["time_s"] / 60.0 for r in base]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(t_base, [r["t_core_c"] for r in base], "--", color="tab:red", label="Không kiểm soát (T_core)")
    axes[0].plot(t_opt, [r["t_core_c"] for r in sched], color="tab:blue", lw=2, label="Lịch tối ưu (T_core)")
    axes[0].plot(t_opt, [r["t_surf_c"] for r in sched], color="tab:cyan", lw=1.5, label="Lịch tối ưu (T_surf)")
    axes[0].axhline(cfg["t_limit_c"], color="k", ls=":", label=f"Ngưỡng an toàn {cfg['t_limit_c']}°C")
    axes[0].set_title("Nhiệt độ lõi & vỏ pin")
    axes[0].set_xlabel("phút")
    axes[0].set_ylabel("°C")
    axes[0].set_ylim(20, min(220, max(rep["baseline_peak_t_core_c"], 110) + 15))
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(t_opt, [r["charge_current_a"] for r in sched], color="tab:orange", lw=2, label="Dòng sạc I(t) [A]")
    ax1b = axes[1].twinx()
    ax1b.plot(t_opt, [r["fan_duty_pct"] for r in sched], color="tab:green", ls="-.", label="Quạt (%)")
    axes[1].set_title("Lịch điều chỉnh dòng sạc & quạt")
    axes[1].set_xlabel("phút")
    axes[1].set_ylabel("Dòng sạc (A)", color="tab:orange")
    ax1b.set_ylabel("Tốc độ quạt (%)", color="tab:green")
    axes[1].grid(alpha=0.3)

    axes[2].plot(t_opt, [r["soc_pct"] for r in sched], color="tab:purple", lw=2, label="SoC tối ưu (%)")
    axes[2].plot(t_base, [r["c_sei"] * 100.0 for r in base], "--", color="tab:red", label="SEI còn lại khi không kiểm soát (%)")
    axes[2].plot(t_opt, [r["sei_remaining"] * 100.0 for r in sched], color="tab:green", label="SEI còn lại khi kiểm soát (%)")
    axes[2].set_title("Trạng thái sạc SoC & bảo toàn SEI")
    axes[2].set_xlabel("phút")
    axes[2].set_ylabel("%")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)

    save(fig, "ev_pin_nhiet_va_lich_sac.png")


if __name__ == "__main__":
    main()

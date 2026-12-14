"""Ví dụ 4 (CLI thực tế): Công cụ dòng lệnh lập lịch sạc pin xe điện hoặc làm mát server.

Cách dùng thực tế:
  python examples/04_toi_uu_lich_sac_va_quat_cli.py --mode battery --capacity-ah 100 --charge-current 320 --ambient-c 35 --fan-watts 20
  python examples/04_toi_uu_lich_sac_va_quat_cli.py --mode server --csv data/server_cpu_load_24h.csv --fan-watts 60 --step 30
"""
import argparse
import json
import os
import sys
from _common import OUT_DIR, plt
from ivp.planner import (
    export_schedule_outputs,
    load_server_csv,
    plan_battery_charging,
    plan_server_cooling,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Lập lịch điều chỉnh dòng sạc pin xe điện / quạt làm mát server bằng bộ giải IVP."
    )
    p.add_argument("--mode", choices=["battery", "server"], required=True, help="Chế độ tính toán.")
    p.add_argument("--config-json", type=str, default=None, help="Đọc cấu hình pin từ file JSON.")
    p.add_argument("--csv", type=str, default=None, help="File CSV tải CPU server (time_min,cpu_load_pct,ambient_c).")
    p.add_argument("--capacity-ah", type=float, default=100.0, help="Dung lượng pin (Ah).")
    p.add_argument("--charge-current", type=float, default=300.0, help="Dòng sạc yêu cầu (A).")
    p.add_argument("--ambient-c", type=float, default=32.0, help="Nhiệt độ môi trường (°C).")
    p.add_argument("--fan-watts", type=float, default=None, help="Công suất quạt tối đa (W; mặc định 20 cho pin, 60 cho server).")
    p.add_argument("--max-cpu-watts", type=float, default=420.0, help="Công suất CPU tối đa (W).")
    p.add_argument("--t-limit-c", type=float, default=None, help="Ngưỡng nhiệt an toàn (°C).")
    p.add_argument("--target-soc", type=float, default=0.90, help="Mục tiêu SoC (0..1).")
    p.add_argument("--max-minutes", type=float, default=60.0, help="Thời lượng mô phỏng pin (phút).")
    p.add_argument("--step", type=float, default=5.0, help="Bước thời gian k (giây).")
    p.add_argument("--solver", choices=["trapezoidal", "rk4"], default="trapezoidal", help="Bộ giải IVP.")
    p.add_argument("--out-dir", type=str, default=OUT_DIR, help="Thư mục lưu CSV lịch & JSON báo cáo.")
    p.add_argument("--prefix", type=str, default=None, help="Tiền tố tên file xuất.")
    p.add_argument("--strict", action="store_true", help="Thoát mã lỗi 2 nếu kết quả không an toàn.")
    return p.parse_args()


def _save_cli_plot(res: dict, out_dir: str, prefix: str):
    sched = res["schedule"]
    if not sched:
        return None
    t_min = [r["time_min"] for r in sched]
    fig, ax1 = plt.subplots(figsize=(9, 4))
    if res["report"]["mode"] == "ev_battery":
        ax1.plot(t_min, [r["t_core_c"] for r in sched], color="tab:red", lw=2, label="T_core (°C)")
        ax1.plot(t_min, [r["t_surf_c"] for r in sched], color="tab:blue", label="T_surf (°C)")
        ax1.set_ylabel("Nhiệt độ (°C)")
        ax2 = ax1.twinx()
        ax2.plot(t_min, [r["charge_current_a"] for r in sched], "--", color="tab:orange", label="Dòng sạc (A)")
        ax2.set_ylabel("Dòng sạc (A)")
        ax1.set_title(f"Lịch sạc pin tối ưu ({res['report']['verdict']})")
    else:
        ax1.plot(t_min, [r["t_die_c"] for r in sched], color="tab:red", lw=2, label="T_die (°C)")
        ax1.plot(t_min, [r["t_sink_c"] for r in sched], color="tab:blue", label="T_sink (°C)")
        ax1.set_ylabel("Nhiệt độ (°C)")
        ax2 = ax1.twinx()
        ax2.plot(t_min, [r["fan_duty_pct"] for r in sched], "--", color="tab:green", label="Quạt (%)")
        ax2.set_ylabel("Quạt (%)")
        ax1.set_title(f"Lịch làm mát server ({res['report']['verdict']})")

    ax1.set_xlabel("phút")
    ax1.grid(alpha=0.3)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    plot_path = os.path.join(out_dir, f"{prefix}_plot.png")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=140)
    plt.close(fig)
    return plot_path


def main():
    args = parse_args()
    if args.mode == "battery":
        cfg = {}
        if args.config_json:
            with open(args.config_json, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        t_limit = args.t_limit_c if args.t_limit_c is not None else cfg.get("t_limit_c", 52.0)
        fan_watts = args.fan_watts if args.fan_watts is not None else cfg.get("max_fan_watts", 20.0)
        res = plan_battery_charging(
            capacity_ah=cfg.get("capacity_ah", args.capacity_ah),
            charge_current_a=cfg.get("charge_current_a", args.charge_current),
            ambient_c=cfg.get("ambient_c", args.ambient_c),
            max_fan_watts=fan_watts,
            t_limit_c=t_limit,
            soc0=cfg.get("soc0", 0.10),
            target_soc=cfg.get("target_soc", args.target_soc),
            max_minutes=cfg.get("max_minutes", args.max_minutes),
            k=cfg.get("step_s", args.step),
            solver=args.solver,
        )
        prefix = args.prefix or "cli_battery"
    else:
        if not args.csv:
            raise SystemExit("Chế độ --mode server yêu cầu truyền --csv <đường dẫn file CSV>.")
        times_s, loads, ambients = load_server_csv(args.csv)
        t_limit = args.t_limit_c if args.t_limit_c is not None else 85.0
        fan_watts = args.fan_watts if args.fan_watts is not None else 60.0
        res = plan_server_cooling(
            times_s,
            loads,
            ambients,
            max_fan_watts=fan_watts,
            max_cpu_watts=args.max_cpu_watts,
            t_die_limit_c=t_limit,
            k=args.step,
            solver=args.solver,
        )
        prefix = args.prefix or "cli_server"

    csv_out, json_out = export_schedule_outputs(res, args.out_dir, prefix)
    plot_out = _save_cli_plot(res, args.out_dir, prefix)

    print(json.dumps(res["report"], ensure_ascii=False, indent=2))
    print(f"-> Lịch điều khiển CSV : {csv_out}")
    print(f"-> Báo cáo an toàn JSON: {json_out}")
    if plot_out:
        print(f"-> Biểu đồ tóm tắt PNG : {plot_out}")

    if args.strict and res["report"]["verdict"] in {"THERMAL_RUNAWAY_RISK", "OVER_TEMP_WARNING", "SOLVER_UNSTABLE_REDUCE_STEP"}:
        sys.exit(2)


if __name__ == "__main__":
    main()

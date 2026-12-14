# Quản lý nhiệt Pin EV & Làm mát Server (Ứng dụng nâng cao mục 7.6 IVP)

Dự án thực tế xây dựng theo cấu trúc của `ttkh-ivps-code`, phát triển thêm từ kiến thức **mục 7.6 (Giải hệ IVP)**:
- Hệ IVP phi tuyến nhiều biến (7.75)–(7.76)
- Định luật tác dụng khối lượng Arrhenius cho phản ứng phân hủy SEI gây *Thermal Runaway* (7.6.1.1)
- Hạ bậc Định luật II Newton $m x'' = F(t, x, x')$ cho van xả áp nhiệt làm mát (7.6.1.2)
- **RK4 vector** (7.81), **Phương pháp Hình thang ẩn + Newton–Jacobian** cho hệ *stiff* (7.80), và **Velocity Verlet** bảo toàn năng lượng (7.88)–(7.89).

## Cài đặt và chạy
```bash
pip install -r requirements.txt
pytest -q
python examples/01_ev_pin_nhiet_va_chong_qua_nhiet.py
python examples/02_server_stiff_rk4_vs_trapezoidal.py
python examples/03_van_nhiet_newton_verlet_vs_rk4.py
python examples/04_toi_uu_lich_sac_va_quat_cli.py --mode battery --capacity-ah 100 --charge-current 320 --ambient-c 34 --fan-watts 22
python examples/04_toi_uu_lich_sac_va_quat_cli.py --mode server --csv data/server_cpu_load_24h.csv --fan-watts 60 --step 30
```
Mở trực tiếp `thermal_dashboard.html` bằng trình duyệt để sử dụng dashboard tương tác (nạp CSV thật, thử nghiệm tham số và tải lịch điều khiển CSV).

## Cấu trúc dự án
- `ivp/integrators.py`: `rk4_step`, `integrate_rk4`, `numerical_jacobian`, `trapezoidal_step`, `integrate_trapezoidal`, `velocity_verlet_step`, `integrate_verlet`.
- `ivp/models.py`: Mô hình pin xe điện 4 biến, mạng nhiệt server cứng 3 biến, van giảm áp nhiệt cấp 2.
- `ivp/planner.py`: Bộ lập lịch dòng sạc $I(t)$, tốc độ quạt $u_{\text{fan}}(t)$ và xuất CSV/JSON.
- `data/`: Dữ liệu mẫu (`server_cpu_load_24h.csv`, `ev_fast_charge_profile.json`).
- `examples/`: 3 kịch bản nghiên cứu + 1 công cụ CLI thực tế (`04_toi_uu_lich_sac_va_quat_cli.py`).
- `tests/`: Bộ kiểm thử tự động `pytest`.
- `figures/` và `outputs/`: Hình vẽ, lịch điều khiển CSV và báo cáo an toàn JSON được sinh ra.

## Kết quả chính (đã chạy thật)
| Bài toán / Bộ giải | Kết quả không kiểm soát / RK4 | Kết quả lịch tối ưu / Hình thang ẩn & Verlet |
|---|---|---|
| Pin EV 100 Ah, 320 A, 34°C (`examples/01_*`) | Tắt quạt: đỉnh `T_core = 265.2°C` (*Thermal Runaway*) | Đỉnh `T_core = 49.4°C`, đạt 90% SoC sau `26.17 phút`, quạt `10.87 Wh`, mất SEI `0.2978%` |
| Server cứng $\tau_{\text{die}} \approx 0.44\text{ s}$, bước $k = 5\text{ s}$ (`examples/02_*`) | `RK4 (k = 5 s)` mất ổn định (`PHÁT NỔ / NaN`) | `Hình thang ẩn + Newton (k = 5 s)`: `T_die = 82.08°C` (lệch `0.002°C` so với `k = 0.25 s`) |
| Server 24h từ `server_cpu_load_24h.csv`, $k = 30\text{ s}$ | Quạt cố định 25%: đỉnh `T_die = 114.0°C` | Đỉnh `T_die = 78.1°C`, quạt TB `34.59 W` (`830.11 Wh`), `0.0 phút` giảm xung |
| Van giảm áp nhiệt $m x'' = F(x)$, $k = 0.04\text{ s}, T = 500\text{ s}$ (`examples/03_*`) | `RK4`: cơ năng tụt `0.67949 → 0.43802 J` (`−35.54%`) | `Velocity Verlet`: cơ năng trong `[0.65667; 0.67949] J` (không trôi) |

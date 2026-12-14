# Hướng dẫn sử dụng Input & Xuất sản phẩm thực tế

## 1. Dữ liệu đầu vào (Input)

### A. Bài toán Pin xe điện (`--mode battery`)
Có thể truyền trực tiếp qua dòng lệnh hoặc qua file JSON như `data/ev_fast_charge_profile.json`:
- `capacity_ah`: Dung lượng cell/module (Ah), ví dụ `100.0`
- `charge_current_a`: Dòng sạc mong muốn (A), ví dụ `320.0`
- `ambient_c`: Nhiệt độ môi trường (°C), ví dụ `34.0`
- `max_fan_watts`: Công suất quạt/làm mát tối đa (W), ví dụ `22.0`
- `t_limit_c`: Ngưỡng nhiệt lõi an toàn (°C), ví dụ `52.0`

### B. Bài toán Làm mát Server (`--mode server`)
Chuẩn bị file CSV theo định dạng của `data/server_cpu_load_24h.csv`:
```csv
time_min,cpu_load_pct,ambient_c
0,18,23.5
780,100,31.0
```
- `time_min` (hoặc `time_s`): mốc thời gian
- `cpu_load_pct`: phần trăm tải CPU (0–100)
- `ambient_c`: nhiệt độ phòng máy (°C)

## 2. Chạy công cụ dòng lệnh (CLI)

### Lập lịch sạc nhanh pin xe điện
```bash
python examples/04_toi_uu_lich_sac_va_quat_cli.py \
  --mode battery \
  --capacity-ah 100 \
  --charge-current 320 \
  --ambient-c 34 \
  --fan-watts 22 \
  --t-limit-c 52 \
  --prefix my_ev_pack
```

### Lập lịch làm mát server từ CSV thực tế
```bash
python examples/04_toi_uu_lich_sac_va_quat_cli.py \
  --mode server \
  --csv data/server_cpu_load_24h.csv \
  --max-cpu-watts 420 \
  --fan-watts 60 \
  --t-limit-c 85 \
  --step 30 \
  --prefix my_server
```

## 3. Sản phẩm đầu ra (Output)

Mỗi lần chạy sẽ tạo 3 tệp trong `outputs/`:
1. `<prefix>_schedule.csv`: bảng lệnh điều khiển theo từng bước thời gian (`charge_current_a`, `fan_duty_pct`, `throttle_pct`, nhiệt độ dự báo `t_core_c` / `t_die_c`, trạng thái `status`).
2. `<prefix>_report.json`: đánh giá tổng hợp (`verdict`, nhiệt độ đỉnh, thời gian sạc, điện năng tiêu thụ quạt Wh, so sánh với phương án không kiểm soát).
3. `<prefix>_plot.png`: biểu đồ nhiệt độ & lịch điều khiển.

Ngoài ra, mở trực tiếp `thermal_dashboard.html` trên trình duyệt để kéo thanh trượt, nạp file CSV thật từ máy và tải lịch CSV tương ứng.

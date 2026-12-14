# Liên hệ kiến thức mục 7.6 với bài toán Quản lý nhiệt thực tế

Bảng đối chiếu trực tiếp từ tài liệu `7.6chinh` sang ứng dụng kỹ thuật:

| Kiến thức trong mục 7.6 | Áp dụng thực tế trong dự án | File tương ứng |
|---|---|---|
| 7.6 Hệ IVP $\mathbf{y}' = \mathbf{f}(t, \mathbf{y})$ | Hệ 4 biến Pin EV `(SoC, T_core, T_surf, c_SEI)` và hệ 3 biến Server `(T_die, T_sink, T_coolant)` | `ivp/models.py` |
| 7.6.1.1 Định luật tác dụng khối lượng | Phản ứng phân hủy lớp SEI theo Arrhenius sinh nhiệt dây chuyền (*Thermal Runaway*) | `ivp/models.py`, `examples/01_*` |
| 7.6.1.2 Định luật II Newton & hạ bậc | Van giảm áp làm mát $m x'' = F(t, x, x')$ hạ về hệ cấp 1 `(x, v)` | `ivp/models.py`, `examples/03_*` |
| 7.6.2 RK4 dạng vector (7.81) | Bộ giải đa dụng chính xác bậc 4 khi bước thời gian $k$ đủ nhỏ | `ivp/integrators.py` |
| 7.6.2 Hình thang ẩn + Newton–Jacobian (7.80) | Bắt buộc dùng cho mạng nhiệt Server *cứng* ($\tau_{\text{die}} \approx 0.44\text{ s}$) khi mô phỏng bước $k \ge 5\text{ s}$ | `ivp/integrators.py`, `examples/02_*` |
| 7.6.3 Velocity Verlet & sai số năng lượng/pha | Chứng minh bảo toàn cơ năng dài hạn của van nhiệt khi bỏ qua ma sát (1 lần tính lực/bước) | `examples/03_*` |

## Vì sao dự án thực tế cần Hình thang ẩn + Newton–Jacobian?

Trong giáo trình mục 7.6.2 (trang 307), tác giả lưu ý rằng phương pháp ẩn cho hệ IVP khó cài đặt hơn vì ở mỗi bước thời gian ta phải giải hệ phương trình phi tuyến bằng **phương pháp Newton**, cần tính **ma trận Jacobian** và giải hệ tuyến tính.

Ở bài toán **tản nhiệt máy chủ (Server CPU–Heatsink–Coolant)**:
- Chip silicon có nhiệt dung rất nhỏ ($C_{\text{die}} = 8\text{ J/K}$) nối với tản nhiệt ($R_{\text{ds}} = 0.055\text{ K/W}$), tạo hằng số thời gian cực nhanh $\tau_{\text{die}} \approx 0.44\text{ s}$.
- Trong khi đó, một ngày vận hành kéo dài $86\,400\text{ s}$. Nếu dùng RK4 với bước $k = 5\text{ s}$ hoặc $30\text{ s}$, giá trị $|k\lambda|$ vượt xa giới hạn ổn định ($\approx 2.785$) của RK4 và nghiệm phát nổ ngay.
- Bộ giải **Hình thang ẩn (7.80)** có tính ổn định tuyệt đối (**A-stable**) cho phương trình tuyến tính và ổn định rất tốt cho hệ phi tuyến thực tế, giúp chạy trọn vẹn 24 giờ chỉ với bước $k = 5\text{--}30\text{ s}$.

## Vì sao Velocity Verlet không dùng cho phương trình truyền nhiệt?

Velocity Verlet là bộ giải **symplectic** cho cơ hệ bảo toàn dạng $m y'' = F(y)$ (lực chỉ phụ thuộc vị trí). Phương trình truyền nhiệt là hệ tiêu tán cấp 1 có dòng nhiệt một chiều và phản ứng tỏa nhiệt không bảo toàn Hamiltonian. Do đó trong dự án này:
- **Truyền nhiệt / phản ứng hóa học** dùng **RK4** (bước nhỏ) và **Hình thang ẩn + Newton–Jacobian** (hệ cứng / bước lớn).
- **Cơ hệ van xả áp làm mát** ($m x'' = -k_1 x - k_3 x^3$) dùng **Velocity Verlet** cho chế độ dao động tự do bảo toàn năng lượng, và chuyển sang **Hình thang / RK4** khi có giảm chấn dầu & lực phụ thuộc thời gian.

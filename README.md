# PlantVision RTL — CNN Accelerator + VGA

**Trạng thái:** Giảng viên đã duyệt **hướng đề tài**; đặc tả kỹ thuật đang review, chưa khóa kiến trúc/dataset hoặc kết quả AI. **Chưa triển khai RTL.**

Đồ án môn Mạch số: thiết kế **phần cứng SystemVerilog** suy luận CNN phân loại ảnh bệnh lá cây; **VGA RTL 640×480** hiển thị ảnh, trạng thái và nhãn. Verilator/C++ chỉ làm harness nhận chân tín hiệu, **không tính CNN hay vẽ kết quả thay RTL**.

## Bố cục theo hướng dẫn của thầy Vinh

```text
plantvision-rtl/
├── README.md              # nhóm, phân công, PPA, cách chạy
├── Makefile               # make check / sim / synth / demo
├── rtl/
│   ├── common/            # shared CNN, VGA, bộ nhớ, giao diện
│   ├── pa1/               # phương án 1 MAC
│   └── pa2/               # phương án 4 MAC (cùng giao tiếp top)
├── tb/                    # tb_top.sv và tb_<module>.sv (người khác viết)
├── sim/                   # waveform/frames sinh ra, không commit
├── synth/reports/         # bảng diện tích, depth, toggle PA1/PA2
├── sw/harness/            # C++ Verilator virtual hardware
├── sw/model/              # Python golden model & lượng tử hóa
├── sw/scripts/            # kiểm tra repo, toggle_count.py, helper
├── data/                  # chỉ fixture synthetic/small licensed; không raw dataset
└── doc/                   # specification, design, AI/error log, report
```

**Quy tắc:** mọi thành viên đọc `doc/spec/PlantVision_RTL_SPEC_v0.3.md`, `CONTRIBUTING.md` và `AGENTS.md`. Không viết acceptance testbench cho chính module mình triển khai. Mọi code thay đổi qua PR và peer review; `main` protection được xác minh riêng trong GitHub Settings.

## Các lệnh đánh giá

- `make check`: kiểm tra cấu trúc và đặc tả **(không chứng minh RTL đúng)**.
- `make sim`, `make synth`, `make demo`: chưa triển khai; trả mã lỗi đến khi có bài chạy thật.

## Nguồn dữ liệu

PlantVillage và Cropped-PlantDoc chỉ được **đọc** từ dự án nghiên cứu Nông Lâm. Chỉ dùng lớp/nhãn đã được duyệt, xử lý leakage và nhóm cùng lá. **PlantDoc TEST không dùng cho train/tune/calibration**; không commit ảnh raw, checkpoints, model weights hoặc secrets.

## GitHub Issues

Ba vai trò: AI/Data + golden model; CNN RTL + hai phương án; VGA + tích hợp + PPA. Chưa gán username khi chưa có tài khoản chính xác.

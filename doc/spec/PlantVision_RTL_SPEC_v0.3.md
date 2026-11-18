# PLANTVISION RTL — SPECIFICATION v0.3 (TEAM REVIEW)

> **Teacher-approved topic, not yet a frozen hardware implementation.** This revision supersedes v0.2 for **directory layout and module organization**, while preserving the v0.2 numerical/timing/dataset requirements below. Approval does not imply measured accuracy, RTL verification PASS, or a frozen class mapping.

## Amendment v0.3 — repository layout required by the lecturer

The lecturer's photographed reference specifies `README.md`, `Makefile`, `rtl/pa1/`, `rtl/pa2/`, `tb/`, `sim/`, `synth/reports/`, `sw/harness/`, `sw/model/`, `sw/scripts/`, `data/`, and `doc/`.

| Path | PlantVision responsibility |
|---|---|
| `rtl/common/` | Shared synthesizeable CNN layer modules (Conv/ReLU/Pool/GAP/FC), VGA timing/renderer, interface and memory; design decision to keep common RTL outside both variants |
| `rtl/pa1/` | **PA1**: single-MAC CNN wrapper and synthesizable `top.sv` |
| `rtl/pa2/` | **PA2**: 4-MAC CNN wrapper and synthesizable `top.sv`, same top port contract as PA1 |
| `tb/` | Self-checking `tb_top.sv` / `tb_<module>.sv`, acceptance tests authored by another team member |
| `sim/` | Generated waveform, PPM/video, sim outputs (not committed) |
| `synth/reports/` | Measured area µm², cell/FF counts, logic depth, toggle/cycle evidence for both variants; reports committed only when generated/validated |
| `sw/harness/` | Verilator C++ harness: drives input and captures RGB/HSYNC/VSYNC; **cannot do AI computation or drawing on behalf of RTL** |
| `sw/model/` | Bit-exact Python reference, dataset selection and fixed-point quantization specification (raw data/weights not committed) |
| `sw/scripts/` | Fixture/check scripts, toggle_count.py, Yosys wrapper helpers |
| `data/` | Only small explicitly licensed/synthetic fixtures; never raw PlantVillage/PlantDoc/test data |
| `doc/` | Specification, block/timing diagrams, tests, PPA, AI & error log, final PDF |

**Logical vs physical naming:** Previous v0.2 mentions `rtl/cnn/`, `rtl/vga/` and `sw/`. These names describe *logical subsystems* only. The authoritative physical locations are now `rtl/common/`, `rtl/pa1/`, `rtl/pa2/` and the designated `sw/*/` subdirectories above. The same interface and functional output must hold for PA1 and PA2; their cycle latency may differ and must be verified/documented.

**Development and submission gates:** `make check` currently validates only scaffold/spec. `make sim`, `make synth`, and `make demo` intentionally fail until real RTL, synthesis and C++ harness exist. Do not claim functional PASS or PPA results based on scaffold CI. The group must implement these commands and submit measured evidence, a 12-chapter report, independent verification, and git history.

**Decision gates (still open):** D0 approved class mapping/splits and documented leaks; D1 reproducible 32×32 model pilot, signed INT8 scales/rounding/saturation, memory and handshake policy. Only then freeze spec v1.0. PlantDoc TEST is a sealed hold-out; Nông Lâm repository is read-only.

---

## Original engineering specification v0.2 (preserved for traceability)

# PLANTVISION RTL — ĐẶC TẢ KỸ THUẬT v0.2

**Tên đề xuất:** Thiết kế bộ tăng tốc suy luận CNN nhận diện tình trạng bệnh lá cây tích hợp hiển thị VGA bằng SystemVerilog  
**English:** PlantVision RTL — CNN Inference Accelerator with VGA Visualization  
**Ngày cập nhật:** 07/11/2026  
**Trạng thái:** **ĐÃ ĐƯỢC GIẢNG VIÊN DUYỆT VỀ HƯỚNG ĐỀ TÀI / SPEC CHƯA KHÓA**  
**Phạm vi:** Thiết kế RTL và mô phỏng phần cứng ảo; không chế tạo silicon, không yêu cầu FPGA.  
**Tài liệu nguồn:** Đề tài đồ án SystemVerilog (15 trang); repo Nông Lâm `README.md`, `DATA_SOURCES.md`, `AGENTS.md`, `CONTRIBUTING.md` (nhánh `main`, đọc ngày 07/11/2026).

---


## LỊCH SỬ THAY ĐỔI

| Phiên bản | Trạng thái | Nội dung |
|---|---|---|
| v0.1 | Draft | Đề xuất hệ thống Tiny CNN + VGA, 32×32 RGB, phân loại sơ bộ 2 lớp, PPA 1/4 MAC. |
| v0.2 | Hướng đề tài đã được giảng viên duyệt; spec còn draft kỹ thuật | Xác nhận phê duyệt ở mức chủ đề; bổ sung GitHub workflow, kiểm chứng chéo, Definition of Done và các gate dữ liệu/quantization. **Chưa tuyên bố đã khóa class mapping, kiến trúc hoặc accuracy.** |

## QUẢN LÝ THAY ĐỔI VÀ CỘNG TÁC

- Repo GitHub **riêng biệt**: `plantvision-rtl` (Private), không commit hoặc sửa trực tiếp repository nghiên cứu Nông Lâm.
- GitHub Issues chia theo **ba vai trò**: AI Data + golden model; CNN RTL core; VGA RTL + system integration/PPA. Chỉ giao người phụ trách sau khi nhóm cung cấp đúng GitHub usernames.
- Trên `main`: mong muốn yêu cầu Pull Request, ít nhất **01 reviewer khác tác giả**, toàn bộ thread resolved, CI pass, không force-push/delete; quy tắc chỉ được coi là **enforced** khi xác nhận từ GitHub (phụ thuộc gói tài khoản và quyền admin).
- Mỗi PR khai báo **mục tiêu, thay đổi, test đã chạy + log, rủi ro, AI sử dụng/AI sai ở đâu**. Không tự merge/bypass review. Người viết module không tự viết testbench nghiệm thu cho module đó.
- CI giai đoạn khởi tạo chỉ kiểm cấu trúc/spec và quét đường dẫn bị cấm; **không được nhận là kiểm thử CNN hoặc VGA**. Khi có RTL, mở rộng CI chạy `make sim`, sau đó `make synth` và `make demo` đúng quy trình thầy yêu cầu.
- Không commit raw images, model checkpoints/weights, bộ dữ liệu, ZIP nguồn, `.mem` sinh từ dữ liệu có bản quyền chưa xác minh. Tệp đã đủ điều kiện chia sẻ phải có nguồn/licensing rõ ràng.
- Điều kiện để **freeze v1.0**: chọn loài cây/lớp, kiểm tra mapping và leakage, chạy pilot offline có log, chốt số học bit-exact, tài nguyên/tốc độ mô phỏng và interface giữa CNN-VGA; review chung và xác nhận với giảng viên khi phạm vi thay đổi đáng kể.

## A. BẢN ĐẶC TẢ CÔ ĐỌNG — ĐỂ NHÓM VÀ THẦY THÔNG QUA

| Mục | Quyết định sơ bộ |
|---|---|
| Bài toán | Phân loại ảnh lá cây theo tình trạng bệnh bằng **CNN suy luận thực sự trên RTL**, kết hợp VGA để hiện ảnh đầu vào, nhãn kết quả và trạng thái xử lý. |
| Input | Ảnh RGB 32×32, 8 bit/kênh, nạp sẵn từ file `.mem` vào ROM/buffer mô phỏng; chọn ảnh bằng `sample_id`. |
| Nhãn baseline | **2 lớp trên cùng loài cây**: `HEALTHY` và `DISEASED` (tên crop/bệnh cụ thể **chưa chốt**; cần duyệt mapping và đủ mẫu). 3–4 lớp là mở rộng. |
| CNN dự kiến | Conv3×3 (4 filters) → ReLU → MaxPool2×2 → Conv3×3 (8 filters) → ReLU → Global Average Pool → FC(2) → Argmax. |
| Kiểu số | Input `uint8` chuyển về signed INT8 qua phép trừ 128; trọng số INT8; MAC tích lũy INT32; quy tắc requantization/rounding/saturation phải khóa trước khi viết RTL. |
| Cấu trúc tính toán | **Baseline 1 MAC tuần tự** dùng lại giữa các lớp; bản so sánh PPA: **4 MAC song song** (cùng mô hình/weights/input). |
| VGA | 640×480, RGB444; timing 800×525 pixel clocks, `hsync`/`vsync` active-low; 25 MHz pixel enable từ clock 50 MHz. |
| Giao tiếp nội bộ | CNN xuất `class_id`, `result_valid`, `busy`, `done` → thanh ghi kết quả → VGA pixel renderer; VGA không tự tính AI. |
| Demo | Chọn ảnh → START → hiện `PROCESSING` → CNN tính → hiện `HEALTHY/DISEASED` cùng ảnh nguồn. C++ chỉ ghi/hiển thị khung hình PPM từ chân VGA. |
| Kiểm chứng | Unit test + assertion + Python integer golden model khớp **từng lớp và từng bit**; check VGA timing, blanking, chuyển kết quả tại frame boundary. |
| PPA | Yosys/SKY130: area, cell, FF, logic depth; VCD transitions/cycle; cycles/image, throughput so 1 MAC vs 4 MAC và giải thích đánh đổi. |
| Dataset | Dùng nguồn PlantVillage color + Cropped-PlantDoc classification **chỉ đọc**; không thay đổi repo Nông Lâm hoặc raw dataset; PlantDoc test tuyệt đối không tham gia train/tuning. |
| Điều kiện mở dự án | Giảng viên đã duyệt hướng đề tài; nhóm còn cần xác minh nhãn hợp lệ, chống leakage và khả thi của mô hình 32×32 trước khi cố định kiến trúc. |

> **Định nghĩa hoàn thành bản V1.0:** `make sim`, `make synth`, `make demo` đều chạy sau giai đoạn RTL, synthesis và integration (chưa có tại v0.2); CNN RTL suy luận bằng toán số nguyên và khớp golden model; VGA dựng ảnh/nhãn dựa trên tín hiệu RTL; có bảng PPA hai phương án, log đo thật và báo cáo nguồn dữ liệu, độ chính xác thực nghiệm. Không khẳng định accuracy hoặc FPS khi chưa đo.

---

## B. MỤC TIÊU, PHẠM VI VÀ GIỚI HẠN

### B1. Mục tiêu chức năng

1. Nhận ảnh lá cây đã resize về RGB 32×32 và chọn mẫu từ kho ROM mô phỏng.
2. Thực hiện **toàn bộ chuỗi suy luận CNN trong SystemVerilog**: convolution, ReLU, pooling, global-average-pooling, fully connected, argmax; không để Python/C++ tính thay kết quả.
3. Xuất `class_id` và trạng thái `busy/done/result_valid` theo giao thức đã định.
4. Bộ VGA độc lập tạo `hsync`, `vsync`, RGB để hiển thị ảnh gốc phóng to, nhãn và tình trạng suy luận.
5. Phần mềm host chỉ điều khiển phím/chọn ảnh, cung cấp clock/reset, thu RGB/HSYNC/VSYNC thành ảnh PPM hoặc video.
6. Có self-checking testbench, golden model và số liệu so sánh kiến trúc để làm báo cáo PPA.

### B2. Ngoài phạm vi baseline

- Không huấn luyện CNN trong RTL; training và xuất weights được thực hiện offline bằng Python.
- Không YOLO detection, bounding box, xác định vị trí vết bệnh, segmentation, webcam thời gian thực hay FPGA vật lý.
- Không phải thiết kế CPU; controller CNN dùng FSM riêng.
- Không cam kết phân loại 38 lớp PlantVillage hoặc 28 lớp PlantDoc; không cam kết accuracy định lượng trước thí nghiệm.
- Không sửa, làm sạch, re-split hoặc đổi nhãn dataset Nông Lâm trong dự án RTL này.

## C. RÀNG BUỘC DỮ LIỆU VÀ KHOA HỌC

**Nguồn kiểm tra:** repo private `Zazaa0606/nong-lam-plant-disease-research`, các file `README.md`, `DATA_SOURCES.md`, `AGENTS.md`, `CONTRIBUTING.md` trên main.

1. PlantVillage sử dụng **color** làm dữ liệu gốc huấn luyện; bản **segmented không phải ảnh độc lập** khi tính số lượng mẫu. Giữ leaf-grouping và official split theo nguồn.
2. Cropped-PlantDoc classification có `train/` và `test/`; **PlantDoc test bị đóng băng**, không dùng cho train, fine-tune, augmentation, calibration, chọn class hoặc hyperparameters. Có thể đánh giá cuối sau khi khóa mô hình, theo quy trình được nhóm nghiên cứu cho phép.
3. Mapping dựa trên **loài cây + bệnh**, không dựa vào giống tên chuỗi. Trạng thái `REVIEW` phải tiếp tục REVIEW đến khi được duyệt; không tự cho rằng tập nhãn chung đã hoàn thành.
4. Ảnh raw không được sửa; audit ảnh trùng exact và gần trùng trước khi chốt train/validation; bất kỳ mẫu trùng xuyên split nào cần xử lý theo quy trình review đã duyệt.
5. Không đẩy raw image, bản ZIP, pretrained/model weights, secrets hoặc dữ liệu cá nhân lên repo Nông Lâm. Mọi artifact cho đồ án RTL đặt trong **workspace/repo riêng**, có license/provenance và chính sách phân phối rõ ràng.
6. **Gate D0 — cần xác minh:** có ít nhất hai lớp tương ứng *trong cùng loài cây* với nguồn ảnh đủ chất lượng; viết `dataset_selection_v1.yaml` kèm crop, class mapping, nguồn, hash manifest, split, seed, lý do. Nếu chưa thỏa mãn, chưa được gọi các nhãn là “đã chốt”.
7. Hệ thống phân loại là **demo nghiên cứu**, không phải công cụ chẩn đoán nông nghiệp đã được kiểm định.

## D. KIẾN TRÚC LOGIC ĐỀ XUẤT

```text
                  [Sample Select / Start]
                            |
               [Image ROM 32x32x3 RGB]
                   |                 |
            pixel stream         VGA read
                   v                 |
           +----------------+        |
           |  CNN CORE      |        |
           | MAC + FSM      |        |
           | Weight ROM     |        |
           | Feature Buffer |        |
           | Conv/ReLU/Pool  |        |
           | GAP/FC/Argmax  |        |
           +-------+--------+        |
                   |                 |
       class_id/result_valid/done    |
                   v                 v
             [Result Register]  [Image Buffer]
                   \                /
                    v              v
                  [VGA Pixel Renderer]
                           |
              [VGA Timing 640x480]
                           |
             RGB444 / HSYNC / VSYNC
                           |
               Verilator C++ host
                           |
                   PPM / video
```

### D1. Mô hình CNN tham chiếu (cần xác nhận sau pilot)

| Lớp | Input → Output | Phép tính |
|---|---|---|
| Input | 32×32×3 | RGB U8 chuyển S8 |
| Conv1 **same** 3×3, padding=1, 4 output channels | 32×32×3 → 32×32×4 | 32×32×4×27 = **110.592 MAC** |
| ReLU1 + MaxPool2×2, stride 2 | 32×32×4 → 16×16×4 | So sánh max |
| Conv2 **same** 3×3, padding=1, 8 output channels | 16×16×4 → 16×16×8 | 16×16×8×36 = **73.728 MAC** |
| ReLU2 + Global Average Pool | 16×16×8 → 8 | Tích lũy và chia 256 |
| Fully Connected + Argmax | 8 → 2 → 1 nhãn | **16 MAC**, chọn điểm lớn nhất |

Tổng phép nhân–cộng danh nghĩa (tính cả tap zero-padding, chưa tính điều khiển/memory/activation): **184.336 MAC mỗi ảnh**. Đây là cấu hình **SAME padding thống nhất với mã PyTorch được huấn luyện và Python INT8 reference**, thay thế bảng tính valid-convolution của bản nháp trước. Nếu controller bỏ qua tap padding có giá trị 0, số phép nhân thực thi có thể thấp hơn và phải đo riêng theo PA1/PA2. Các thông số này **chưa phải số chu kỳ thực đo hoặc cấu hình D1 được phê duyệt cuối cùng**.

### D2. Quy tắc số học cần khóa ở bước pilot

- Dữ liệu hình ảnh RGB `uint8[0..255]`; đưa vào toán CNN dưới dạng `int8 = uint8 - 128`.
- Trọng số `int8`, tích `int16`, MAC/bias `int32`; không để overflow im lặng.
- Requantization từng lớp sử dụng hệ số/shift **được cố định sau pilot**, làm tròn và saturation theo một quy tắc duy nhất trong Python golden và RTL.
- ReLU clip đầu ra âm về 0; pooling xử lý giá trị có dấu nhất quán; GAP có quy tắc chia nguyên đã khai báo.
- Mỗi output của từng layer được so bit-exact với Python, không dùng sai số float để che lỗi logic.
- Vì ảnh bệnh lá có thông tin màu quan trọng, ưu tiên **RGB** thay vì grayscale; 32×32 chỉ là mục tiêu tài nguyên, phải đánh giá mức giảm độ chính xác trước khi chốt.

### D3. Bộ nhớ

- Image ROM/buffer: 32×32×3 = **3072 byte/ảnh** (không nén); số mẫu demo mặc định tối đa 16, có thể stream/tải theo mẫu khi khởi tạo.
- Feature buffer và Weight ROM được tách độc lập; truy cập dữ liệu phải được định nghĩa chu kỳ có hiệu lực rõ ràng.
- Với ảnh đang hiển thị, chọn **snapshot ổn định** cho VGA; không thay nội dung giữa một frame. Có thể dùng hai bản ROM hoặc đọc hai cổng; lựa chọn cuối phải phản ánh đúng trong báo cáo diện tích.
- Khi tổng hợp ASIC bằng Yosys nếu ROM/RAM bị ánh xạ thành flip-flop/logic, phải báo cáo hạn chế này thay vì coi như SRAM macro thương mại.

## E. GIAO TIẾP TOP-LEVEL VÀ GIAO THỨC

### E1. Top-level `plantvision_top`

| Tín hiệu | Hướng | Rộng | Ý nghĩa |
|---|---|---:|---|
| `clk_50` | Input | 1 | Clock mô phỏng hệ thống danh nghĩa 50 MHz |
| `rst_n` | Input | 1 | Reset đồng bộ, tích cực mức thấp |
| `sample_id` | Input | 4 | Chỉ số 0–15 chọn ảnh demo (nếu kho mẫu ít hơn, chỉ số ngoài phạm vi bị từ chối) |
| `start` | Input | 1 | Xung 1 chu kỳ yêu cầu suy luận; chỉ được nhận khi `busy=0` |
| `busy` | Output | 1 | CNN đang xử lý mẫu |
| `done` | Output | 1 | Xung 1 chu kỳ ở lần hoàn tất |
| `result_valid` | Output | 1 | Kết quả đã có; giữ đến khi chấp nhận START mới/reset |
| `class_id` | Output | 1 | 0=`HEALTHY`, 1=`DISEASED`; chỉ có nghĩa khi `result_valid=1` |
| `vga_r`,`vga_g`,`vga_b` | Output | 4 mỗi kênh | RGB444 |
| `vga_hsync`,`vga_vsync` | Output | 1 mỗi tín hiệu | Đồng bộ VGA, tích cực mức thấp |

**Ngữ nghĩa giao dịch:**

1. Khi `rst_n=0` tại cạnh clock: xóa `busy/done/result_valid`, về trạng thái IDLE, ảnh/giao diện an toàn.
2. Khi `start=1` và `busy=0`, chốt `sample_id`, đặt `busy=1`, xóa `result_valid`; `start` trong lúc `busy=1` bị bỏ qua (không queue).
3. Khi xử lý xong: cập nhật `class_id`, `busy=0`, `done=1` trong **một** chu kỳ; `result_valid=1` giữ tới giao dịch mới.
4. VGA dùng bản snapshot của ảnh đang xử lý và kết quả **chỉ chốt sang vùng hiển thị tại đầu frame**, tránh rách hình/tên bệnh giữa frame.
5. Baseline dùng **một clock 50 MHz** và `pixel_ce` mỗi hai chu kỳ (`25 MHz` effective) để hạn chế CDC; CNN chạy theo `clk_50`.

### E2. Timing VGA

| Hạng mục | Ngang (pixel clocks) | Dọc (dòng) |
|---|---:|---:|
| Visible | 640 | 480 |
| Front porch | 16 | 10 |
| Sync pulse | 96 | 2 |
| Back porch | 48 | 33 |
| Tổng | **800** | **525** |

- `hsync=0` khi `h_count` nằm trong `[656,751]`; `vsync=0` khi `v_count` nằm trong `[490,491]`.
- Chỉ phát RGB khác 0 khi `h_count<640 && v_count<480`; mọi pixel ngoài vùng nhìn thấy có RGB = 0.
- Với 25,000,000 pixel clocks/s, refresh là **25.000.000 / (800×525) ≈ 59,52 Hz**, gần 60 Hz; nếu giảng viên yêu cầu 60,000 Hz chính xác, phải xem xét pixel clock khác.
- C++ chỉ đọc chân output mô phỏng để đóng khung PPM, không tự render nhãn bệnh bằng logic host.

### E3. VGA UI baseline

- Vùng trái: hiển thị ảnh RGB 32×32 phóng to (mỗi pixel thành khối vuông); có nhãn `INPUT`.
- Vùng phải: hiển thị chữ `PROCESSING`, `HEALTHY` hoặc `DISEASED` bằng ROM font pixel, hiển thị lớp khi `result_valid`.
- Vùng phụ: trạng thái `IDLE/BUSY/DONE`, mã ảnh; **không hiển thị “confidence %” khi chưa định nghĩa cách tính/hiệu chuẩn**.
- Khi lựa chọn ảnh ngoài phạm vi: hiện trạng thái lỗi, không đọc vùng nhớ bất hợp lệ.

## F. KIỂM CHỨNG VÀ TIÊU CHÍ NGHIỆM THU

| ID | Nội dung kiểm tra | Phương pháp / Điều kiện PASS |
|---|---|---|
| T01 | Reset & handshake | `busy/done/result_valid` đúng sau reset; START chỉ nhận khi idle |
| T02 | MAC số nguyên | Nhân dấu, cộng dồn, negative, zero, max/min, bias, saturation bit-exact |
| T03 | Conv1/Conv2 | So toàn bộ feature map với golden model trên các tensor biết trước và dữ liệu ngẫu nhiên có seed |
| T04 | ReLU/Pool/GAP/FC | So từng tensor; kiểm tra biên pooling, chia nguyên, argmax nếu hòa điểm |
| T05 | End-to-end CNN | Với tập demo cố định được duyệt: `class_id`, `done` và intermediate activations khớp Python |
| T06 | VGA timing | 800 pixel clocks/dòng, 525 dòng/frame, vị trí/độ rộng hsync/vsync, RGB=0 lúc blanking |
| T07 | VGA rendering | Sample pixel ảnh và glyph đối chiếu với renderer Python, không sửa nhãn tại giữa frame |
| T08 | Stress giao thức | Nhiều START khi busy, reset giữa suy luận, sample_id không hợp lệ, các ảnh liên tiếp |
| T09 | So sánh 1/4 MAC | Hai phương án cho **cùng output bit-exact**, chỉ khác chi phí/latency |
| T10 | Build sạch | `make sim`, `make synth`, `make demo` chạy trên môi trường Linux quy định |

**Định lượng AI (phải ghi số thật):** số ảnh mỗi lớp, confusion matrix, accuracy, macro-F1 trên tập hợp lệ; nguồn test ngoại miền chỉ đo sau khi freeze. Không đặt số accuracy đã đạt khi chưa có huấn luyện và kết quả thực nghiệm.

**Bằng chứng giao nộp:** log kiểm chứng, VCD/ảnh GTKWave chú thích, PNG/PPM từ VGA, script Python đối chiếu, mô hình CNN đã freeze và seed/provenance của bài thử, Yosys logs, bảng PPA và nhật ký lỗi.

## G. THÍ NGHIỆM PPA BẮT BUỘC ĐỀ XUẤT

**Hai biến thể kiến trúc cùng chức năng:**

- **A / Serial-1:** một MAC được dùng lại, các lớp/điểm ảnh tính tuần tự, trọng số và feature buffers chung.
- **B / Parallel-4:** bốn MAC chạy song song khi dataflow cho phép, cùng kiến trúc CNN, weights, ảnh và phép lượng tử hóa. Thực hiện lịch xử lý/băng thông dữ liệu đủ tương ứng; không mặc định nhanh hơn đúng 4×.

**Kịch bản đo:** cùng bộ ảnh demo được freeze, cùng clock và seed. Ghi diện tích tương đương SKY130 (µm²), cell count, FF, logic depth, số chu kỳ/ảnh, MAC/cycle hữu dụng, bit toggles/cycle từ VCD; nếu có STA thì báo thêm Fmax với điều kiện phân tích rõ. So sánh riêng phần CNN và VGA nếu synth được theo module.

**Giới hạn báo cáo:** Số bit đảo là proxy hoạt động chuyển mạch, **không phải công suất đo bằng W**. Cell-area từ Yosys+liberty không đồng nghĩa diện tích chip chế tạo hoặc năng lượng thật. Không so sánh hai kiến trúc nếu chức năng/weights/input chưa tương đương.

## H. CẤU TRÚC REPO MỚI (KHÔNG SỬA REPO NÔNG LÂM)

```text
plantvision-rtl/
├── spec/
│   ├── PlantVision_RTL_SPEC_v0.2.md
│   └── dataset_selection_v1.yaml       # chỉ tạo sau khi duyệt dữ liệu
├── rtl/
│   ├── plantvision_top.sv
│   ├── cnn/   (mac, conv, activation, pool, fc, controller)
│   └── vga/   (timing, renderer, font_rom)
├── tb/        (unit tests, system tests, assertions)
├── sw/        (quantization, golden model, Verilator C++ harness)
├── sim/       (tệp .mem demo tạo hợp lệ / kết quả PPM / VCD)
├── doc/       (block diagram, timing, PPA, reports)
└── Makefile   (sim, synth, demo)
```

Tệp ảnh raw, archive và weights được lấy/được tạo trong vùng làm việc không commit; chỉ phân phối những dữ liệu được phép và có nguồn gốc rõ. Các lệnh build không được phụ thuộc đường dẫn tuyệt đối trên máy cá nhân.

## I. LỘ TRÌNH, PHÂN VAI, GATE

| Gate | Phải có trước khi qua gate | Phụ trách chính |
|---|---|---|
| D0 — Feasibility | Thầy đã duyệt hướng đề; nhóm chốt 2 nhãn hợp lệ cùng crop, split/duplicate audit; pilot 32×32 chứng minh có tín hiệu học được | Nhóm + Data/AI |
| D1 — Spec freeze | I/O, rounding/saturation, timing, module ownership, kế hoạch TB | Cả nhóm |
| D2 — CNN RTL | MAC + conv + pool + FC tự kiểm, Python golden model bit-exact | RTL + Verification chéo |
| D3 — VGA RTL | 640×480 timing và renderer tạo frame PPM đúng, độc lập với CNN | VGA + Verification chéo |
| D4 — Integration | `start→busy→done`, snapshot, xem ảnh và nhãn trên VGA, nhiều ảnh liên tiếp | Integration |
| D5 — PPA/report | 1 MAC vs 4 MAC, Yosys/SKY130, VCD, kết quả AI freeze và báo cáo | Cả nhóm |

**Quy tắc phân vai:** Người viết một module không tự viết testbench cho chính module đó. Mọi thành viên phải giải thích được toàn bộ thiết kế khi vấn đáp. Ghi rõ AI hỗ trợ phần nào, sai ở đâu và nhóm phát hiện bằng test nào.

**Kế hoạch dự phòng:** Nếu sau review kiến trúc giảng viên yêu cầu điều chỉnh phạm vi, nhóm cập nhật spec có lịch sử thay đổi và phê duyệt trước khi sửa RTL; không tự coi CNN là thay thế hợp lệ. Nếu CNN pilot không đạt độ phân biệt cơ bản ở độ phân giải/tài nguyên được phép, điều chỉnh class/ảnh/kiến trúc rồi xin thống nhất lại phạm vi **trước** khi RTL hóa.

## J. VẤN ĐỀ CHƯA KHÓA / QUYẾT ĐỊNH CẦN DUYỆT

| Mã | Vấn đề | Trạng thái |
|---|---|---|
| O01 | Thầy có duyệt đề CNN+VGA ngoài danh sách? Tiêu chí PPA/thí nghiệm có cần điều chỉnh? | **ĐÃ DUYỆT HƯỚNG ĐỀ TÀI**; điều chỉnh tiêu chí kỹ thuật (nếu có) phải xác nhận trong spec freeze |
| O02 | Chọn loài cây và cặp nhãn `HEALTHY/DISEASED` nào có mapping đúng giữa hai nguồn? | **MỞ — dataset review** |
| O03 | Có đủ ảnh hợp lệ và tránh trùng xuyên split không? | **MỞ — audit** |
| O04 | RGB 32×32, hai lớp và kiến trúc Conv4/Conv8 có đủ chính xác không? | **MỞ — cần train/evaluate** |
| O05 | Hệ số scale, shift, saturation, bias/rounding cụ thể cho INT8? | **MỞ — sau QAT/pilot** |
| O06 | Số mẫu demo, bố trí font VGA, tùy chọn image memory 2-port hay snapshot? | **MỞ — quyết định implementation** |
| O07 | Chi tiết mapping bộ nhớ và cách synth ROM/RAM khi dùng Yosys/SKY130? | **MỞ — thử synthesis** |

---

**Quy tắc phiên bản:** v0.2 dùng để review nhóm/giảng viên; chưa cho phép nhận mọi thông số là final. Chỉ phát hành v1.0 sau khi giải quyết các quyết định **O02–O07** còn mở và có bản đặc tả timing số học, I/O nhất quán; chủ đề O01 đã được giảng viên duyệt.

---

## D1 addendum — INT8 numerical-contract candidate (2026-11-13; NOT FROZEN)

**Status:** Prototype verified in Python integer reference only; independent technical and human reviews pending. This addendum refines the candidate fixed-point rules but does not mark D0/D1 as frozen; the corrected SAME-padding geometry in section D1 above is the single current pilot architecture pending reviewer approval.

### Input and fixed-point semantics
- Input: RGB uint8, 32×32×3, RGB channel order. Exact signed centered integer `q_input = pixel - 128` (range −128…127); real scale `s_input = 1/128`, zero-point **0**.
- Conv1: kernel 3×3, stride 1, zero padding 1, weights [4,3,3,3]. Conv2: kernel 3×3, stride 1, zero padding 1, weights [8,4,3,3]. Shared signed INT8 symmetric weights `[-127,127]`, **per-layer** maximum-absolute calibration, zero-point 0.
- Bias: signed INT32, `q_bias = round_half_away(bias_fp32/(s_input_layer*s_weight_layer))`. MAC output: signed INT32, overflow must be checked and never silently wrapped. Reference implementation uses INT64 only to detect overflow.
- Post-conv: **ReLU before requantization**, scale of each post-ReLU activation calibrated using **PlantVillage TRAIN only**, `s_output = max(max_relu_train/127, 1e-12)`. Requantize to [0,127] with `M = round_half_away((s_input*s_weight/s_output)*2^24)`, `q_out = saturate_0_127(round_half_away(max(acc,0)*M/2^24))`. For hardware, multiplication width, overflow and rounding must be validated on representative edge cases.
- MaxPool: 2×2, stride 2, max over integer activations after Conv1. Conv2 output is 16×16; Global Average Pool: integer sum over 256 samples, divide with **round-half-away-from-zero** then saturate [0,127].
- FC: common symmetric INT8 weight scale across all output classes; INT32 bias and accumulator. Class ID is argmax of integer logits, ties choose the first class index.
- No calibration or hyperparameter selection is allowed on PlantDoc TEST or official PlantVillage TEST. Model training uses only group-isolated PV COLOR TRAIN, evaluation uses an internal PV TRAIN-derived validation split.

### Reproducible pilot measurement (single seed, not generalization evidence)
Command: `python sw/model/int8_pilot.py --research-root <local-read-only-NongLam> --seed 2026 --epochs 5 --batch-size 64 --learning-rate 0.003`.

- 2 classes: `tomato__healthy`, `tomato__early_blight`; 1,248 PV-train images and 311 leaf-group-disjoint internal PV validation images.
- Model: 426 trainable FLOAT32 parameters before offline quantization; 2× Conv3×3 (4/8 channels), ReLU, Pool, GAP, FC.
- FLOAT32 validation: accuracy **0.8360128617**, macro-F1 **0.8351881293**, confusion matrix `[[141,14],[37,119]]`.
- INT8 reference validation: accuracy **0.8520900322**, macro-F1 **0.8511280386**, confusion matrix `[[145,10],[36,120]]`; **7/311** predicted class IDs differ; agreement **97.7492%**. A single sample can flip while aggregate accuracy improves; do not infer systematic INT8 superiority.
- Train-only measured activation scales: Conv1 **0.0511776894096**, Conv2 **0.1709384017103**. Q24 multipliers: Conv1 **9206**, Conv2 **14487**. FC logit scale **0.00078186661594**.
- Measured using local Python 3.13.7, CPU, seed 2026, epochs 5. The pilot trains weights anew and does **not** store them or commit checkpoints.
- Candidate integer reference and 9 arithmetic unit tests are in `sw/model/int8_reference.py`, `sw/model/int8_pilot.py`, `sw/model/test_int8_reference.py`. **9/9 tests PASS locally.**

### D1 still-open gates
1. Guardian and independent human review of input centering, sign extension, zero-padding, bias, Q24 rounding and tie-breaking (including exact integer MAC expected output).
2. RTL testbench comparisons against integer reference over layer-level boundary/overflow cases; no RTL exists yet in this PR.
3. Freeze weight export format, memory order/latency and start/busy/done protocol for PA1 and PA2 before implementing datapath.
4. Re-check calibration robustness on independent train-only seeds and inspect missing leaf-group mapping/label QA. PlantDoc TEST remains sealed until the full protocol is frozen.
5. Actual Verilator/SystemVerilog simulation and SKY130 synthesis/PPA: **NOT RUN**.

**No data, raw imagery, model checkpoints or weights are committed to the GitHub repository.**

---

## D1/D2 implementation interface proposal — PA1 MAC and memory layout (2026-11-13; REVIEW REQUIRED)

This is an **implementation candidate**, NOT a final D1 freeze, teacher sign-off or acceptance test. It uses the TensorFlow/PyTorch-style convolution actually trained in `sw/model/tiny_cnn_pilot.py`; the original valid-convolution table from the earlier draft has been **replaced** in section D1 because it was incompatible with this trained model. Do not implement against the earlier valid 30→13 feature-map shapes without retraining and fresh numeric reference.

### Architecture alignment and nominal MAC count

| Layer | Input → output | Multiplications + accumulations per image, including padded-zero taps |
|---|---|---:|
| Conv1 **SAME**, kernel 3×3/pad 1, 4 filters | 32×32×3 → 32×32×4 | 32×32×4×27 = **110,592** |
| ReLU + MaxPool2×2 | 32×32×4 → 16×16×4 | no MAC |
| Conv2 **SAME**, kernel 3×3/pad 1, 8 filters | 16×16×4 → 16×16×8 | 16×16×8×36 = **73,728** |
| ReLU + GAP | 16×16×8 → 8 | 256-element integer reductions per channel, distinct from MACs |
| FC, 2 classes | 8 → 2 | **16** |

Total **184,336 nominal MACs per image**, if each padded tap is explicitly issued as a MAC with activation zero. If scheduling skips padded taps, count executed products and cycles separately and apply the same policy to PA1 and PA2. This is a **math estimate, not measured cycles/PPA**. The trained model is 426 float parameters before quantization: Conv1 108+4; Conv2 288+8; FC 16+2.

### Exact candidate ROM contents and addresses

- Input image: RGB U8 32×32×3, offline conversion to centered signed INT8 `value = RGB - 128`. Channel-major CHW layout: `A(c,y,x) = (c * H + y) * W + x`. Thus 3072 bytes for an image, first all R, then G, then B.
- Conv weight layout: `W(oc,ic,ky,kx) = ((oc*IN_C + ic)*3 + ky)*3 + kx`. Conv1 weights 108 signed 8-bit words, Conv2 weights 288 signed 8-bit words. For zero-padded coordinates the controller supplies an activation of zero; it does **not** access outside image RAM.
- FC weights: `FC(class,feature)=class*8 + feature`, 16 signed 8-bit words. Bias words: signed INT32 (4 + 8 + 2), one per output channel/neuron.
- Offline generated ROM files (not committed): `conv1_w8.mem`, `conv1_b32.mem`, `conv2_w8.mem`, `conv2_b32.mem`, `fc_w8.mem`, `fc_b32.mem`, `conv_q24_m32.mem`. Each line is one **lowercase, fixed-width, two's-complement hexadecimal** word, no `0x` prefix: 2 hex digits for INT8, 8 for INT32/Q24. For example, INT8 −1 → `ff`, −128 → `80`, INT32 −1 → `ffffffff`. Q24 file contains Conv1 multiplier then Conv2 multiplier.
- Export implementation: `sw/model/weight_rom_layout.py` with deterministic address/word format tests in `sw/model/test_weight_rom_layout.py`. The exporter will **reject output locations inside Git checkout**. Source image/weight artifacts, generated `.mem` files and any model checkpoints remain local and are excluded from Git.
- This is a **candidate one-word-per-address ROM**, not a claim that real SKY130 SRAM has been instantiated. Before PA1/PA2 PPA, decide the shared physical memories, ROM implementation and mux/address overhead, with both variants using identical assumptions.

### MAC operand and synchronous-memory handshake

The proposed RTL primitive `rtl/common/plantvision_mac_s8.sv` has ports `clk_50`, synchronous active-low `rst_n`, `clear_i`, signed `bias_i[31:0]`, `mac_valid_i`, signed `activation_i[7:0]`, signed `weight_i[7:0]`, signed `acc_o[31:0]`, `mac_valid_o`, `overflow_o`.

1. On rising edge with `rst_n=0`: reset accumulator, output valid and overflow. On `clear_i=1`: synchronously load `bias_i`, clear error and output valid; **clear takes priority** over `mac_valid_i`.
2. Each rising edge with `mac_valid_i=1` accepts one aligned activation/weight pair, forms signed INT16 product and accumulates in signed INT32. Updated accumulator and `mac_valid_o=1` are visible just after that edge. When valid is low, accumulator holds and output valid deasserts.
3. The unit flags signed overflow using an extra summation bit, saturates to signed INT32 min/max and holds sticky `overflow_o=1` until reset/clear. Subsequent ignored operand pairs **must not pulse `mac_valid_o`** while overflow is already sticky. Inference controller must **abort/discard** an overflowed output; no silent wraparound.
4. Weight and activation **registered synchronous ROM/RAM with one-cycle read latency are proposed**. The address generator presents addresses before rising edge N, operands become valid after edge N, and the controller sends the aligned pair to the MAC for sampling at edge N+1. The controller must handle bubbles and count only accepted `mac_valid_i` pulses; the MAC itself is not the address controller.
5. Bias preload occupies an edge before the first MAC for each output neuron. Convolution controller issues 27 taps (Conv1) or 36 taps (Conv2) per output, including padding zeros; PA2 uses four identical primitives with carefully aligned operands and same numerical order.
6. Per-layer requantization after the full accumulator follows the D1 Q24 policy above. ReLU, rounded division, maxpool, GAP, FC and argmax **are not implemented by this MAC primitive**.

### Verification status

- **PASS** (implementer smoke, Icarus Verilog 12 available at `C:\iverilog\bin` on Zazaa): module syntax/elaboration and 13 directed checks for reset, clear precedence, signed products, idle hold, positive/negative overflow and recovery.
- **PASS** (Python 3.13): 6/6 unit tests of signed ROM words, CHW/OIHW addresses, synthetic RGB conversion and guarded output paths.
- **NOT RUN / PENDING:** independently authored acceptance testbench, full convolution, cross-check vs all 311 INT8 validation predictions, Verilator flow, Yosys/SKY130 synthesis and PPA.
- Both PR #6 data gate and PR #8 numeric reference are **draft/unmerged**. This implementation PR is stacked on #8 and must not be merged independently.

---

## D2 PA1 convolution scheduler prototype — candidate, not frozen (2026-11-13)

Source files: `rtl/pa1/plantvision_conv_pa1.sv` (SystemVerilog),
`sw/scripts/pa1_conv_smoke.py` (implementer-authored synthetic smoke).
The existing `rtl/common/plantvision_mac_s8.sv` is reused unchanged.

- **Scope:** Conv3×3, stride 1, SAME zero-padding for any legal `IN_W`,
  `IN_H`, `IN_C`, `OUT_C`; one signed INT8×INT8 MAC operation per accepted
  tap, signed INT32 pre-ReLU accumulator. **This is a raw conv scheduler only**:
  no Q24 requantization, ReLU, MaxPool, GAP, FC, ROM content, end-to-end CNN
  top or VGA integration yet.
- **Memory:** three independent registered one-cycle read ports
  (`act_req_o/act_addr_o/act_data_i`,
  `weight_req_o/weight_addr_o/weight_data_i`,
  `bias_req_o/bias_addr_o/bias_data_i`). Address is sampled on rising edge N;
  returned data is valid after edge N, and used by MAC on edge N+1. Idle gaps
  and pad taps are explicitly issued, so no out-of-bounds activation request.
- **Tensor layout:** activation `(ic*IN_H+y)*IN_W+x`; convolution weight
  `((oc*IN_C+ic)*3+ky)*3+kx`, bias `oc`; output accumulator address
  `(oc*IN_H+y)*IN_W+x` (all row-major per channel).
- **Command:** one-cycle `start_i` only accepted while idle, `busy_o` high
  while calculating, `done_o` a single-cycle pulse at final output
  acceptance or an overflow abort, and `error_o` sticky on overflow until
  next start/reset. `out_valid_o`, `out_addr_o`, `out_acc_o` stay stable
  until `out_ready_i` acknowledges the word. `start_i` while busy is ignored.
  Reset is synchronous active-low; a reset mid-transaction discards progress.
- **Control:** bias load before each output dot product; 27 taps/output
  for Conv1 or 36 taps/output for Conv2, including padded zeros. This initial
  controller is intentionally serialized and does **not** claim optimal
  throughput. Address requests may not be treated as asynchronous ROM reads.
- **Actual developer-run Icarus smoke (synthetic seed data only):** 7/7 cases
  PASS: 4×3×2→2; 1×1×1→1; 4×4×1→2; explicit INT32 overflow abort;
  reset mid-inference/restart; Conv1 32×32×3→4 with 4096 accumulators;
  Conv2 16×16×4→8 with 2048 accumulators. Every output was compared to a
  separately calculated signed-integer Python convolution. Includes known
  padding, output backpressure stability and start-while-busy pulses.
- **Cycle observations under this smoke harness' deterministic stalls:** Conv1
  346,117 50-MHz clock ticks; Conv2 228,968 ticks. These are **simulated
  controller cycles under artificial backpressure**, not synthesizer timing,
  actual FPGA speed, power, physical ASIC PPA, or a whole-CNN latency claim.
- **Verification limits:** The generated SV bench is written by the same
  implementer and therefore **does not satisfy independently authored RTL
  acceptance requirements**. Full CNN Python INT8-vs-RTL bit-exact comparison,
  synthesis/area/logic depth, actual SRAM mapping, PA2 and VGA: **NOT RUN**.

Do not freeze D1/D2 until group technical review settles memory latency,
interfaces, overflow handling and the downstream fixed-point requantization.

---

## D2 continuation — Conv1 ReLU/Q24, feature buffer and MaxPool (candidate, 2026-11-17)

**Status:** Implementer-authored SystemVerilog and synthetic reference testing only.
This section extends the D1/D2 proposal and does **not** freeze numerical or
memory contracts or demonstrate complete CNN/VGA hardware acceptance.

- `rtl/common/plantvision_relu_q24.sv` implements combinational signed INT32
  accumulator + strictly positive signed INT32 Q24 multiplier:
  `q = min(127, floor((max(acc, 0) * M + 2^23) / 2^24))`. Negative or zero
  accumulators return zero. Non-positive multipliers are rejected; multiplication
  and rounding use signed INT64, avoiding overflow for the supported 32-bit
  operand domain.
- `rtl/pa1/plantvision_conv1_pool_pa1.sv` instantiates the existing one-MAC
  SAME-padded convolution controller and stores each accepted quantized byte in
  a full-size, channel-major **post-ReLU feature buffer** (32×32×4 = 4096 bytes
  for Conv1). Only after all convolutions finish does it read four spatial
  neighbors sequentially, max-pool each 2×2 tile and write a channel-major
  16×16×4 = **1024-byte pool buffer**. Both are candidate inferred memories;
  RAM/FF implementation cost and port arbitration remain unmeasured.
- The existing input activation/weight/bias requests remain **registered
  synchronous one-cycle memory interfaces**, not asynchronous reads. Pool
  output is a valid/ready stream and is stable during backpressure; the
  pool buffer also exposes a synchronous read port. `pooled_complete_o`
  stays set only after all pooled outputs have been accepted. On reset,
  new start, bad multiplier or INT32 accumulation overflow, old buffer
  contents must **not** be treated as valid results; errors abort the run.
- A single Q24 multiplier is latched at accepted START, so software cannot
  silently change scale halfway through inference. The testbench checks
  multiplier changes while busy, reset mid-operation, busy START pulses,
  overflow abort, invalid coefficient, stable output under backpressure,
  zero padding, and one-cycle pool buffer readback.
- **Verified developer smoke:** 98 Q24 signed boundary/random vectors and
  10 synthetic end-to-end conv/postprocess/pooling cases PASS against
  independent integer Python arithmetic. Conv1 dimensions produce
  1024/1024 exact pool outputs; 16×16×4→8 dimensions produce 512/512.
  The scalar oracle is separately checked against
  `sw/model/int8_reference.py` using PyTorch on seeded tensors.
  These tests do not establish independent reviewer acceptance.
- **Measured simulation cycle counts** with synthetic stalls: Conv1 + pool
  355,041 cycles (32×32×3→4); 16×16×4→8 232,823 cycles under this serialized
  implementation. They are not measured Yosys PPA, true wall-clock latency,
  actual ASIC SRAM configuration, PA2 throughput, or neural network accuracy.
- **Remaining:** independent acceptance testbench, D0/D1 approvals, feature
  buffer implementation/PPA review, full Conv2/GAP/FC/Argmax chaining, native
  trained quantized weight ROM integration, VGA and end-to-end bit-exact model
  comparison.

---

## D2 PA1 full CNN integration candidate (2026-11-17, NOT FROZEN)

Implementation: rtl/pa1/plantvision_tiny_cnn_pa1.sv. This remains a two-class INT8 inference datapath prototype and NOT the final VGA demo, independently accepted design, or D0/D1 freeze.

- Dataflow: centered RGB8 CHW image -> serialized Conv1 SAME -> ReLU/Q24 -> CHW 2x2 MaxPool -> internal one-cycle synchronous pool RAM -> serialized Conv2 SAME -> ReLU/Q24 -> per-channel integer GAP -> signed FC -> two-class Argmax. Separate registered one-cycle ROM inputs supply both convolution coefficient/bias layers and FC weights/bias.
- Conv2 outputs unsigned-nonnegative INT8 [0,127] activations in OC/Y/X order. GAP accumulates each entire spatial channel and rounds its nonnegative sum/area half away from zero, then stores INT8 [0,127] into a register bank for FC. For the 32x32 model, Conv2 spatial area is 16x16=256.
- FC reuses the signed INT8xINT8/INT32 MAC primitive with weight address class*C2 + channel and bias address class. Signed INT32 overflow aborts without publishing invalid scores. Class1 wins only when score1 > score0; ties select class0.
- Both Q24 coefficients are latched on accepted START. Start while busy is ignored. Busy stays high through Conv1, Conv2, GAP and FC; done is one cycle on completion or abort. result_valid/class/scores persist until a new START or synchronous reset. Error clears result_valid.
- Default architecture: image 32x32, C0=3, C1=4, C2=8, two output classes. Other small positive even spatial dimensions and positive channel counts were tested synthetically. Physical SRAM mapping and inter-port arbitration are still UNVERIFIED.
- Implementer-authored synthetic RTL/Python smoke: sw/scripts/pa1_full_cnn_smoke.py. All 14/14 Icarus scenarios PASS: two independent full-resolution 32x32 synthetic images; deterministic scores of both classes and final class bit agree exactly with scalar Python and existing sw/model/int8_reference.py integer_predict(). Other scenarios exercise class-0 tie, class-1 win, reset during Conv1, repeat START without reset, changed coefficient inputs, busy START pulses, invalid Q24, and INT32 overflow aborts in Conv1, Conv2 and FC.
- Full-size synthetic simulations reported 580,673 clock cycles per inference with zero external ROM wait states. This is simulation-only and cannot be used as actual measured silicon/FPGA frequency, power, area or overall VGA performance.
- Limitations: independently authored hardware acceptance TB, verified trained CNN weight ROM images, complete PlantVision demo/VGA, Verilator, Yosys/SKY130 PPA, D0/D1 approval, and PA2 4-MAC comparison are NOT RUN. PlantVillage official TEST and PlantDoc TEST were NOT used in these tests. PR must remain Draft pending review.

### P3 follow-up: GAP accumulator width and parameter contract (2026-11-17)

The previous candidate used a fixed unsigned 32-bit GAP sum and 32-bit
half-away rounding addition. The revised plantvision_tiny_cnn_pa1.sv
derives GAP_SUM_W = ceil(log2(127*GAP_SIZE + floor(GAP_SIZE/2) + 1))
from a **64-bit unsigned elaboration constant**. gap_sum, gap_sum_next
and gap_rounded all have this width. This prevents accidental truncation
of the nonnegative 0..127 activation sum plus the rounding offset for the
supported parameter domain. GAP_SIZE=(IMG_W/2)*(IMG_H/2).

The **explicitly supported provisional parameter range** is even positive
2 <= IMG_W, IMG_H <= 128 and 1 <= C0, C1, C2 <= 32. Unsupported
parameters trigger an elaborated simulation $fatal rather than giving
incorrect arithmetic; actual synthesizer/silicon capacity for shapes other
than the 32x32 pilot has NOT been measured. This is a hardware candidate
contract, not a promise of 128x128 FPGA implementation.

Synthetic parameter-edge test in sw/scripts/pa1_gap_parameter_smoke.py
checks minimum 2x2 GAP (7-bit sum), default 32x32 (15-bit sum), maximum
128x128 (19-bit sum) including last activation value 127 and rounding,
plus rejection of an out-of-range width, height, odd dimensions, and
too many channels. Seven developer-authored parameter test cases PASS
under Icarus; independent RTL acceptance and D0/D1/D2 freeze remain open.

## D2 PA1 TRAIN-only quantized ROM replay (2026-11-17, PROVISIONAL)

The dataset-gated pilot can be trained and exported without committing any
image, trained checkpoint, or ROM source artifact to Git. A local-only
integration script is sw/scripts/pa1_train_rom_replay.py.

Reproduction command (run from repository; use a fresh output directory
outside BOTH repositories):
python sw/scripts/pa1_train_rom_replay.py --research-root <NongLam-root> --output-dir <private-temp-dir> --epochs 5 --batch-size 64 --seed 2026 --iverilog <iverilog-path>

- Data Gate filters PlantVillage COLOR official TRAIN into safe leaf-group
  subsets. The script trains on TRAIN only, calibrates INT8 on TRAIN only,
  and replays exactly one selected TRAIN-derived 32x32 centered RGB sample.
  The internal-validation portion is excluded entirely from replay.
  Official PlantVillage TEST and PlantDoc TEST are NOT accessed or scored.
- A new quantized TinyCNN is trained from scratch using the same model
  architecture and seed (five pilot epochs by default). There was no
  committed, frozen, reviewed checkpoint. The training is a **provisional
  technical pilot** pending D0/D1, not an approved production model or an
  accuracy result.
- weight_rom_layout.build_rom_images emits conv1/conv2/FC signed INT8
  weights, signed INT32 biases and two Q24 coefficients in canonical
  fixed-width one-word-per-line hex layout.
  A TRAIN-derived 32x32 centered CHW INT8 input ROM is also created.
  The script calls the preexisting PA1 module with the actual exported
  ROMs and compares both signed FC scores and the class bit with the
  existing PyTorch integer_predict() golden. All outputs stay in a fresh
  private directory outside the checkouts; never commit ROMs, test image
  values, generated testbench, compiled RTL, or any trained model artifact.
- Reproducibility evidence is saved beside the exported ROMs in a local
  provisional_replay_manifest.json, including data-scope declaration,
  seed, epochs, class mapping, count, Q24 coefficients, both signed scores,
  and SHA256 for each generated ROM. The source file path is hashed
  rather than exposing a source filename in the manifest.
- On the 2026-11-17 local Zazaa TRAIN-only 5-epoch run, the Data Gate
  selected 1,248 TRAIN and 311 reserved internal-val images (the latter
  were **not used**). The one TRAIN-derived input yielded signed scores
  **1318 and -31, predicted class 0**, with the PA1 RTL matching the
  integer_predict() result exactly in **580,673 synthetic-clock cycles**
  under a one-cycle registered ROM protocol. This is one replay case,
  not accuracy, generalization, independent TB acceptance or hardware PPA.
- The script itself creates its score-checking bench and is therefore
  **not independent verification**. A separate reviewer must author and
  run a testbench from the signed ROM/manifest contract without copying
  the generator, and review D0/D1 before considering D2 acceptance.

## D2 provenance and failed-ROM replay follow-up (2026-11-18, Draft)

Guardian PR #13 review identified missing source-provenance and replay-failure
traceability. The TRAIN-only pilot exporter now records an atomic status
manifest **before** it starts training/ROM generation and updates this file
at each stage. It refuses to advertise a reproducible PASS when the
PlantVision Git checkout contains uncommitted changes.

- The provisional manifest uses schema version 2. It fingerprints the four
  read-only Data Gate inputs from the existing gate report:
  dataset_manifest.csv, shared_classes.csv,
  train_side_exclusion_review_manifest.csv and
  leaf_grouping/leaf-map.json.
- It also stores deterministic SHA-256 digests of selected TRAIN sample IDs,
  separately selected internal validation IDs and the TRAIN leaf-group IDs.
  To detect unchanged filenames with modified contents, it hashes the bytes
  of the actual **selected TRAIN images only** into an aggregate digest.
  The internal validation images and all official TEST images remain unread.
  No file paths or image bytes are copied into the manifest.
- Source/tool evidence includes Git revision, clean-worktree flag, current
  exporter SHA, individual code dependency hashes, Python/NumPy/PyTorch
  versions, Icarus version and runtime/platform details. The replay reruns
  Data Gate selection and hashes selected TRAIN contents after completing
  Icarus; any drift prevents a PASS.
- An atomic manifest status is written as IN_PROGRESS before any data
  selection and updated after Data Gate selection and ROM export. A failed
  training, export, Icarus compile, score check or input-drift validation
  writes FAILED with the failing stage, error type and hashes of any ROM
  files already present. The exception still propagates and the CLI exits
  nonzero; a failed run cannot be counted as PASS. Private partial ROMs
  remain only in the dedicated local output folder for audit and are not
  committed or automatically retried/overwritten.
- The CI suite tests selection/content drift and failure-status logic
  using synthetic fixtures. This provenance work strengthens reproducibility
  but **does not** freeze D0/D1, prove trained-model generalization, satisfy
  independent HUMAN acceptance or measure VGA/PPA.

## PA1 make sim and generic Yosys synthesis (2026-11-18, NOT SKY130 PPA)

The repository top-level Makefile now exposes the actual RTL verification
and generic synthesis entrypoints, to be used from the repository root:

- make sim: compile/run the separately AI-authored SystemVerilog self-check
  for both 4x4 (C0/C1/C2 2/2/3) and nominal 32x32 (3/4/8) configurations.
  Icarus Verilog -g2012, 1-cycle registered ROM response, signed Q24,
  Conv1/MaxPool/Conv2/GAP/FC class scores and directed reset/overflow/error
  cases are tested. This requires no private TRAIN or TEST files.
- make sim-small: only the fast 4x4 configuration, for quick development.
- make synth: run Yosys generic mapped logic synthesis for nominal 32x32
  PA1, flatten the hierarchy, count gate and FF primitives, and report
  non-physical ltp -noff logic depth; persist the exact Yosys script,
  complete stdout log, and JSON status in ignored build/synth.
- make synth-sky130: explicitly requires SKY130_LIB pointing to the
  instructor-approved typical-corner Liberty cell library (.lib). Only then
  run dfflibmap/abc/stat -liberty. Without that specific file this
  target intentionally FAILS and never invents an area figure.
- make demo: still NOT IMPLEMENTED; VGA and the Verilator C++ framebuffer
  driver remain separate future work.

Tools detected on Ubuntu 24.04 WSL2 (Zazaa): Icarus 12, Yosys 0.33,
Verilator 5.020. Windows native Icarus was also verified. The PA1 FC
MAC port now uses an explicit signed 8-bit net for variable-indexed
gap_data; this has the same signed numerical interpretation as the
previous $signed(...) cast but avoids a Yosys 0.33 frontend assertion
during read_verilog. Both independent simulations must continue to PASS.

**Local generic baseline (nominal 32x32, PA1 single-MAC design):**
- Generic Yosys synth -flatten -noabc (NOT SKY130 cell mapping).
- Total generic cells after flatten/optimization: **113,001**.
- Generic DFF/SDFF family primitives: **41,430**.
- Yosys ltp -noff maximum logic depth: **71 levels**.
- The large inferred Conv1 postprocessing/pool buffer currently turns
  into generic flip-flops/multiplexers; macro SRAM mapping is NOT proven.
  These are candidate logic counts and are not FPGA LUTs or silicon area.
- SKY130 µm² area, accurate Fmax/25 MHz or 50 MHz timing, VCD-switching
  activity and dynamic power: **NOT MEASURED**. Library/STA and equal
  PA1-vs-PA2 stimulus remain pending. No manufacturing claim.
- Only PA1 is present; the required **1-MAC versus 4-MAC PPA comparison**
  cannot be stated before PA2 exists and is tested with the same workload.

For grading, generic synthesis alone does NOT fulfill the instructor's
mapped SKY130 PPA. The group must supply the identical Liberty file,
complete the mapped flow, compare against PA2, and integrate VGA before
declaring final design/demo acceptance. Independent human review and
D0/D1/D2 approvals remain open.

### SKY130 mapped-report integrity gate (Guardian PR #15 P2 follow-up)

The previous make synth-sky130 flow could mark PASS after reading a
positive cell count even if stat -liberty omitted the top-level
Chip area for module line. This is now explicitly invalid.

For a successful optional SKY130 mapped run, the synthesis wrapper requires:

- A real readable Liberty library with a sky130 typical (tt) corner in
  the *declared library identity*, plus an explicit standard-cell catalog.
  The filename alone cannot override a declared fast (ff) corner.
- SHA-256, canonical input path, byte length and declared cell catalog
  recorded in the generated report for later human provenance review.
  This is evidence of the file used, **not proof of instructor approval**.
- Yosys's final cell total must be positive; the cell-type listing must
  sum exactly to the reported total and contain **only cell names present
  in the supplied Liberty**. Remaining generic FF/logic cells block PASS.
- A Chip area for module record must identify the **exact normalized top
  module name** and its area must be finite and strictly positive.
  A module with a matching name suffix is not accepted. Missing, zero,
  negative, NaN or infinite area is a FAILED mapped report even when
  Yosys exited successfully.
- On any failed validation, the wrapper exits nonzero and preserves a
  JSON report with status FAILED and diagnostic. It does not claim area.
  Generic make synth remains allowed to report no physical area at all.

Regression tests include a Yosys-like log with a valid mapped cell
count but no area, incomplete mappings, invalid area values, a declared
ff corner hidden under a tt filename, and a non-top module area. This
closes the specific **false-PASS reporting mechanism** but does not
by itself deliver actual SKY130 mapped results, static timing analysis,
power, PA2 4-MAC comparison or VGA integration. Those still require
a reviewed suitable PVT library, defined constraints and implementation.

## PA1 Conv1 streaming 2x2 MaxPool memory optimization (2026-11-18, Draft)

The original PA1 Conv1 postprocessing stored the **entire**
32x32x4 = 4096 byte post-ReLU feature map, then read every four
feature values in a separate 2x2 MaxPool pass and stored a second
16x16x4 = 1024-byte pooled map. Yosys lowered these arrays into
generic FF/MUX logic, costing ~41k generic FF primitives in the
flattened nominal PA1.

The revised candidate eliminates **feature_mem[4096]** and computes
the same 2x2 maxima **as accepted Conv1 outputs arrive in CHW
(channel, row, column) order**:
- For an even column, latch the first of two horizontally adjacent
  quantized unsigned activations into one 8-bit register.
- For an odd column, take max(first, second). During an even row,
  retain this in a POOL_W-entry byte row-max buffer (16x8 = 128 bits
  in the 32x32 default). During an odd row, compare to the
  corresponding previous-row maximum and write the completed
  pooled output into the original CHW pooled RAM at sequential
  address; advance the write address only on odd row/column.
- After Conv1 reports normal completion, replay the pooled RAM
  through the existing pool_valid/pool_ready/pool_addr/pool_data
  interface. The replay uses one synchronous read state and holds
  its result under backpressure. The original synchronous
  pool_read_req/addr/data port to Conv2 is **unchanged**. Buffer data
  becomes valid externally only after pooled_complete_o.
- Reset and new accepted START clear row/column and pooled write
  counters. The pipeline still aborts on invalid Q24 or MAC overflow
  and preserves the prior error/result-valid transaction behavior.
- There is **no additional image or private ROM source**. This
  optimization does not modify the algorithm, weights, Q24 scale,
  2-class decision rule, nor the Conv2/FC datapath. It relies on
  the existing Conv1 contract that outputs are accepted sequentially
  in CHW order, with no holes in the output address stream. A new
  simulation-only CHW assertion checks every accepted Conv1 out_addr
  against its expected sequential index and checks the exact accepted
  output count before a successful conv_done. It is disabled for Yosys
  with the SYNTHESIS define and adds no synthesized register/cell.

**Reproducible generic Yosys baseline (nominal PA1 32x32 3→4→8):**

| Measure | Before (PR15 exact baseline) | Streaming candidate |
| --- | ---: | ---: |
| Flattened generic cells (no ABC) | 113001 | 38781 |
| Generic FF-family primitives | 41430 | 8795 |
| Longest topological combinational path (ltp -noff) | 71 | 73 |

This represents **65.7% fewer generic cells** and **78.8% fewer
generic flip-flop primitives**. The logical path depth increased
by 2 levels, so no claim of improved Fmax is made. The remaining
16x16x4 pooled memory is still represented by generic FFs in this
Yosys configuration: SRAM/FPGA block memory mapping is not yet
validated. The new CI nominal synthesis gate enforces a margin
of fewer than 60000 generic cells and fewer than 20000 FF cells
to catch regression to a full feature buffer, not to claim physical
resource availability.

**RTL functional evidence:** separately AI-authored self-checking
testbench runs at 4x4 and 32x32 with nine scenarios each (Conv1,
Pool, Conv2, GAP, signed FC, tie, reset and overflow). The
implementer smoke runs 10 Conv1 pool cases including 32x32 and
14 full CNN cases including two 32x32 scalar/PyTorch golden
comparisons. The baseline and streaming implementation classify
the same vectors with identical scores; simulation transaction
cycle counts may differ because pool computation is overlapped
with Conv1. Neither AI-authored test, generic synthesis proxy,
nor the resource count constitutes independent human D2, mapped
SKY130 PPA, PA2 4-MAC comparison or VGA acceptance.

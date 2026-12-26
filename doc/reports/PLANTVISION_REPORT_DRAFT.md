# PlantVision RTL — Báo cáo kỹ thuật dự thảo
**Môn Mạch số | 23/12/2026 | Chưa nghiệm thu V1.0**

Bố cục 12 chương là đề xuất từ đặc tả v0.3 và hồ sơ kiểm thử. Mốc RTL được đối chiếu là PR #23, commit `c4484fbc32cf113990ab95eb1e0bdaa90116c43e`; nghiệm thu ROM trained được báo cáo tại PR #24, commit `4ea5db326e9ec6f9f95d12044e789761b4115cdd` (chỉ thêm verifier/testbench). Đây là cập nhật hồ sơ dựa trên các lần chạy đã ghi nhận, không phải lần chạy mô phỏng/PPA mới. Không thay thế mẫu báo cáo của giảng viên; chưa điền thông tin thành viên hoặc chữ ký nghiệm thu chưa xác nhận.

## Chương 1. Đặt vấn đề và mục tiêu
Thiết kế phần cứng số suy luận CNN nhỏ trên ảnh lá 32×32 RGB, phân biệt HEALTHY và DISEASED, hiển thị ảnh và kết quả qua VGA. Mục tiêu là kiểm chứng số học nguyên, điều khiển tuần tự, tổ chức bộ nhớ và đánh đổi giữa 1 MAC và 4 MAC. Không huấn luyện trên RTL; không tuyên bố khả năng chẩn đoán nông nghiệp thực tế. Giảng viên đã duyệt hướng đề tài, chưa đồng nghĩa phê duyệt mọi quyết định kỹ thuật.

## Chương 2. Yêu cầu và phạm vi
Đặc tả E1–E3: clock 50 MHz, reset đồng bộ mức thấp, START một chu kỳ, sample_id 4 bit, busy/done/error/result_valid/class_id và hai score signed INT32. START khi busy bị bỏ qua; START hợp lệ mới hoặc reset xóa hiệu lực của kết quả trước. ID ngoài phạm vi hoàn thành với error, không khởi động CNN hoặc đọc ROM và che kết quả cũ. VGA 640×480 RGB444, đồng bộ mức thấp, snapshot đầu frame. Prototype dùng ROM ảnh và model ngoài bất biến; chưa tích hợp SRAM vật lý, camera hoặc mạch analog VGA. C++ chỉ cấp ROM và thu chân tín hiệu.

## Chương 3. Dữ liệu và đánh giá mô hình
Pilot tomato__healthy (class 0) và tomato__early_blight (class 1) từ PlantVillage COLOR official TRAIN, seed 2026. Data gate chọn 1.248 ảnh huấn luyện (620/628) và 311 ảnh internal validation (155/156), tách theo nhóm lá. Pilot 5 epoch, batch 64. INT8 reference: 265/311 đúng, accuracy 85,21%, macro-F1 85,11%; confusion matrix (hàng nhãn thật, cột dự đoán) [[145,10],[36,120]]. Đây là validation nội bộ, không phải TEST độc lập. Không đánh giá PlantDoc hoặc PlantVillage official TEST trước freeze. Manifest riêng lưu metadata, selection và content hash. Model chưa được nhóm freeze; dữ liệu và weights ngoài Git.

## Chương 4. Kiến trúc CNN
CHW 3×32×32 → Conv1 3×3 SAME 4×32×32 → ReLU/Q24 → MaxPool 2×2 4×16×16 → Conv2 3×3 SAME 8×16×16 → ReLU/Q24 → GAP 8 giá trị → FC 2 score → Argmax. Tổng 412 weights (108+288+16), 14 bias (4+8+2), hai hệ số Q24. MAC danh nghĩa 184.336/ảnh; số tích không thuộc padding theo hình học 173.760. MAC không đồng nhất với chu kỳ. Argmax hòa điểm chọn class 0.

## Chương 5. Số học fixed-point và ROM
Pixel U8 chuyển signed INT8 bằng pixel−128. Weight S8 đối xứng, bias và accumulator INT32; RTL và verifier scalar của Long kiểm tra overflow theo thứ tự cộng dồn, không im lặng wrap. ReLU/quantization: q=min(127,floor((max(acc,0)*M+2^23)/2^24)), M dương, tích trung gian đủ rộng. Pilot M=9206 và 14487. GAP nominal (sum+128)/256. FC giữ score nguyên, không diễn giải thành confidence %. ROM ngoài CHW/OIHW, phản hồi một chu kỳ cho CNN. Hợp đồng vẫn cần D1 phê duyệt: Python reference vector hóa hiện kiểm tra tổng cuối, trong khi RTL yêu cầu phát hiện cả prefix overflow rồi triệt tiêu; chính sách scale khi toàn bộ weights bằng 0 cũng chưa chốt. Không dùng kết quả hai mẫu TRAIN để suy ra đã kiểm chứng đủ các biên số học.

## Chương 6. Thiết kế RTL và điều khiển
PA1 tích lũy tuần tự; PA2 xử lý bốn tap song song khi phù hợp. Controller đọc ROM, điều phối Conv1, Pool, Conv2, GAP và FC; done một chu kỳ. CNN e22f47e: banked pool 4 bank, shared Conv và Q24, FSM rút gọn, parallel prefix giữ kiểm tra overflow, thanh ghi định tuyến lớp và mask ROM. Bank=(9*c+3*y+x)%4 tránh xung đột nhóm bốn tap hợp lệ theo hình học đã kiểm tra. Phân biệt tối ưu RTL với sửa fanout trên netlist sau mapping.

Tại c4484fb, cùng module `plantvision_top` chọn PA1/PA2 qua tham số `CNN_LANES=1/4`. Cổng ROM ảnh và conv weights có bốn lane 8 bit; ở PA1 chỉ lane 0 hoạt động, request và address của lane 1–3 buộc 0. Hai biến thể dùng chung START, reset, sample ID, scores, trạng thái, VGA và hợp đồng ROM đồng bộ (địa chỉ/request N, dữ liệu được chốt để xử lý ở N+1); RGB lookup cho VGA là tổ hợp. Đây là tương đương giao diện chức năng, không phải bằng chứng SRAM/ROM nhiều cổng vật lý hoặc chi phí của chúng. Dung lượng dữ liệu logic: 3.072 byte mỗi ảnh CHW, 412 byte weights + 56 byte biases + 8 byte Q24 = 476 byte model, chưa tính banking/replication hoặc bản RGB hiển thị.

Luồng điều khiển: START hợp lệ → chốt sample ID, BUSY → đọc ROM/MAC/Pool/GAP/FC → DONE một chu kỳ, RESULT_VALID + score/class → chốt ảnh và trạng thái hiển thị tại raster wrap → RGB/HSYNC/VSYNC từ VGA RTL.

## Chương 7. VGA và giao diện
Raster 800×525, visible 640×480, hsync thấp 656..751, vsync thấp 490..491; pixel enable 25 MHz từ 50 MHz, refresh khoảng 59,52 Hz. RGB blanking bằng 0. Ảnh phóng 10× thành 320×320. Snapshot trạng thái ở raster wrap; frame PROCESSING cho ca ngắn; thanh trạng thái không che ảnh. Phiên bản E3 thêm INPUT, IDLE/BUSY/DONE/ERR và mã ảnh bằng RTL font. Icarus standalone 5 frame PASS, 26.250 pixel chữ và 512.000 pixel ảnh khớp; thử mã 00, 15 và invalid. Không chèn chữ bằng C++.

## Chương 8. Tích hợp hệ thống và demo
plantvision_top chốt CNN sample ID khi nhận START; VGA sample ID/valid chốt cùng trạng thái ở đầu frame. Invalid ID không gọi CNN/đọc ROM; reset xóa kết quả. C++ cấp ROM và thu RGB thành PPM, không tính CNN hoặc vẽ nhãn thay RTL. Nhiều job trước khi cập nhật màn hình có thể gộp thành job mới nhất; demo đợi frame kết quả trước khi gửi mẫu tiếp theo. Chính sách display coalescing và bộ nhớ ngoài cần nhóm phê duyệt.

Kết quả tại c4484fb: developer demo trên cả PA1/PA2 PASS synthetic và hai mẫu PlantVillage TRAIN dùng chung ROM trained; Long xác nhận lại bằng verifier độc lập về triển khai ở PR #24 (AI-assisted, chưa human review chính thức):

| Mẫu TRAIN | Python scalar | PA1 | PA2 | Nhãn VGA |
|---|---|---|---|---|
| Healthy | (1318, −31) | (1318, −31) | (1318, −31) | HEALTHY |
| Early blight | (−312, 1255) | (−312, 1255) | (−312, 1255) | DISEASED |

START→DONE: PA1 573.501 chu kỳ, PA2 114.749 chu kỳ (không tính bốn chu kỳ giữ kết quả của smoke cũ). Với Verilator, 11 frame mỗi biến thể, gồm START khi busy, invalid ID, reset giữa chừng và retry. Báo cáo Long xác nhận 6 capture kết quả/recovery khớp từng byte theo từng mẫu, kiểm tra riêng 102.400 pixel vùng ảnh và 2.100 pixel nhãn trên mỗi capture.

## Chương 9. Phương pháp và kết quả kiểm chứng
Tại PR #24, Long báo cáo kiểm tra hash 27/27 tệp bàn giao và RGB→CHW 3.072 giá trị mỗi mẫu. Verifier Python scalar tính từ ROM và ảnh, không lấy đáp án báo cáo làm đầu vào. Testbench Icarus kiểm tra từng vị trí Conv1 (4.096 accumulator/activation), Pool (1.024), Conv2 (2.048 accumulator/activation), GAP (8), score và class trong cả 4 lượt chạy (2 mẫu × 2 biến thể). PASS 4/4. Kiểm tra âm: lật một bit kỳ vọng Conv1 hoặc sửa một byte vùng ảnh/chữ bị phát hiện. Đây là nghiệm thu độc lập về triển khai trên phạm vi hai mẫu, không phải kết quả accuracy trên dữ liệu mới hay phê duyệt chính thức D2–D4.

Các lần chạy của Long trên c4484fb: `make check` 8/8 policy, `make sim`, `make sim-pa2-independent` (13 ca, 14.688 kiểm tra), `make sim-pa2-conv4`, `make sim-pa2-pool`, `make synth` (generic PA1), `make demo` và Python VGA timing 6/6 đều báo PASS. GitHub checks #23 và #24 được Long báo 16/16 thành công; CI synthetic không thay thế ROM trained local. Trước đó có gate-level zero-delay Verilator trên candidate CNN, không suy ra four-state/SDF, formal equivalence hay physical signoff.

T02/T03/T04/T09 còn cần Long so khớp chính sách all-zero weight scale và kiểm chứng có hệ thống prefix overflow/cancellation giữa PA1/PA2 (đặc biệt Conv2, FC). Đã có các ca directed overflow ở baseline, không yêu cầu chạy lại ca đã có nếu bằng chứng phù hợp. Các gate D0–D5 vẫn cần quyết định và human review.

## Chương 10. PPA và đánh đổi
So sánh chính dùng cùng full-system `plantvision_top` tại c4484fb, Yosys 0.33 / OpenSTA 2.0.17, SKY130HD TT 25°C/1,8 V, cùng clock lý tưởng 20 ns và IO constraints. Các netlist được buffer theo cùng chính sách; external ROM nằm ngoài mapping.

| Chỉ số (full-system, pre-layout) | PA1 | PA2 |
|---|---:|---:|
| Chu kỳ START→DONE/ảnh | 573.501 | 114.749 |
| Latency tại 50 MHz (ms) | 11,47002 | 2,29498 |
| Buffered cell count | 46.943 | 39.741 |
| Buffered Liberty area (µm²) | 436.143,296 | 419.083,184 |
| WNS setup 20 ns | +1,83 ns | +0,27 ns |
| TNS | 0 | 0 |
| Vectorless power (activity 0,10; mW) | 64,234 | 73,815 |
| Mean input-VCD-informed power (mW) | 83,94346 | 163,5473 |
| Mean estimated energy/ảnh (mJ) | 0,962833 | 0,375338 |

PA2 nhanh 4,998 lần tại cùng clock, ước lượng công suất trong khoảng START→DONE cao hơn khoảng 94,8% nhưng năng lượng/ảnh thấp hơn khoảng 61,0% (E=P×t). WNS dương và TNS=0 là kết quả STA pre-layout với clock lý tưởng, không phải Fmax/thời gian đo trên FPGA/ASIC.

Công suất input-VCD-informed: hai mẫu TRAIN như Chương 8, 4 lượt replay, 282 bit input không phải clock được tính toggle/duty theo trace rồi annotate vào OpenSTA bằng set_power_activity; hoạt động bên trong suy ra xác suất, không phải gate-level VCD đầy đủ. Vectorless và input-VCD-informed là hai phương pháp khác nhau, không trộn số liệu. Năng lượng chỉ từ START đến DONE, loại trừ ROM ngoài, ký sinh sau layout, clock tree và năng lượng toàn frame VGA. Kết quả CNN-only gốc/PA2 tối ưu 13/12 và generic count là mốc lịch sử khác phạm vi, không dùng thay cho bảng full-system (xem [bảng PPA trong bản 13/12](https://github.com/Zazaa0606/plantvision-rtl/blob/c4484fbc32cf113990ab95eb1e0bdaa90116c43e/doc/reports/PLANTVISION_REPORT_DRAFT.md)). D5 chưa physical signoff; chưa đo công suất phần cứng thực.

## Chương 11. Build, bàn giao và nhật ký lỗi
Mốc source đã kiểm chứng: c4484fb (PR #23), test độc lập về triển khai: 4ea5db3 (PR #24, không sửa RTL). Công cụ báo cáo WSL Ubuntu 24.04, Python 3.12.3, Icarus 12.0, Verilator 5.020, Yosys 0.33. Lệnh tái lập synthetic theo báo cáo:

```sh
make check
make sim
make sim-pa2-independent
make sim-pa2-conv4
make sim-pa2-pool
make synth
make demo
python3 -m unittest discover -s sw/model -p test_vga_timing.py -v
python3 sw/scripts/run_system_demo.py --variant pa1 --output build/system_demo_pa1
python3 sw/scripts/run_system_demo.py --variant pa2 --output build/system_demo_pa2
```

Với ROM trained đã được phép truy cập, chạy hai biến thể với `--fixtures <private-fixtures>` và output riêng PA1/PA2 ngoài Git. Trên PR #24, chạy `python3 sw/scripts/verify_trained_system.py --fixtures <private-fixtures> --runs <private-output>` (thêm `--rtl-root <clean-c4484fb>` nếu cần). Không commit ROM, ảnh, capture, trace hoặc dữ liệu riêng. Xem AI_ERROR_LOG.md. Các lệnh trên được ghi lại từ bằng chứng, không phải lần chạy mới khi cập nhật báo cáo này.

Chuỗi review ứng viên tại 23/12: #6 → #8 → #9–#18 → #20–#23 → #24; #4/#5/#7/#19 là các nhánh song song, phải đối chiếu phần đã được tiếp nhận trước khi quyết định xử lý để tránh merge trùng. #22 đã tích hợp các file policy/VGA timing reference của phạm vi #4/#5; #21 thay luồng VGA-only bằng demo CNN→VGA. Không tự đóng hoặc merge PR nào; chọn nhánh đưa về main sau khi nhóm review và gate đã đạt.

## Chương 12. Kết luận và phần chưa nghiệm thu
Prototype đã chứng minh CNN INT8 RTL + VGA với pilot và 2 mẫu TRAIN tạm thời trên cả PA1/PA2, qua developer demo và báo cáo nghiệm thu triển khai độc lập của Long. Không tuyên bố model accuracy từ hai mẫu hoặc khả năng chẩn đoán thực tế. Trạng thái: D0/D1 chưa freeze (mapping/split/duplicate audit, model/numerical contract), review D2–D4 chưa phê duyệt chính thức (gồm ROM/snapshot policy, formal human review), D5 mới có pre-layout STA và công suất ước lượng. Hoàn tất zero-weight scale và ordered overflow/cancellation, review PR #24, đối chiếu nhánh song song và phê duyệt của nhóm trước Spec V1.0/merge. Không thay đổi spec gốc, không tuyên bố FPGA/ASIC/physical signoff.

## Hồ sơ tham chiếu cục bộ
- doc/spec/PlantVision_RTL_SPEC_v0.3.md và doc/design/SYSTEM_DEMO_EXPERIMENT.md
- D:/PlantVision_Handoff_20261213/PPA_Comparison_20261213.md
- HANDOFF_INDEX.json; SYSTEM_DEMO_FINAL_20261213.json; TRAINED_MODEL_HANDOFF_20261213.md; SYSTEM_UI_E3_20261213.json; evidence ZIP có manifest.
- [Issue #1: trained-ROM independent replay của Long](https://github.com/Zazaa0606/plantvision-rtl/issues/1#issuecomment-7957329847); [PR #24](https://github.com/Zazaa0606/plantvision-rtl/pull/24); [các điểm còn thiếu](https://github.com/Zazaa0606/plantvision-rtl/issues/1#issuecomment-7990462598).
- [PR #23: common top, full-system developer evidence](https://github.com/Zazaa0606/plantvision-rtl/pull/23#issuecomment-7752505936); [input-VCD-informed PPA](https://github.com/Zazaa0606/plantvision-rtl/pull/23#issuecomment-7752819160).
- [Issue #2](https://github.com/Zazaa0606/plantvision-rtl/issues/2) CNN/PPA; [Issue #3](https://github.com/Zazaa0606/plantvision-rtl/issues/3) VGA/integration. Báo cáo PASS theo phạm vi không phải formal approval.

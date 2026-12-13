# PlantVision RTL — Báo cáo kỹ thuật dự thảo
**Môn Mạch số | 13/12/2026 | Chưa nghiệm thu V1.0**

Bố cục 12 chương là đề xuất từ đặc tả v0.3 và hồ sơ kiểm thử. Không thay thế mẫu báo cáo của giảng viên; chưa điền thông tin thành viên hoặc chữ ký nghiệm thu chưa xác nhận.

## Chương 1. Đặt vấn đề và mục tiêu
Thiết kế phần cứng số suy luận CNN nhỏ trên ảnh lá 32×32 RGB, phân biệt HEALTHY và DISEASED, hiển thị ảnh và kết quả qua VGA. Mục tiêu là kiểm chứng số học nguyên, điều khiển tuần tự, tổ chức bộ nhớ và đánh đổi giữa 1 MAC và 4 MAC. Không huấn luyện trên RTL; không tuyên bố khả năng chẩn đoán nông nghiệp thực tế. Giảng viên đã duyệt hướng đề tài, chưa đồng nghĩa phê duyệt mọi quyết định kỹ thuật.

## Chương 2. Yêu cầu và phạm vi
Đặc tả E1–E3: clock 50 MHz, reset đồng bộ mức thấp, START một chu kỳ, sample_id 4 bit, busy/done/result_valid/class_id. START khi busy bị bỏ qua; kết quả giữ đến START hợp lệ/reset; ID ngoài phạm vi báo lỗi. VGA 640×480 RGB444, đồng bộ mức thấp, snapshot đầu frame. Prototype dùng ROM ảnh và model ngoài bất biến; chưa tích hợp SRAM vật lý, camera hoặc mạch analog VGA. C++ chỉ cấp ROM và thu chân tín hiệu.

## Chương 3. Dữ liệu và đánh giá mô hình
Pilot tomato__healthy (class 0) và tomato__early_blight (class 1) từ PlantVillage COLOR official TRAIN, seed 2026. Data gate chọn 1.248 ảnh huấn luyện (620/628) và 311 ảnh internal validation (155/156), tách theo nhóm lá. Pilot 5 epoch, batch 64. INT8 reference: 265/311 đúng, accuracy 85,21%, macro-F1 85,11%; confusion matrix (hàng nhãn thật, cột dự đoán) [[145,10],[36,120]]. Đây là validation nội bộ, không phải TEST độc lập. Không đánh giá PlantDoc hoặc PlantVillage official TEST trước freeze. Manifest riêng lưu metadata, selection và content hash. Model chưa được nhóm freeze; dữ liệu và weights ngoài Git.

## Chương 4. Kiến trúc CNN
CHW 3×32×32 → Conv1 3×3 SAME 4×32×32 → ReLU/Q24 → MaxPool 2×2 4×16×16 → Conv2 3×3 SAME 8×16×16 → ReLU/Q24 → GAP 8 giá trị → FC 2 score → Argmax. Tổng 412 weights (108+288+16), 14 bias (4+8+2), hai hệ số Q24. MAC danh nghĩa 184.336/ảnh; số tích không thuộc padding theo hình học 173.760. MAC không đồng nhất với chu kỳ. Argmax hòa điểm chọn class 0.

## Chương 5. Số học fixed-point và ROM
Pixel U8 chuyển signed INT8 bằng pixel−128. Weight S8 đối xứng, bias và accumulator INT32; kiểm tra overflow theo thứ tự cộng dồn, không im lặng wrap. ReLU/quantization: q=min(127,floor((max(acc,0)*M+2^23)/2^24)), M dương, tích trung gian đủ rộng. Pilot M=9206 và 14487. GAP nominal (sum+128)/256. FC giữ score nguyên, không diễn giải thành confidence %. ROM ngoài CHW/OIHW, phản hồi một chu kỳ cho CNN. Hợp đồng vẫn cần D1 phê duyệt.

## Chương 6. Thiết kế RTL và điều khiển
PA1 tích lũy tuần tự; PA2 xử lý bốn tap song song khi phù hợp. Controller đọc ROM, điều phối Conv1, Pool, Conv2, GAP và FC; done một chu kỳ. CNN e22f47e: banked pool 4 bank, shared Conv và Q24, FSM rút gọn, parallel prefix giữ kiểm tra overflow, thanh ghi định tuyến lớp và mask ROM. Bank=(9*c+3*y+x)%4 tránh xung đột nhóm bốn tap hợp lệ theo hình học đã kiểm tra. Phân biệt tối ưu RTL với sửa fanout trên netlist sau mapping.

## Chương 7. VGA và giao diện
Raster 800×525, visible 640×480, hsync thấp 656..751, vsync thấp 490..491; pixel enable 25 MHz từ 50 MHz, refresh khoảng 59,52 Hz. RGB blanking bằng 0. Ảnh phóng 10× thành 320×320. Snapshot trạng thái ở raster wrap; frame PROCESSING cho ca ngắn; thanh trạng thái không che ảnh. Phiên bản E3 thêm INPUT, IDLE/BUSY/DONE/ERR và mã ảnh bằng RTL font. Icarus standalone 5 frame PASS, 26.250 pixel chữ và 512.000 pixel ảnh khớp; thử mã 00, 15 và invalid. Không chèn chữ bằng C++.

## Chương 8. Tích hợp hệ thống và demo
plantvision_top chốt CNN sample ID khi nhận START; VGA sample ID/valid chốt cùng trạng thái ở đầu frame. Invalid ID không gọi CNN/đọc ROM; reset xóa kết quả. C++ cấp ROM và thu RGB thành PPM. Commit 47923d1: synthetic và ảnh thật PASS 11 frame mỗi lượt, busy START, invalid ID, reset và retry. Hai ảnh TRAIN chung weights: 1318,−31/class0 và −312,1255/class1. START→DONE 114.749 chu kỳ (smoke cũ 114.753 gồm bốn chu kỳ giữ kết quả). Hai frame kết quả khớp Icarus–Verilator. Nhiều job trước khi cập nhật màn hình có thể gộp thành job mới nhất; chính sách cần review. Revision E3 mới đã elaboration và standalone PASS, chưa rerun combined demo.

## Chương 9. Phương pháp và kết quả kiểm chứng
Python unit 64/64 PASS; regression CNN hiện có 13 ca/14.688 checks; developer smoke 14/14. Có bằng chứng từng phần T01–T10: reset/handshake, số học, layer, CNN synthetic/ảnh TRAIN, VGA raster/glyph, stress, PA1/PA2 và build. Gate-level Icarus invalid scale PASS nhưng full case timeout; custom two-state PASS hai synthetic; Verilator zero-delay PASS hai ảnh TRAIN trên đúng netlist SKY130. Không suy ra four-state/SDF/formal equivalence. Sáu VCD synthetic PASS. Developer runs không thay thế independent acceptance; T05 cần tập demo được duyệt và kiểm tra intermediate activation. D0–D5 còn review.

## Chương 10. PPA và đánh đổi
Cùng nominal CNN và SKY130HD TT 25°C/1,8 V, external ROM ngoài mapping.
| Chỉ số | PA1 | PA2 gốc | PA2 tối ưu |
|---|---:|---:|---:|
| Chu kỳ smoke/ảnh | 573505 | 161857 | 114753 |
| Mapped cells | 44249 | 97572 | 36099 |
| FF | 8795 | 8818 | 8737 |
| Độ sâu mapped | 71 | 80 | 74 |
| Tổng Liberty area µm² | 418631,50 | 659466,23 | 419897,72 |
| WNS setup 20ns | -243,25 | -119,07 | +0,78 |
| Bit flips/trace cycle | 56,18 | 90,31 | 168,39 |
Bản tối ưu nhanh khoảng 5 lần PA1 tại cùng clock giả định; PA1/PA2 gốc không đạt STA 50 MHz nên không coi là throughput silicon. Liberty area giảm 36,33% so PA2 gốc, gần bằng PA1. RTL VCD flips/ảnh tăng khoảng 32% so PA2 gốc, giảm khoảng 40% so PA1; độ phủ tín hiệu khác nhau, không phải công suất. Vectorless OpenSTA activity 0,01/0,10/0,20: 38,67/66,60/97,65 mW cho ứng viên, chỉ ước lượng. CNN prelayout WNS +0,78 ns, TNS 0, clock ideal, chưa CTS/RC. System 47923d1 generic 34.642 cells, VGA 1.776, depth 168, trước bổ sung E3; không gán cho revision UI. Mapped STA toàn hệ thống chưa đo.

## Chương 11. Build, bàn giao và nhật ký lỗi
Trên 47923d1, make check, make sim (PA1 hiện có), make synth (PA1 generic), make demo trên Linux/WSL đều thành công. Demo mặc định sinh synthetic; DEMO_FIXTURES trỏ ROM local chung model. Hồ sơ Git bundle, patch, log, JSON và SHA-256; không commit dữ liệu riêng. Xem AI_ERROR_LOG.md. GitHub thiếu quyền push; không tự merge hoặc bỏ qua review. Revision UI cần chạy lại demo và tổng hợp khi WSL hoạt động.

## Chương 12. Kết luận và phần chưa nghiệm thu
Prototype chứng minh CNN INT8 RTL + VGA với pilot và hai ảnh thật. E3 standalone Icarus PASS, top-level và legacy wrapper elaboration PASS. Chưa freeze D0/D1/model, chưa independent acceptance D2–D5. Cần nhóm xác nhận O02–O07, data/model, ROM contract, kiểm chứng chéo Long/Phương, quyền push/PR và báo cáo chính thức. Không tuyên bố full-system timing hoặc physical signoff. Đặc tả gốc giữ nguyên.

## Hồ sơ tham chiếu cục bộ
- doc/spec/PlantVision_RTL_SPEC_v0.3.md và doc/design/SYSTEM_DEMO_EXPERIMENT.md
- D:/PlantVision_Handoff_20261213/PPA_Comparison_20261213.md
- HANDOFF_INDEX.json; SYSTEM_DEMO_FINAL_20261213.json; TRAINED_MODEL_HANDOFF_20261213.md; SYSTEM_UI_E3_20261213.json; evidence ZIP có manifest.
- GitHub Issue #1 dữ liệu/verification, #2 CNN/PPA, #3 VGA/integration. Comment là bằng chứng developer, không phải approval.

# Nhật ký AI và lỗi — 13/12/2026
| Phát hiện | Bằng chứng / xử lý | Giới hạn |
|---|---|---|
| Pool sao chép đường đọc lớn | Banked memory, audit conflict và regression | ROM vật lý chưa chốt |
| Prefix overflow có thể bị triệt tiêu | Kiểm tra từng prefix 33 bit, regression overflow/underflow | Review độc lập |
| Critical fanout và Q24 | STA, buffer tree, structural collapse, register phase/mask; CNN WNS +0,78 ns | TT prelayout, không signoff |
| Icarus gate full timeout | Invalid scale PASS; custom và Verilator two-state PASS | Không four-state/SDF/formal |
| Bộ đếm ROM khởi tạo FF=1 thừa một lượt đọc FC | Loại lượt trước reset khỏi counter inference, rerun PASS | Không sửa RTL |
| VGA đổi màu giữa frame | Probe tái hiện; snapshot frame, 6-frame developer probe PASS | Nhánh thử nghiệm |
| Thanh trạng thái che ảnh | Dời xuống y430; 102400 image pixel checks/frame PASS | Không che ảnh |
| C++ VGA-only nhận class từ host | Top và harness kết hợp dùng class RTL; 11 frame PASS | Hai mẫu cố định, ROM ngoài bất biến |
| Phép chia tọa độ 32 bit | Thu hẹp độ rộng, 3 PPM khớp, generic VGA 19982→1776 | Số trước UI E3 |
| Thiếu INPUT/trạng thái phụ/mã ảnh | Bổ sung font; Icarus đầu tiên timeout 180s; tách coordinate decode/glyph lookup; rerun PASS 5 frame, 26250 glyph pixels + 512000 image pixels | Chưa rerun combined make demo ở revision UI |
| PowerShell pipeline làm hỏng tiếng Việt | Kiểm tra tiêu đề thất bại; ghi lại bằng Unicode escape và kiểm tra đủ 12 chương | Tài liệu dự thảo |
| E: mất kết nối nhiều lần | Giữ artifact tại D:, không sửa VHD | WSL/STA bị chặn khi ổ vắng |
| Git push thiếu xác thực | CLI fail, connector 403; verified local bundle, user action đã ghi | Không PR/merge |

AI hỗ trợ thiết kế thử nghiệm, script developer, phân tích log và tài liệu. Không tự viết acceptance testbench cho module mình triển khai, không thay chữ ký reviewer, không dùng TEST để train/tune, không commit dữ liệu/weights riêng.

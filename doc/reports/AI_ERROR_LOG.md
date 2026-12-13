# Nh?t k? h? tr? AI v? l?i ? developer checkpoint 13/12/2026

| Ph?t hi?n | B?ng ch?ng / x? l? | Gi?i h?n |
|---|---|---|
| Pool sao ch?p ???ng ??c l?n | Banked memory, ki?m tra h?nh h?c conflict v? regression; gi?m mux | ROM/buffer v?t l? ch?a ch?t |
| Prefix overflow c? th? b? tri?t ti?u | Ki?m tra t?ng prefix 33 bit, regression overflow/underflow | C?n reviewer ??c l?p |
| Critical fanout v? Q24 | STA, buffer tree, structural collapse, register phase/mask; CNN WNS +0,78 ns | TT prelayout, kh?ng signoff |
| Icarus gate full timeout | Invalid scale PASS; m? ph?ng custom v? Verilator 2-state ch?y ?? | Kh?ng four-state/SDF/formal |
| B? ??m ROM kh?i t?o to?n 1 th?a 1 FC access | Lo?i l??t tr??c reset kh?i counter inference; ch?y l?i PASS | Kh?ng s?a RTL; gi? log |
| VGA ??i m?u gi?a frame | Probe t?i hi?n; snapshot frame, 6-frame developer probe PASS | Nh?nh th? nghi?m |
| Thanh tr?ng th?i che ?nh | D?i xu?ng y430; 102400 image pixel checks/frame PASS | Kh?ng che ?nh |
| C++ VGA-only nh?n class t? host | Top v? harness k?t h?p d?ng class RTL; 11 frame PASS | Hai m?u c? ??nh, ROM ngo?i b?t bi?n |
| Ph?p chia t?a ?? 32 bit | Thu h?p ?? r?ng, 3 PPM kh?p, generic VGA 19982?1776 | S? tr??c UI E3 |
| INPUT/tr?ng th?i ph?/m? ?nh c?n thi?u | B? sung font v? text region; l?n ??u Icarus timeout 180s, t?ch coordinate decode/glyph lookup; rerun PASS 5 frame, 26250 glyph pixels + 512000 image pixels | Ch?a ch?y l?i combined make demo ? revision UI |
| E: m?t k?t n?i nhi?u l?n | Gi? artifact ? D:, kh?ng s?a VHD | WSL/STA full system b? ch?n khi ? v?ng |
| Git push thi?u x?c th?c | CLI fail, connector 403; verified local bundle, user action ?? ghi | Kh?ng c? PR/merge |

AI h? tr? thi?t k? th? nghi?m, script developer, ph?n t?ch log, t?o t?i li?u. Kh?ng t? vi?t acceptance testbench cho module m?nh tri?n khai, kh?ng thay ch? k? ng??i ki?m ch?ng. Kh?ng d?ng TEST ?? train/tune v? kh?ng commit d? li?u/weights ri?ng.

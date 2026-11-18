// Verilator VGA pin capture. It supplies a 32x32 P6 PPM frame as external
// display-source input and records only RTL-produced RGB/HSYNC/VSYNC pixels.
// It does NOT perform CNN inference, status rendering or text drawing.
#include "Vplantvision_vga_640x480.h"
#include "verilated.h"
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static std::string token(std::istream& in) {
    std::string out;
    char ch;
    while (in.get(ch)) {
        if (ch == '#') {
            std::string ignored;
            std::getline(in, ignored);
            continue;
        }
        if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') {
            if (!out.empty()) return out;
        } else out.push_back(ch);
    }
    return out;
}

static std::array<uint16_t, 1024> load_rgb(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot read input PPM: " + path);
    if (token(file) != "P6" || token(file) != "32" ||
        token(file) != "32" || token(file) != "255")
        throw std::runtime_error("Expected binary P6 32x32 maxval=255 PPM");
    std::array<uint16_t, 1024> frame{};
    for (auto& pixel : frame) {
        unsigned char rgb[3]{};
        if (!file.read(reinterpret_cast<char*>(rgb), 3))
            throw std::runtime_error("Truncated 32x32 PPM image");
        pixel = static_cast<uint16_t>(((rgb[0] >> 4) << 8) |
                                      ((rgb[1] >> 4) << 4) |
                                       (rgb[2] >> 4));
    }
    return frame;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: vga_capture input32.ppm output640.ppm "
                     "ready|running|healthy|diseased|error\n";
        return 2;
    }
    try {
        const auto source = load_rgb(argv[1]);
        const std::string status = argv[3];
        if (status != "ready" && status != "running" &&
            status != "healthy" && status != "diseased" &&
            status != "error")
            throw std::runtime_error("Unsupported status");
        Vplantvision_vga_640x480 dut;
        dut.clk_50 = 0;
        dut.rst_n = 0;
        dut.busy_i = status == "running";
        dut.error_i = status == "error";
        dut.result_valid_i = status == "healthy" || status == "diseased";
        dut.class_id_i = status == "diseased";
        dut.image_rgb_i = 0;
        for (int i=0; i<4; ++i) {
            dut.clk_50 = 0; dut.eval();
            dut.clk_50 = 1; dut.eval();
        }
        dut.rst_n = 1;
        std::vector<uint8_t> capture(640*480*3, 0);
        unsigned ticks = 0, active = 0, hs_low = 0, vs_low = 0;
        while (ticks < 800u*525u) {
            dut.clk_50 = 0;
            dut.eval();
            const unsigned lookup = 32u*dut.image_y_o + dut.image_x_o;
            dut.image_rgb_i = source.at(lookup);
            dut.eval();
            dut.clk_50 = 1;
            dut.eval();
            // RGB is produced in RTL; re-evaluate only the external input
            // lookup after the current pixel coordinate advances.
            const unsigned next_lookup = 32u*dut.image_y_o + dut.image_x_o;
            dut.image_rgb_i = source.at(next_lookup);
            dut.eval();
            if (!dut.pixel_tick_o) continue;
            const unsigned x = dut.x_o, y = dut.y_o;
            if (!dut.hsync_o) ++hs_low;
            if (!dut.vsync_o) ++vs_low;
            if (x < 640 && y < 480) {
                const size_t address = (static_cast<size_t>(y)*640+x)*3;
                capture[address] = dut.red_o * 17;
                capture[address+1] = dut.green_o * 17;
                capture[address+2] = dut.blue_o * 17;
                ++active;
            }
            ++ticks;
        }
        if (ticks != 800u*525u || active != 640u*480u ||
            hs_low != 96u*525u || vs_low != 2u*800u)
            throw std::runtime_error("Captured frame timing failed");
        std::ofstream out(argv[2], std::ios::binary);
        if (!out) throw std::runtime_error("Cannot write PPM frame");
        out << "P6\n640 480\n255\n";
        out.write(reinterpret_cast<const char*>(capture.data()),
                  static_cast<std::streamsize>(capture.size()));
        if (!out) throw std::runtime_error("PPM output write failed");
        std::cout << "VGA_VERILATOR_CAPTURE_PASS pixels=" << active
                  << " hsync_low=" << hs_low << " vsync_low=" << vs_low
                  << " status=" << status << "\n";
        dut.final();
    } catch (const std::exception& error) {
        std::cerr << "VGA_CAPTURE_FAIL " << error.what() << "\n";
        return 1;
    }
    return 0;
}

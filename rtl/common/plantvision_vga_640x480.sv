// PlantVision 640x480 VGA timing and status renderer candidate.
// Not a VGA clock-accuracy, physical timing, or final system-signoff claim.
module plantvision_vga_640x480 (
    input  logic clk_50,
    input  logic rst_n,
    input  logic busy_i,
    input  logic error_i,
    input  logic result_valid_i,
    input  logic class_id_i,
    // External combinational 32x32 RGB lookup. The source must return
    // the RGB word for image_x_o/image_y_o within the same pixel interval.
    // An ordinary synchronous SRAM needs a separate prefetch pipeline.
    input  logic [11:0] image_rgb_i,
    output logic [4:0] image_x_o,
    output logic [4:0] image_y_o,
    output logic image_visible_o,
    output logic hsync_o,
    output logic vsync_o,
    output logic [3:0] red_o,
    output logic [3:0] green_o,
    output logic [3:0] blue_o,
    output logic pixel_tick_o,
    output logic [9:0] x_o,
    output logic [9:0] y_o,
    output logic active_o
);
    localparam int H_ACTIVE = 640, H_FP = 16, H_SYNC = 96, H_BP = 48;
    localparam int V_ACTIVE = 480, V_FP = 10, V_SYNC = 2, V_BP = 33;
    localparam int H_TOTAL = H_ACTIVE + H_FP + H_SYNC + H_BP;
    localparam int V_TOTAL = V_ACTIVE + V_FP + V_SYNC + V_BP;
    logic pixel_divider;
    logic [9:0] h_count;
    logic [9:0] v_count;
    logic [11:0] rgb;
    logic [7:0] letter;
    logic [3:0] label_index;
    logic label_pixel;
    logic [2:0] font_x, font_y;

    function automatic logic font_pixel(
        input logic [7:0] ch, input logic [2:0] fy, input logic [2:0] fx
    );
        logic [34:0] glyph;
        begin
            case (ch)
                "A": glyph={5'b01110,5'b10001,5'b10001,5'b11111,5'b10001,5'b10001,5'b10001};
                "D": glyph={5'b11110,5'b10001,5'b10001,5'b10001,5'b10001,5'b10001,5'b11110};
                "E": glyph={5'b11111,5'b10000,5'b10000,5'b11110,5'b10000,5'b10000,5'b11111};
                "G": glyph={5'b01111,5'b10000,5'b10000,5'b10111,5'b10001,5'b10001,5'b01111};
                "H": glyph={5'b10001,5'b10001,5'b10001,5'b11111,5'b10001,5'b10001,5'b10001};
                "I": glyph={5'b11111,5'b00100,5'b00100,5'b00100,5'b00100,5'b00100,5'b11111};
                "L": glyph={5'b10000,5'b10000,5'b10000,5'b10000,5'b10000,5'b10000,5'b11111};
                "N": glyph={5'b10001,5'b11001,5'b10101,5'b10011,5'b10001,5'b10001,5'b10001};
                "O": glyph={5'b01110,5'b10001,5'b10001,5'b10001,5'b10001,5'b10001,5'b01110};
                "R": glyph={5'b11110,5'b10001,5'b10001,5'b11110,5'b10100,5'b10010,5'b10001};
                "S": glyph={5'b01111,5'b10000,5'b10000,5'b01110,5'b00001,5'b00001,5'b11110};
                "T": glyph={5'b11111,5'b00100,5'b00100,5'b00100,5'b00100,5'b00100,5'b00100};
                "U": glyph={5'b10001,5'b10001,5'b10001,5'b10001,5'b10001,5'b10001,5'b01110};
                "Y": glyph={5'b10001,5'b10001,5'b01010,5'b00100,5'b00100,5'b00100,5'b00100};
                default: glyph='0;
            endcase
            font_pixel=(fx < 5 && fy < 7) ? glyph[34-(fy*5+fx)] : 1'b0;
        end
    endfunction

    always_comb begin
        if (error_i) begin
            case (label_index)
                0: letter="E"; 1: letter="R"; 2: letter="R";
                3: letter="O"; 4: letter="R";
                default: letter=" ";
            endcase
        end else if (busy_i) begin
            case (label_index)
                0: letter="R"; 1: letter="U"; 2: letter="N";
                3: letter="N"; 4: letter="I"; 5: letter="N";
                6: letter="G";
                default: letter=" ";
            endcase
        end else if (result_valid_i) begin
            if (class_id_i) begin
                case (label_index)
                    0: letter="D"; 1: letter="I"; 2: letter="S";
                    3: letter="E"; 4: letter="A"; 5: letter="S";
                    6: letter="E"; 7: letter="D";
                    default: letter=" ";
                endcase
            end else begin
                case (label_index)
                    0: letter="H"; 1: letter="E"; 2: letter="A";
                    3: letter="L"; 4: letter="T"; 5: letter="H";
                    6: letter="Y";
                    default: letter=" ";
                endcase
            end
        end else begin
            case (label_index)
                0: letter="R"; 1: letter="E"; 2: letter="A";
                3: letter="D"; 4: letter="Y";
                default: letter=" ";
            endcase
        end
    end

    // A 50-MHz source divided by two produces a nominal 25-MHz pixel strobe.
    // No PLL and no analog VGA electrical interface are inferred.
    always_ff @(posedge clk_50) begin
        if (!rst_n) begin
            pixel_divider <= 1'b0;
            h_count <= '0;
            v_count <= '0;
        end else begin
            pixel_divider <= !pixel_divider;
            if (pixel_divider) begin
                if (h_count == H_TOTAL-1) begin
                    h_count <= 0;
                    if (v_count == V_TOTAL-1) v_count <= 0;
                    else v_count <= v_count + 1'b1;
                end else h_count <= h_count + 1'b1;
            end
        end
    end

    assign pixel_tick_o = pixel_divider;
    assign x_o = h_count;
    assign y_o = v_count;
    assign active_o = h_count < H_ACTIVE && v_count < V_ACTIVE;
    assign image_visible_o = h_count >= 32 && h_count < 352 &&
                             v_count >= 100 && v_count < 420;
    assign image_x_o = image_visible_o ? (h_count-32)/10 : 5'd0;
    assign image_y_o = image_visible_o ? (v_count-100)/10 : 5'd0;
    assign hsync_o = !(h_count >= H_ACTIVE+H_FP &&
                       h_count < H_ACTIVE+H_FP+H_SYNC);
    assign vsync_o = !(v_count >= V_ACTIVE+V_FP &&
                       v_count < V_ACTIVE+V_FP+V_SYNC);

    // The LCD-style panel, 10x image scaler and 5x7 glyphs are all RTL.
    // The C++ display harness must only drive external pixel inputs and
    // capture VGA pins: it must not render overlays in software.
    always_comb begin
        label_index = 0;
        font_x = 0;
        font_y = 0;
        label_pixel = 1'b0;
        if (h_count >= 390 && h_count < 510 &&
            v_count >= 220 && v_count < 234) begin
            label_index = (h_count-390)/15;
            font_x = ((h_count-390)%15)/3;
            font_y = (v_count-220)/2;
            label_pixel = font_pixel(letter,font_y,font_x);
        end
    end
    always_comb begin
        rgb = 12'h000;
        if (active_o) begin
            rgb = 12'h123;
            if (h_count >= 24 && h_count < 616 &&
                v_count >= 24 && v_count < 456)
                rgb = 12'h112;
            if (h_count >= 48 && h_count < 592 &&
                v_count >= 44 && v_count < 78)
                rgb = 12'h255;
            if (image_visible_o)
                rgb = image_rgb_i;
            if (h_count >= 376 && h_count < 592 &&
                v_count >= 110 && v_count < 370) begin
                if (error_i) rgb = 12'h900;
                else if (busy_i) rgb = 12'hba0;
                else if (result_valid_i)
                    rgb = class_id_i ? 12'hc22 : 12'h1a4;
                else rgb = 12'h344;
            end
            if (label_pixel) rgb = 12'hfff;
            if (h_count >= 48 && h_count < 592 &&
                v_count >= 400 && v_count < 430)
                rgb = result_valid_i ? 12'h6cf : 12'h345;
        end
    end
    assign {red_o, green_o, blue_o} = rgb;
endmodule

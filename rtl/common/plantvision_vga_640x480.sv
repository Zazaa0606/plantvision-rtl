// PlantVision 640x480 VGA timing and status renderer candidate.
// Not a VGA clock-accuracy, physical timing, or final system-signoff claim.
module plantvision_vga_640x480 (
    input  logic clk_50,
    input  logic rst_n,
    input  logic busy_i,
    input  logic error_i,
    input  logic result_valid_i,
    input  logic class_id_i,
    // Already frame-latched by the system top; legacy wrapper ties invalid.
    input  logic [3:0] display_sample_id_i,
    input  logic display_sample_valid_i,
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
    output logic active_o,
    output logic [2:0] display_state_o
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
    logic [1:0] text_region;
    logic [3:0] sample_units;
    assign sample_units = display_sample_id_i >= 4'd10 ?
                          display_sample_id_i - 4'd10 : display_sample_id_i;
    logic label_pixel;
    logic [2:0] font_x, font_y;
    // Snapshot display state only at raster wrap. Remember a short CNN
    // job that finished before the boundary, so PROCESSING is shown for
    // at least one complete frame without extending CNN busy/done.
    localparam logic [2:0] SHOW_READY=0, SHOW_PROCESSING=1,
        SHOW_HEALTHY=2, SHOW_DISEASED=3, SHOW_ERROR=4;
    logic [2:0] display_state;
    logic saw_busy;
    wire frame_wrap = pixel_divider &&
                      h_count == H_TOTAL-1 && v_count == V_TOTAL-1;
    always_ff @(posedge clk_50) begin
        if (!rst_n) begin
            display_state <= SHOW_READY;
            saw_busy <= 1'b0;
        end else if (frame_wrap) begin
            if (error_i) display_state <= SHOW_ERROR;
            else if (busy_i || saw_busy) display_state <= SHOW_PROCESSING;
            else if (result_valid_i)
                display_state <= class_id_i ? SHOW_DISEASED : SHOW_HEALTHY;
            else display_state <= SHOW_READY;
            saw_busy <= 1'b0;
        end else if (busy_i && display_state != SHOW_PROCESSING)
            saw_busy <= 1'b1;
    end
    // External image source must remain stable within each frame.
    // The renderer does not own the external sample-selection snapshot.

    function automatic logic font_pixel(
        input logic [7:0] ch, input logic [2:0] fy, input logic [2:0] fx
    );
        logic [34:0] glyph;
        logic [5:0] glyph_bit;
        begin
            // Valid font coordinates: fy 0..6, fx 0..4, index 0..34.
            glyph_bit = 6'd34 - ({3'b0,fy} * 6'd5 + {3'b0,fx});
            case (ch)
                "A": glyph={5'b01110,5'b10001,5'b10001,5'b11111,5'b10001,5'b10001,5'b10001};
                "C": glyph={5'b01111,5'b10000,5'b10000,5'b10000,5'b10000,5'b10000,5'b01111};
                "D": glyph={5'b11110,5'b10001,5'b10001,5'b10001,5'b10001,5'b10001,5'b11110};
                "E": glyph={5'b11111,5'b10000,5'b10000,5'b11110,5'b10000,5'b10000,5'b11111};
                "G": glyph={5'b01111,5'b10000,5'b10000,5'b10111,5'b10001,5'b10001,5'b01111};
                "H": glyph={5'b10001,5'b10001,5'b10001,5'b11111,5'b10001,5'b10001,5'b10001};
                "I": glyph={5'b11111,5'b00100,5'b00100,5'b00100,5'b00100,5'b00100,5'b11111};
                "L": glyph={5'b10000,5'b10000,5'b10000,5'b10000,5'b10000,5'b10000,5'b11111};
                "N": glyph={5'b10001,5'b11001,5'b10101,5'b10011,5'b10001,5'b10001,5'b10001};
                "O": glyph={5'b01110,5'b10001,5'b10001,5'b10001,5'b10001,5'b10001,5'b01110};
                "P": glyph={5'b11110,5'b10001,5'b10001,5'b11110,5'b10000,5'b10000,5'b10000};
                "R": glyph={5'b11110,5'b10001,5'b10001,5'b11110,5'b10100,5'b10010,5'b10001};
                "S": glyph={5'b01111,5'b10000,5'b10000,5'b01110,5'b00001,5'b00001,5'b11110};
                "T": glyph={5'b11111,5'b00100,5'b00100,5'b00100,5'b00100,5'b00100,5'b00100};
                "U": glyph={5'b10001,5'b10001,5'b10001,5'b10001,5'b10001,5'b10001,5'b01110};
                "Y": glyph={5'b10001,5'b10001,5'b01010,5'b00100,5'b00100,5'b00100,5'b00100};
                "B": glyph={5'b11110,5'b10001,5'b10001,5'b11110,5'b10001,5'b10001,5'b11110};
                "0": glyph={5'b01110,5'b10001,5'b10011,5'b10101,5'b11001,5'b10001,5'b01110};
                "1": glyph={5'b00100,5'b01100,5'b00100,5'b00100,5'b00100,5'b00100,5'b01110};
                "2": glyph={5'b01110,5'b10001,5'b00001,5'b00010,5'b00100,5'b01000,5'b11111};
                "3": glyph={5'b11110,5'b00001,5'b00001,5'b01110,5'b00001,5'b00001,5'b11110};
                "4": glyph={5'b00010,5'b00110,5'b01010,5'b10010,5'b11111,5'b00010,5'b00010};
                "5": glyph={5'b11111,5'b10000,5'b10000,5'b11110,5'b00001,5'b00001,5'b11110};
                "6": glyph={5'b01110,5'b10000,5'b10000,5'b11110,5'b10001,5'b10001,5'b01110};
                "7": glyph={5'b11111,5'b00001,5'b00010,5'b00100,5'b01000,5'b01000,5'b01000};
                "8": glyph={5'b01110,5'b10001,5'b10001,5'b01110,5'b10001,5'b10001,5'b01110};
                "9": glyph={5'b01110,5'b10001,5'b10001,5'b01111,5'b00001,5'b00001,5'b01110};
                "-": glyph={5'b00000,5'b00000,5'b00000,5'b11111,5'b00000,5'b00000,5'b00000};
                default: glyph='0;
            endcase
            font_pixel=(fx < 5 && fy < 7) ? glyph[glyph_bit] : 1'b0;
        end
    endfunction

    always_comb begin
        if (text_region == 2'd1) begin
            case (label_index)
                0: letter="I"; 1: letter="N"; 2: letter="P";
                3: letter="U"; 4: letter="T";
                default: letter=" ";
            endcase
        end else if (text_region == 2'd2) begin
            letter=" ";
            if (label_index < 4) begin
                case (display_state)
                    SHOW_PROCESSING: case (label_index)
                        0: letter="B"; 1: letter="U"; 2: letter="S"; 3: letter="Y";
                        default: letter=" ";
                    endcase
                    SHOW_HEALTHY,SHOW_DISEASED: case (label_index)
                        0: letter="D"; 1: letter="O"; 2: letter="N"; 3: letter="E";
                        default: letter=" ";
                    endcase
                    SHOW_ERROR: case (label_index)
                        0: letter="E"; 1: letter="R"; 2: letter="R";
                        default: letter=" ";
                    endcase
                    default: case (label_index)
                        0: letter="I"; 1: letter="D"; 2: letter="L"; 3: letter="E";
                        default: letter=" ";
                    endcase
                endcase
            end else case (label_index)
                5: letter="I"; 6: letter="D";
                8: letter=!display_sample_valid_i ? "-" :
                          (display_sample_id_i>=4'd10 ? "1" : "0");
                9: letter=!display_sample_valid_i ? "-" : (8'h30+{4'b0,sample_units});
                default: letter=" ";
            endcase
        end else if (display_state == SHOW_ERROR) begin
            case (label_index)
                0: letter="E"; 1: letter="R"; 2: letter="R";
                3: letter="O"; 4: letter="R";
                default: letter=" ";
            endcase
        end else if (display_state == SHOW_PROCESSING) begin
            case (label_index)
                0: letter="P"; 1: letter="R"; 2: letter="O";
                3: letter="C"; 4: letter="E"; 5: letter="S";
                6: letter="S"; 7: letter="I"; 8: letter="N";
                9: letter="G";
                default: letter=" ";
            endcase
        end else if (display_state == SHOW_HEALTHY ||
                     display_state == SHOW_DISEASED) begin
            if (display_state == SHOW_DISEASED) begin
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

    assign display_state_o = display_state;
    assign pixel_tick_o = pixel_divider;
    assign x_o = h_count;
    assign y_o = v_count;
    assign active_o = h_count < H_ACTIVE && v_count < V_ACTIVE;
    assign image_visible_o = h_count >= 32 && h_count < 352 &&
                             v_count >= 100 && v_count < 420;
    // Within the visible source window, offsets are 0..319. Outside
    // it, these modular values are masked. Avoid 32-bit constant divides.
    wire [8:0] image_dx = h_count[8:0] - 9'd32;
    wire [8:0] image_dy = v_count[8:0] - 9'd100;
    wire [8:0] image_xq = image_dx / 9'd10;
    wire [8:0] image_yq = image_dy / 9'd10;
    assign image_x_o = image_visible_o ? image_xq[4:0] : 5'd0;
    assign image_y_o = image_visible_o ? image_yq[4:0] : 5'd0;
    assign hsync_o = !(h_count >= H_ACTIVE+H_FP &&
                       h_count < H_ACTIVE+H_FP+H_SYNC);
    assign vsync_o = !(v_count >= V_ACTIVE+V_FP &&
                       v_count < V_ACTIVE+V_FP+V_SYNC);

    // The LCD-style panel, 10x image scaler and 5x7 glyphs are all RTL.
    // The C++ display harness must only drive external pixel inputs and
    // capture VGA pins: it must not render overlays in software.
    // The label spans only 150x14 pixels. Unsigned modular subtraction
    // produces the exact offset in that window (including x=512 wrap).
    wire header_text = h_count>=48 && h_count<123 && v_count>=54 && v_count<68;
    wire footer_text = h_count>=48 && h_count<198 && v_count>=433 && v_count<447;
    wire result_text = h_count>=390 && h_count<540 && v_count>=220 && v_count<234;
    wire [7:0] label_dx = h_count[7:0] - ((header_text||footer_text) ? 8'd48 : 8'd134);
    wire [3:0] label_dy = v_count[3:0] - (header_text ? 4'd6 : footer_text ? 4'd1 : 4'd12);
    wire [7:0] label_iq = label_dx / 8'd15;
    wire [7:0] label_fxq = (label_dx % 8'd15) / 8'd3;
    // Separate coordinate decode from glyph lookup; no procedural
    // intermediate defaults that feed back through the letter decoder.
    assign text_region = header_text ? 2'd1 : footer_text ? 2'd2 : 2'd0;
    assign label_index = label_iq[3:0];
    assign font_x = label_fxq[2:0];
    assign font_y = label_dy[3:1];
    assign label_pixel = (header_text || footer_text || result_text) &&
                         font_pixel(letter,font_y,font_x);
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
                case (display_state)
                    SHOW_ERROR:      rgb = 12'h900;
                    SHOW_PROCESSING: rgb = 12'hba0;
                    SHOW_HEALTHY:    rgb = 12'h1a4;
                    SHOW_DISEASED:   rgb = 12'hc22;
                    default:         rgb = 12'h344;
                endcase
            end
            if (h_count >= 48 && h_count < 592 &&
                v_count >= 430 && v_count < 450)
                rgb = (display_state == SHOW_HEALTHY ||
                       display_state == SHOW_DISEASED) ? 12'h6cf : 12'h345;
            if (label_pixel) rgb = footer_text &&
                (display_state == SHOW_HEALTHY || display_state == SHOW_DISEASED)
                ? 12'h112 : 12'hfff;
        end
    end
    assign {red_o, green_o, blue_o} = rgb;
endmodule

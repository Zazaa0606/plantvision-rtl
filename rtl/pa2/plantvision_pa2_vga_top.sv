// Candidate PA2 CNN + VGA integration. The 32x32 RGB display source is
// provided externally as a combinational lookup and must correspond to the
// same selected sample as the CNN CHW input ROM. Physical ROM/clock/STA
// mapping, framebuffer latency and end-to-end visual acceptance are open.
module plantvision_pa2_vga_top #(
    parameter integer IMG_W = 32,
    parameter integer IMG_H = 32,
    parameter integer C0 = 3,
    parameter integer C1 = 4,
    parameter integer C2 = 8,
    parameter integer IMG_AW = (IMG_W*IMG_H*C0 < 2) ? 1 : $clog2(IMG_W*IMG_H*C0),
    parameter integer C1_W_AW = (C1*C0*9 < 2) ? 1 : $clog2(C1*C0*9),
    parameter integer C1_B_AW = (C1 < 2) ? 1 : $clog2(C1),
    parameter integer C2_W_AW = (C2*C1*9 < 2) ? 1 : $clog2(C2*C1*9),
    parameter integer C2_B_AW = (C2 < 2) ? 1 : $clog2(C2),
    parameter integer FC_W_AW = (2*C2 < 2) ? 1 : $clog2(2*C2)
) (
    input  logic clk_50,
    input  logic rst_n,
    input  logic start_i,
    input  logic signed [31:0] conv1_q24_i,
    input  logic signed [31:0] conv2_q24_i,
    output logic busy_o,
    output logic done_o,
    output logic error_o,
    output logic result_valid_o,
    output logic class_id_o,
    output logic signed [31:0] score0_o,
    output logic signed [31:0] score1_o,

    output logic [3:0] img_req_o,
    output logic [4*IMG_AW-1:0] img_addr_o,
    input  logic signed [31:0] img_data_i,
    output logic [3:0] c1_weight_req_o,
    output logic [4*C1_W_AW-1:0] c1_weight_addr_o,
    input  logic signed [31:0] c1_weight_data_i,
    output logic c1_bias_req_o,
    output logic [C1_B_AW-1:0] c1_bias_addr_o,
    input  logic signed [31:0] c1_bias_data_i,
    output logic [3:0] c2_weight_req_o,
    output logic [4*C2_W_AW-1:0] c2_weight_addr_o,
    input  logic signed [31:0] c2_weight_data_i,
    output logic c2_bias_req_o,
    output logic [C2_B_AW-1:0] c2_bias_addr_o,
    input  logic signed [31:0] c2_bias_data_i,
    output logic fc_weight_req_o,
    output logic [FC_W_AW-1:0] fc_weight_addr_o,
    input  logic signed [7:0] fc_weight_data_i,
    output logic fc_bias_req_o,
    output logic fc_bias_addr_o,
    input  logic signed [31:0] fc_bias_data_i,

    // Concurrent VGA display source. Source must deliver the requested
    // coordinate's pixel within the current interval (combinational ROM).
    input  logic [11:0] display_rgb_i,
    output logic [4:0] display_x_o,
    output logic [4:0] display_y_o,
    output logic display_visible_o,
    output logic vga_hsync_o,
    output logic vga_vsync_o,
    output logic [3:0] vga_red_o,
    output logic [3:0] vga_green_o,
    output logic [3:0] vga_blue_o,
    output logic vga_pixel_tick_o
);
    wire [9:0] unused_vga_x, unused_vga_y;
    wire unused_vga_active;
    generate
        if (IMG_W != 32 || IMG_H != 32)
            initial $fatal(1, "VGA source renderer requires 32x32 image");
    endgenerate

    plantvision_tiny_cnn_pa2 #(
        .IMG_W(IMG_W),.IMG_H(IMG_H),.C0(C0),.C1(C1),.C2(C2)
    ) cnn (
        .clk_50(clk_50),.rst_n(rst_n),.start_i(start_i),
        .conv1_q24_i(conv1_q24_i),.conv2_q24_i(conv2_q24_i),
        .busy_o(busy_o),.done_o(done_o),.error_o(error_o),
        .result_valid_o(result_valid_o),.class_id_o(class_id_o),
        .score0_o(score0_o),.score1_o(score1_o),
        .img_req_o(img_req_o),.img_addr_o(img_addr_o),.img_data_i(img_data_i),
        .c1_weight_req_o(c1_weight_req_o),.c1_weight_addr_o(c1_weight_addr_o),
        .c1_weight_data_i(c1_weight_data_i),
        .c1_bias_req_o(c1_bias_req_o),.c1_bias_addr_o(c1_bias_addr_o),
        .c1_bias_data_i(c1_bias_data_i),
        .c2_weight_req_o(c2_weight_req_o),.c2_weight_addr_o(c2_weight_addr_o),
        .c2_weight_data_i(c2_weight_data_i),
        .c2_bias_req_o(c2_bias_req_o),.c2_bias_addr_o(c2_bias_addr_o),
        .c2_bias_data_i(c2_bias_data_i),
        .fc_weight_req_o(fc_weight_req_o),.fc_weight_addr_o(fc_weight_addr_o),
        .fc_weight_data_i(fc_weight_data_i),
        .fc_bias_req_o(fc_bias_req_o),.fc_bias_addr_o(fc_bias_addr_o),
        .fc_bias_data_i(fc_bias_data_i)
    );

    plantvision_vga_640x480 vga (
        .clk_50(clk_50),.rst_n(rst_n),
        .busy_i(busy_o),.error_i(error_o),
        .display_sample_id_i(4'd0),.display_sample_valid_i(1'b0),
        .result_valid_i(result_valid_o),.class_id_i(class_id_o),
        .image_rgb_i(display_rgb_i),
        .image_x_o(display_x_o),.image_y_o(display_y_o),
        .image_visible_o(display_visible_o),
        .hsync_o(vga_hsync_o),.vsync_o(vga_vsync_o),
        .red_o(vga_red_o),.green_o(vga_green_o),
        .blue_o(vga_blue_o),.pixel_tick_o(vga_pixel_tick_o),
        .x_o(unused_vga_x),.y_o(unused_vga_y),
        .active_o(unused_vga_active),.display_state_o()
    );
endmodule

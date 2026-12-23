/**
 * Common CNN/VGA system port contract for PA1 and PA2.
 * CNN_LANES=1 selects PA1 on lane zero; upper ROM request/address lanes
 * are zero. CNN_LANES=4 (default) retains PA2. External immutable sample
 * and model ROM responses have one clock latency; VGA RGB is combinational.
 * Both variants use the same synchronous reset, sample-ID and VGA snapshot.
 * Latency differs by variant; no physical ROM implementation is implied.
 */
module plantvision_top #(
    parameter integer SAMPLE_COUNT = 2,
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
    parameter integer FC_W_AW = (2*C2 < 2) ? 1 : $clog2(2*C2),
    parameter integer CNN_LANES = 4
) (
    input  logic clk_50,
    input  logic rst_n,
    input  logic start_i,
    input  logic [3:0] sample_id_i,
    output logic [3:0] cnn_sample_id_o,
    output logic [3:0] display_sample_id_o,
    output logic display_sample_valid_o,
    output logic [2:0] display_state_o,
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
    output logic [9:0] vga_x_o,
    output logic [9:0] vga_y_o,
    output logic vga_active_o,
    output logic vga_pixel_tick_o
);
    // Immutable external bank: each sample ID names matching CHW and RGB.
    // CNN uses accepted ID until next accepted START. Display uses a frame-
    // latched copy, captured on the same edge as the renderer's status.
    logic sample_valid_q, rejected_q, rejected_done_q;
    wire cnn_busy, cnn_done, cnn_error, cnn_valid, cnn_class;
    wire signed [31:0] cnn_score0, cnn_score1;
    wire accept = rst_n && start_i && !cnn_busy;
    wire valid_id = {1'b0,sample_id_i} < SAMPLE_COUNT;
    wire cnn_start = accept && valid_id;
    wire frame_wrap = vga_pixel_tick_o && vga_x_o==10'd799 && vga_y_o==10'd524;
    assign busy_o = cnn_busy;
    assign done_o = rejected_done_q || cnn_done;
    assign error_o = rejected_q || cnn_error;
    assign result_valid_o = !rejected_q && cnn_valid;
    assign class_id_o = result_valid_o && cnn_class;
    assign score0_o = rejected_q ? 32'sd0 : cnn_score0;
    assign score1_o = rejected_q ? 32'sd0 : cnn_score1;
    always_ff @(posedge clk_50) begin
        if (!rst_n) begin
            cnn_sample_id_o <= 4'd0;
            sample_valid_q <= 1'b0;
            rejected_q <= 1'b0;
            rejected_done_q <= 1'b0;
            display_sample_id_o <= 4'd0;
            display_sample_valid_o <= 1'b0;
        end else begin
            rejected_done_q <= 1'b0;
            if (accept) begin
                rejected_q <= !valid_id;
                rejected_done_q <= !valid_id;
                sample_valid_q <= valid_id;
                cnn_sample_id_o <= valid_id ? sample_id_i : 4'd0;
            end
            if (frame_wrap) begin
                display_sample_id_o <= cnn_sample_id_o;
                display_sample_valid_o <= sample_valid_q;
            end
        end
    end
    generate
        if (IMG_W != 32 || IMG_H != 32 || C0 != 3 || SAMPLE_COUNT < 1 || SAMPLE_COUNT > 16)
            initial $fatal(1, "VGA source renderer requires 32x32 image");
    endgenerate

    generate
        if (CNN_LANES == 1) begin : pa1
            assign img_req_o[3:1] = 3'b0;
            assign img_addr_o[4*IMG_AW-1:IMG_AW] = '0;
            assign c1_weight_req_o[3:1] = 3'b0;
            assign c1_weight_addr_o[4*C1_W_AW-1:C1_W_AW] = '0;
            assign c2_weight_req_o[3:1] = 3'b0;
            assign c2_weight_addr_o[4*C2_W_AW-1:C2_W_AW] = '0;
            plantvision_tiny_cnn_pa1 #(
                .IMG_W(IMG_W),.IMG_H(IMG_H),.C0(C0),.C1(C1),.C2(C2)
            ) cnn (
                .clk_50(clk_50),.rst_n(rst_n),.start_i(cnn_start),
                .conv1_q24_i(conv1_q24_i),.conv2_q24_i(conv2_q24_i),
                .busy_o(cnn_busy),.done_o(cnn_done),.error_o(cnn_error),
                .result_valid_o(cnn_valid),.class_id_o(cnn_class),
                .score0_o(cnn_score0),.score1_o(cnn_score1),
                .img_req_o(img_req_o[0]),.img_addr_o(img_addr_o[IMG_AW-1:0]),.img_data_i(img_data_i[7:0]),
                .c1_weight_req_o(c1_weight_req_o[0]),.c1_weight_addr_o(c1_weight_addr_o[C1_W_AW-1:0]),
                .c1_weight_data_i(c1_weight_data_i[7:0]),
                .c1_bias_req_o(c1_bias_req_o),.c1_bias_addr_o(c1_bias_addr_o),
                .c1_bias_data_i(c1_bias_data_i),
                .c2_weight_req_o(c2_weight_req_o[0]),.c2_weight_addr_o(c2_weight_addr_o[C2_W_AW-1:0]),
                .c2_weight_data_i(c2_weight_data_i[7:0]),
                .c2_bias_req_o(c2_bias_req_o),.c2_bias_addr_o(c2_bias_addr_o),
                .c2_bias_data_i(c2_bias_data_i),
                .fc_weight_req_o(fc_weight_req_o),.fc_weight_addr_o(fc_weight_addr_o),
                .fc_weight_data_i(fc_weight_data_i),
                .fc_bias_req_o(fc_bias_req_o),.fc_bias_addr_o(fc_bias_addr_o),
                .fc_bias_data_i(fc_bias_data_i)
            );
        end else if (CNN_LANES == 4) begin : pa2
            plantvision_tiny_cnn_pa2 #(
                .IMG_W(IMG_W),.IMG_H(IMG_H),.C0(C0),.C1(C1),.C2(C2)
            ) cnn (
                .clk_50(clk_50),.rst_n(rst_n),.start_i(cnn_start),
                .conv1_q24_i(conv1_q24_i),.conv2_q24_i(conv2_q24_i),
                .busy_o(cnn_busy),.done_o(cnn_done),.error_o(cnn_error),
                .result_valid_o(cnn_valid),.class_id_o(cnn_class),
                .score0_o(cnn_score0),.score1_o(cnn_score1),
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
        end else begin : invalid_variant
            initial $fatal(1, "CNN_LANES must be 1 or 4");
        end
    endgenerate

    plantvision_vga_640x480 vga (
        .clk_50(clk_50),.rst_n(rst_n),
        .busy_i(busy_o),.error_i(error_o),
        .display_sample_id_i(display_sample_id_o),.display_sample_valid_i(display_sample_valid_o),
        .result_valid_i(result_valid_o),.class_id_i(class_id_o),
        .image_rgb_i(display_sample_valid_o ? display_rgb_i : 12'h000),
        .image_x_o(display_x_o),.image_y_o(display_y_o),
        .image_visible_o(display_visible_o),
        .hsync_o(vga_hsync_o),.vsync_o(vga_vsync_o),
        .red_o(vga_red_o),.green_o(vga_green_o),
        .blue_o(vga_blue_o),.pixel_tick_o(vga_pixel_tick_o),
        .x_o(vga_x_o),.y_o(vga_y_o),
        .active_o(vga_active_o),.display_state_o(display_state_o)
    );
endmodule

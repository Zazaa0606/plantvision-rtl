/**
 * plantvision_tiny_cnn_pa1 — candidate two-class full INT8 TinyCNN datapath.
 *
 *  IMG -> [Conv1 SAME + ReLU Q24 + MaxPool] -> synchronous pool RAM
 *      -> [Conv2 SAME 1-MAC + ReLU Q24] -> streamed integer GAP
 *      -> [FC 1-MAC per class + signed INT32 bias] -> 2-class argmax.
 *
 * Conv1/Conv2 weights and biases and FC weights/biases are READ-ONLY external
 * registered one-cycle ROM ports. Input image is centered signed INT8 CHW.
 * FC weights flatten as [class][input_channel], signed INT8; bias signed INT32.
 * No label, source image or trained weights are stored by this module.
 *
 * Interface:
 *  start_i is sampled only while IDLE; all multipliers are latched at START.
 *  busy_o covers both convolutions and FC; done_o pulses one cycle on success
 *  or overflow/invalid Q24 error. result_valid_o and class/score outputs
 *  hold until next accepted START/reset; errors clear result_valid_o.
 *  class 1 is selected ONLY when score1 > score0, tie chooses class 0.
 *
 * Signed arithmetic:
 *  each convolution shares its own 1-MAC signed INT8xINT8/INT32 controller.
 *  Conv2 outputs are post-ReLU Q24 unsigned-nonnegative INT8 [0,127].
 *  GAP uses a parameter-sized unsigned accumulator with room for the
 *  half-away rounding offset, then divides by (POOL_W*POOL_H).
 *  FC uses existing signed INT8/INT32 MAC with explicit overflow abort.
 *  The reference is sw/model/int8_reference.py integer_predict().
 *
 * Candidate architecture uses serialized Conv1/Conv2/FC and separate ports
 * and memories. It is NOT VGA-ready, accepted, PPA-characterized or frozen.
 * Parameter restriction: IMG_W/IMG_H even 2..128; C0/C1/C2 1..32.
 * Unsupported shapes fail in simulation; synthesis and FPGA resource limits
 * require independent checks even for accepted parameters.
 */
module plantvision_tiny_cnn_pa1 #(
    parameter integer IMG_W = 32,
    parameter integer IMG_H = 32,
    parameter integer C0    = 3,
    parameter integer C1    = 4,
    parameter integer C2    = 8,
    parameter integer IMG_AW  = (IMG_W*IMG_H*C0 < 2) ? 1 : $clog2(IMG_W*IMG_H*C0),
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

    output logic img_req_o,
    output logic [IMG_AW-1:0] img_addr_o,
    input  logic signed [7:0] img_data_i,

    output logic c1_weight_req_o,
    output logic [C1_W_AW-1:0] c1_weight_addr_o,
    input  logic signed [7:0] c1_weight_data_i,
    output logic c1_bias_req_o,
    output logic [C1_B_AW-1:0] c1_bias_addr_o,
    input  logic signed [31:0] c1_bias_data_i,

    output logic c2_weight_req_o,
    output logic [C2_W_AW-1:0] c2_weight_addr_o,
    input  logic signed [7:0] c2_weight_data_i,
    output logic c2_bias_req_o,
    output logic [C2_B_AW-1:0] c2_bias_addr_o,
    input  logic signed [31:0] c2_bias_data_i,

    output logic fc_weight_req_o,
    output logic [FC_W_AW-1:0] fc_weight_addr_o,
    input  logic signed [7:0] fc_weight_data_i,
    output logic fc_bias_req_o,
    output logic fc_bias_addr_o,
    input  logic signed [31:0] fc_bias_data_i
);
    localparam integer PW = IMG_W/2;
    localparam integer PH = IMG_H/2;
    localparam integer GAP_SIZE = PW*PH;
    localparam integer GAP_W = (GAP_SIZE <= 1) ? 1 : $clog2(GAP_SIZE);
    // GAP activation is in [0,127]. Both accumulation AND half-away
    // rounding offset need room. Use a 64-bit constant during elaboration
    // to avoid truncating the width calculation before $clog2().
    localparam longint unsigned GAP_ROUND_MAX =
        64'd127 * GAP_SIZE + GAP_SIZE/2;
    localparam integer GAP_SUM_W = (GAP_ROUND_MAX < 2) ? 1 :
                                   $clog2(GAP_ROUND_MAX + 64'd1);
    localparam logic [GAP_SUM_W-1:0] GAP_ROUND_HALF = GAP_SIZE/2;
    // The candidate architecture is only specified for these bounded
    // image sizes; guard against silently overflowing 32-bit addresses,
    // unbounded buffer inference and unsupported odd pool dimensions.
    generate
        if (IMG_W < 2 || IMG_W > 128 || IMG_H < 2 || IMG_H > 128 ||
            IMG_W % 2 != 0 || IMG_H % 2 != 0 ||
            C0 < 1 || C0 > 32 || C1 < 1 || C1 > 32 ||
            C2 < 1 || C2 > 32) begin : unsupported_parameters
            initial $fatal(1, "Unsupported PA1 CNN dimensions/channels");
        end
    endgenerate
    localparam integer C2_CH_W = (C2 <= 1) ? 1 : $clog2(C2);
    localparam integer P_AW = (PW*PH*C1 <= 1) ? 1 : $clog2(PW*PH*C1);
    localparam integer C2_O_AW = (PW*PH*C2 <= 1) ? 1 : $clog2(PW*PH*C2);

    typedef enum logic [3:0] {
        ST_IDLE        = 4'd0,
        ST_CONV1       = 4'd1,
        ST_CONV2       = 4'd2,
        ST_FC_BIAS_REQ = 4'd3,
        ST_FC_BIAS_SET = 4'd4,
        ST_FC_W_REQ    = 4'd5,
        ST_FC_W_APPLY  = 4'd6,
        ST_FC_W_CHECK  = 4'd7,
        ST_FC_SCORE    = 4'd8
    } state_t;

    state_t state;

    logic conv1_start, conv1_busy, conv1_done, conv1_error, conv1_complete;
    logic conv2_start, conv2_busy, conv2_done, conv2_error;
    logic c1_pool_valid;
    logic [P_AW-1:0] c1_pool_addr;
    logic signed [7:0] c1_pool_word;
    logic c2_act_req;
    logic [P_AW-1:0] c2_act_addr;
    logic signed [7:0] c2_act_data;

    logic c2_out_valid;
    logic [C2_O_AW-1:0] c2_out_addr;
    logic signed [31:0] c2_out_acc;
    logic [7:0] c2_q;
    logic c2_invalid;
    logic signed [31:0] c1_multiplier_reg;
    logic signed [31:0] c2_multiplier_reg;
    logic [GAP_SUM_W-1:0] gap_sum;
    logic [GAP_W-1:0] gap_pos;
    logic [C2_CH_W-1:0] gap_channel;
    logic [7:0] gap_data [0:C2-1];
    logic [GAP_SUM_W-1:0] gap_sum_next;
    logic [GAP_SUM_W-1:0] gap_rounded;

    logic fc_class;
    logic [C2_CH_W-1:0] fc_idx;
    logic signed [7:0] fc_activation;
    logic fc_clear, fc_mac_valid;
    logic signed [31:0] fc_acc;
    logic fc_overflow;
    logic fc_accept_last;

    // Explicit signed wire avoids a Yosys 0.33 frontend crash on a casted
    // variable-indexed unpacked-array expression in a port connection.
    assign fc_activation = gap_data[fc_idx];
    assign fc_weight_req_o = (state == ST_FC_W_REQ);
    assign fc_weight_addr_o = (fc_class * C2 + fc_idx);
    assign fc_bias_req_o = (state == ST_FC_BIAS_REQ);
    assign fc_bias_addr_o = fc_class;
    assign fc_clear = (state == ST_FC_BIAS_SET);
    assign fc_mac_valid = (state == ST_FC_W_APPLY);
    assign fc_accept_last = (fc_idx == C2-1);
    assign gap_sum_next = gap_sum + c2_q;
    assign gap_rounded = gap_sum_next + GAP_ROUND_HALF;

    plantvision_conv1_pool_pa1 #(
        .IN_W(IMG_W), .IN_H(IMG_H), .IN_C(C0), .OUT_C(C1)
    ) conv1_and_pool (
        .clk_50(clk_50), .rst_n(rst_n), .start_i(conv1_start),
        .multiplier_i(c1_multiplier_reg),
        .busy_o(conv1_busy), .done_o(conv1_done),
        .error_o(conv1_error), .pooled_complete_o(conv1_complete),
        .act_req_o(img_req_o), .act_addr_o(img_addr_o),
        .act_data_i(img_data_i),
        .weight_req_o(c1_weight_req_o),
        .weight_addr_o(c1_weight_addr_o),
        .weight_data_i(c1_weight_data_i),
        .bias_req_o(c1_bias_req_o), .bias_addr_o(c1_bias_addr_o),
        .bias_data_i(c1_bias_data_i),
        .pool_valid_o(c1_pool_valid), .pool_ready_i(1'b1),
        .pool_addr_o(c1_pool_addr), .pool_data_o(c1_pool_word),
        .pool_read_req_i(c2_act_req), .pool_read_addr_i(c2_act_addr),
        .pool_read_data_o(c2_act_data)
    );

    plantvision_conv_pa1 #(
        .IN_W(PW), .IN_H(PH), .IN_C(C1), .OUT_C(C2)
    ) conv2 (
        .clk_50(clk_50), .rst_n(rst_n), .start_i(conv2_start),
        .busy_o(conv2_busy), .done_o(conv2_done), .error_o(conv2_error),
        .act_req_o(c2_act_req), .act_addr_o(c2_act_addr),
        .act_data_i(c2_act_data),
        .weight_req_o(c2_weight_req_o),
        .weight_addr_o(c2_weight_addr_o),
        .weight_data_i(c2_weight_data_i),
        .bias_req_o(c2_bias_req_o), .bias_addr_o(c2_bias_addr_o),
        .bias_data_i(c2_bias_data_i),
        .out_valid_o(c2_out_valid),
        .out_ready_i(state == ST_CONV2),
        .out_addr_o(c2_out_addr), .out_acc_o(c2_out_acc)
    );

    plantvision_relu_q24 conv2_requant (
        .acc_i(c2_out_acc), .multiplier_i(c2_multiplier_reg),
        .q_o(c2_q), .invalid_multiplier_o(c2_invalid)
    );

    plantvision_mac_s8 fc_mac (
        .clk_50(clk_50), .rst_n(rst_n), .clear_i(fc_clear),
        .bias_i(fc_bias_data_i), .mac_valid_i(fc_mac_valid),
        .activation_i(fc_activation),
        .weight_i(fc_weight_data_i),
        .acc_o(fc_acc), .mac_valid_o(), .overflow_o(fc_overflow)
    );

    always_ff @(posedge clk_50) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            busy_o <= 1'b0;
            done_o <= 1'b0;
            error_o <= 1'b0;
            result_valid_o <= 1'b0;
            class_id_o <= 1'b0;
            score0_o <= 32'sd0;
            score1_o <= 32'sd0;
            conv1_start <= 1'b0;
            conv2_start <= 1'b0;
            c1_multiplier_reg <= 32'sd0;
            c2_multiplier_reg <= 32'sd0;
            gap_sum <= '0;
            gap_pos <= '0;
            gap_channel <= '0;
            fc_class <= 1'b0;
            fc_idx <= '0;
        end else begin
            done_o <= 1'b0;
            conv1_start <= 1'b0;
            conv2_start <= 1'b0;
            case (state)
                ST_IDLE: begin
                    if (start_i) begin
                        result_valid_o <= 1'b0;
                        class_id_o <= 1'b0;
                        score0_o <= 32'sd0;
                        score1_o <= 32'sd0;
                        error_o <= 1'b0;
                        gap_sum <= '0;
                        gap_pos <= '0;
                        gap_channel <= '0;
                        fc_class <= 1'b0;
                        fc_idx <= '0;
                        if (conv1_q24_i <= 0 || conv2_q24_i <= 0) begin
                            error_o <= 1'b1;
                            done_o <= 1'b1;
                        end else begin
                            c1_multiplier_reg <= conv1_q24_i;
                            c2_multiplier_reg <= conv2_q24_i;
                            busy_o <= 1'b1;
                            conv1_start <= 1'b1;
                            state <= ST_CONV1;
                        end
                    end
                end

                ST_CONV1: begin
                    if (conv1_done) begin
                        if (conv1_error || !conv1_complete) begin
                            error_o <= 1'b1;
                            busy_o <= 1'b0;
                            done_o <= 1'b1;
                            state <= ST_IDLE;
                        end else begin
                            conv2_start <= 1'b1;
                            state <= ST_CONV2;
                        end
                    end
                end

                ST_CONV2: begin
                    if (c2_out_valid) begin
                        if (gap_pos == GAP_SIZE-1) begin
                            // GAP_ROUND_MAX bounds the sum plus half-away
                            // offset across all supported image geometries.
                            gap_data[gap_channel] <= gap_rounded / GAP_SIZE;
                            gap_sum <= '0;
                            gap_pos <= '0;
                            if (gap_channel != C2-1)
                                gap_channel <= gap_channel + 1'b1;
                        end else begin
                            gap_sum <= gap_sum_next;
                            gap_pos <= gap_pos + 1'b1;
                        end
                    end
                    if (conv2_done) begin
                        if (conv2_error || c2_invalid) begin
                            error_o <= 1'b1;
                            busy_o <= 1'b0;
                            done_o <= 1'b1;
                            state <= ST_IDLE;
                        end else begin
                            fc_class <= 1'b0;
                            fc_idx <= '0;
                            state <= ST_FC_BIAS_REQ;
                        end
                    end
                end

                ST_FC_BIAS_REQ: state <= ST_FC_BIAS_SET;
                ST_FC_BIAS_SET: state <= ST_FC_W_REQ;
                ST_FC_W_REQ:   state <= ST_FC_W_APPLY;
                ST_FC_W_APPLY: state <= ST_FC_W_CHECK;
                ST_FC_W_CHECK: begin
                    if (fc_overflow) begin
                        error_o <= 1'b1;
                        busy_o <= 1'b0;
                        done_o <= 1'b1;
                        state <= ST_IDLE;
                    end else if (fc_accept_last) begin
                        state <= ST_FC_SCORE;
                    end else begin
                        fc_idx <= fc_idx + 1'b1;
                        state <= ST_FC_W_REQ;
                    end
                end
                ST_FC_SCORE: begin
                    if (!fc_class) begin
                        score0_o <= fc_acc;
                        fc_class <= 1'b1;
                        fc_idx <= '0;
                        state <= ST_FC_BIAS_REQ;
                    end else begin
                        score1_o <= fc_acc;
                        class_id_o <= (fc_acc > score0_o);
                        result_valid_o <= 1'b1;
                        busy_o <= 1'b0;
                        done_o <= 1'b1;
                        state <= ST_IDLE;
                    end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule
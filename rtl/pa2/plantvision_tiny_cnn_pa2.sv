/* Experimental banked + shared PA2: one four-lane dual-shape convolution and one Q24, reused sequentially for Conv1 and Conv2. Existing FC MAC remains separate. No physical PPA/STA claim. */
module plantvision_tiny_cnn_pa2 #(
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
    parameter integer FC_W_AW = (2*C2 < 2) ? 1 : $clog2(2*C2),
    // Experimental branch only; 0 restores legacy replicated storage.
    parameter integer BANKED_POOL = 1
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
    logic [3:0] c2_act_req;
    logic [4*P_AW-1:0] c2_act_addr;
    logic signed [31:0] c2_act_data;

    logic c2_out_valid;
    logic [C2_O_AW-1:0] c2_out_addr;
    logic signed [31:0] c2_out_acc;
    logic [7:0] c2_q;
    logic c2_invalid;
    // Select the Q24 scale at the layer transition, not in the
    // combinational multiply path. It remains stable throughout each job.
    logic signed [31:0] active_multiplier_reg;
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

    // One complete four-lane engine and one Q24 block are time-shared.
    // ST_CONV1 remains active through pool replay; ST_CONV2 starts only
    // after replay completes. External ROM ports keep their old widths.
    localparam integer SH_AW = IMG_AW > P_AW ? IMG_AW : P_AW;
    localparam integer SH_WAW = C1_W_AW > C2_W_AW ? C1_W_AW : C2_W_AW;
    localparam integer SH_BAW = C1_B_AW > C2_B_AW ? C1_B_AW : C2_B_AW;
    localparam integer C1_O_AW = IMG_W*IMG_H*C1<=1 ? 1 : $clog2(IMG_W*IMG_H*C1);
    localparam integer SH_OAW = C1_O_AW > C2_O_AW ? C1_O_AW : C2_O_AW;
    // Registered routing phase. It is updated only on successful job
    // start/layer handoff, remains stable while ROM responses are consumed,
    // and need not be decoded from the main FSM on the MAC datapath.
    // During FC/idle the engine issues no requests.
    logic second_layer;
    wire engine_start1, engine_ready1;
    wire engine_busy, engine_done, engine_error, engine_valid;
    wire [SH_OAW-1:0] engine_addr;
    wire signed [31:0] engine_acc;
    wire [3:0] engine_act_req, engine_weight_req;
    wire [4*SH_AW-1:0] engine_act_addr;
    wire [4*SH_WAW-1:0] engine_weight_addr;
    wire engine_bias_req;
    wire [SH_BAW-1:0] engine_bias_addr;
    wire [7:0] engine_q;
    wire engine_invalid;

    assign img_req_o = second_layer ? 4'b0 : engine_act_req;
    assign c1_weight_req_o = second_layer ? 4'b0 : engine_weight_req;
    assign c2_act_req = second_layer ? engine_act_req : 4'b0;
    assign c2_weight_req_o = second_layer ? engine_weight_req : 4'b0;
    for (genvar lane=0; lane<4; lane=lane+1) begin : shared_rom_route
        assign img_addr_o[lane*IMG_AW +: IMG_AW] = engine_act_addr[lane*SH_AW +: IMG_AW];
        assign c2_act_addr[lane*P_AW +: P_AW] = engine_act_addr[lane*SH_AW +: P_AW];
        assign c1_weight_addr_o[lane*C1_W_AW +: C1_W_AW] = engine_weight_addr[lane*SH_WAW +: C1_W_AW];
        assign c2_weight_addr_o[lane*C2_W_AW +: C2_W_AW] = engine_weight_addr[lane*SH_WAW +: C2_W_AW];
    end
    assign c1_bias_req_o = !second_layer && engine_bias_req;
    assign c2_bias_req_o = second_layer && engine_bias_req;
    assign c1_bias_addr_o = engine_bias_addr[C1_B_AW-1:0];
    assign c2_bias_addr_o = engine_bias_addr[C2_B_AW-1:0];
    assign conv2_busy = second_layer && engine_busy;
    assign conv2_done = second_layer && engine_done;
    assign conv2_error = second_layer && engine_error;
    assign c2_out_valid = second_layer && engine_valid;
    assign c2_out_addr = engine_addr[C2_O_AW-1:0];
    assign c2_out_acc = engine_acc;
    assign c2_q = engine_q;
    assign c2_invalid = engine_invalid;

    plantvision_conv1_pool_pa2 #(
        .IN_W(IMG_W), .IN_H(IMG_H), .IN_C(C0), .OUT_C(C1),
        .BANKED_POOL(BANKED_POOL), .EXTERNAL_CONV(1)
    ) conv1_and_pool (
        .clk_50(clk_50), .rst_n(rst_n), .start_i(conv1_start),
        .multiplier_i(active_multiplier_reg),
        .busy_o(conv1_busy), .done_o(conv1_done),
        .error_o(conv1_error), .pooled_complete_o(conv1_complete),
        .act_req_o(), .act_addr_o(), .act_data_i(32'sd0),
        .weight_req_o(), .weight_addr_o(), .weight_data_i(32'sd0),
        .bias_req_o(), .bias_addr_o(), .bias_data_i(32'sd0),
        .pool_valid_o(c1_pool_valid), .pool_ready_i(1'b1),
        .pool_addr_o(c1_pool_addr), .pool_data_o(c1_pool_word),
        .pool_read_req_i(c2_act_req), .pool_read_addr_i(c2_act_addr),
        .pool_read_data_o(c2_act_data),
        .ext_start_o(engine_start1), .ext_ready_o(engine_ready1),
        .ext_busy_i(!second_layer && engine_busy),
        .ext_done_i(!second_layer && engine_done),
        .ext_error_i(!second_layer && engine_error),
        .ext_valid_i(!second_layer && engine_valid),
        .ext_addr_i(engine_addr[C1_O_AW-1:0]), .ext_acc_i(engine_acc),
        .ext_quantized_i(engine_q), .ext_invalid_i(engine_invalid)
    );

    plantvision_conv4_pa2 #(
        .IN_W(IMG_W), .IN_H(IMG_H), .IN_C(C0), .OUT_C(C1),
        .ACT_AW(SH_AW), .WGT_AW(SH_WAW), .BIAS_AW(SH_BAW), .OUT_AW(SH_OAW),
        .DUAL_LAYER(1), .W2(PW), .H2(PH), .IC2(C1), .OC2(C2)
    ) shared_conv (
        .clk_50(clk_50), .rst_n(rst_n),
        .start_i(second_layer ? conv2_start : engine_start1),
        .layer2_i(second_layer),
        .busy_o(engine_busy), .done_o(engine_done), .error_o(engine_error),
        .act_req_o(engine_act_req), .act_addr_o(engine_act_addr),
        .act_data_i(second_layer ? c2_act_data : img_data_i),
        .weight_req_o(engine_weight_req), .weight_addr_o(engine_weight_addr),
        .weight_data_i(second_layer ? c2_weight_data_i : c1_weight_data_i),
        .bias_req_o(engine_bias_req), .bias_addr_o(engine_bias_addr),
        .bias_data_i(second_layer ? c2_bias_data_i : c1_bias_data_i),
        .out_valid_o(engine_valid),
        .out_ready_i(second_layer ? 1'b1 : engine_ready1),
        .out_addr_o(engine_addr), .out_acc_o(engine_acc)
    );
    plantvision_relu_q24 shared_requant (
        .acc_i(engine_acc),
        .multiplier_i(active_multiplier_reg),
        .q_o(engine_q), .invalid_multiplier_o(engine_invalid)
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
            second_layer <= 1'b0;
            busy_o <= 1'b0;
            done_o <= 1'b0;
            error_o <= 1'b0;
            result_valid_o <= 1'b0;
            class_id_o <= 1'b0;
            score0_o <= 32'sd0;
            score1_o <= 32'sd0;
            conv1_start <= 1'b0;
            conv2_start <= 1'b0;
            active_multiplier_reg <= 32'sd0;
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
                            second_layer <= 1'b0;
                            active_multiplier_reg <= conv1_q24_i;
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
                            // Conv1 replay is finished and Conv2 start is
                            // sampled on the next edge; no additional wait.
                            second_layer <= 1'b1;
                            active_multiplier_reg <= c2_multiplier_reg;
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

/**
 * plantvision_conv1_pool_pa1 — Conv1 accumulator → ReLU/Q24 → 2x2 pool.
 *
 * Candidate PA1 integration only: SAME Convolution3×3 at stride 1 is
 * delegated to plantvision_conv_pa1, which uses one signed INT8 MAC.
 * Conv1 produces post-ReLU/Q24 activations sequentially in CHW order.
 * A streamed 2x2 MaxPool folds adjacent horizontal values, then combines
 * their maxima across two rows using only POOL_W row-max bytes.
 * Completed pool values are stored in CHW synchronous pool RAM for Conv2.
 * No full-resolution feature-map buffer is instantiated.
 *
 * External memory semantics match plantvision_conv_pa1: one-cycle read
 * latency, separate activation / weight / bias request ports.
 *
 * Pool output stream is valid/ready. Pool buffer read port samples address
 * on positive edge when read_req_i=1; data appears after that edge. Buffer
 * contents are valid only when pooled_complete_o=1 (after final handshake).
 * start_i while busy_o=1 is ignored. On reset/new start, pooled_complete_o
 * clears. Error is sticky to next START/reset; no pooled completion on error.
 *
 * No Q24 parameter update during inference: multiplier_i is latched when
 * START is accepted, must be positive signed INT32. No input image / weight
 * memory is instantiated here, and no Conv2/GAP/FC/VGA is implemented.
 *
 * Parameter restriction: IN_W and IN_H must both be positive and even,
 * IN_C and OUT_C must be positive. Current expected Conv1: 32x32x3 -> 4,
 * pool output: 16x16x4. A different shape needs independent review.
 */
module plantvision_conv1_pool_pa1 #(
    parameter integer IN_W    = 32,
    parameter integer IN_H    = 32,
    parameter integer IN_C    = 3,
    parameter integer OUT_C   = 4,
    parameter integer ACT_AW  = ((IN_W*IN_H*IN_C) <= 1) ? 1 : $clog2(IN_W*IN_H*IN_C),
    parameter integer WGT_AW  = ((OUT_C*IN_C*9) <= 1) ? 1 : $clog2(OUT_C*IN_C*9),
    parameter integer BIAS_AW = (OUT_C <= 1) ? 1 : $clog2(OUT_C),
    parameter integer POOL_AW = ((OUT_C*(IN_H/2)*(IN_W/2)) <= 1) ? 1 :
                                 $clog2(OUT_C*(IN_H/2)*(IN_W/2))
) (
    input  logic                       clk_50,
    input  logic                       rst_n,
    input  logic                       start_i,
    input  logic signed [31:0]         multiplier_i,
    output logic                       busy_o,
    output logic                       done_o,
    output logic                       error_o,
    output logic                       pooled_complete_o,

    output logic                       act_req_o,
    output logic [ACT_AW-1:0]          act_addr_o,
    input  logic signed [7:0]          act_data_i,

    output logic                       weight_req_o,
    output logic [WGT_AW-1:0]          weight_addr_o,
    input  logic signed [7:0]          weight_data_i,

    output logic                       bias_req_o,
    output logic [BIAS_AW-1:0]         bias_addr_o,
    input  logic signed [31:0]         bias_data_i,

    output logic                       pool_valid_o,
    input  logic                       pool_ready_i,
    output logic [POOL_AW-1:0]         pool_addr_o,
    output logic signed [7:0]          pool_data_o,

    input  logic                       pool_read_req_i,
    input  logic [POOL_AW-1:0]         pool_read_addr_i,
    output logic signed [7:0]          pool_read_data_o
);
    localparam integer POOL_W    = IN_W/2;
    localparam integer POOL_H    = IN_H/2;
    localparam integer POOL_COUNT = OUT_C * POOL_H * POOL_W;
    localparam integer X_W = (POOL_W <= 1) ? 1 : $clog2(POOL_W);
    localparam integer Y_W = (POOL_H <= 1) ? 1 : $clog2(POOL_H);
    localparam integer C_W = (OUT_C <= 1) ? 1 : $clog2(OUT_C);
    localparam integer STREAM_X_W = (IN_W <= 1) ? 1 : $clog2(IN_W);
    localparam integer STREAM_Y_W = (IN_H <= 1) ? 1 : $clog2(IN_H);
    localparam integer OUT_AW = (OUT_C*IN_H*IN_W <= 1) ? 1 : $clog2(OUT_C*IN_H*IN_W);

    typedef enum logic [1:0] {
        ST_IDLE      = 2'd0,
        ST_RUN       = 2'd1,
        ST_POOL_REQ  = 2'd2,
        ST_POOL_OUT  = 2'd3
    } state_t;

    state_t state;
    logic conv_start;
    logic conv_busy, conv_done, conv_error;
    logic conv_out_valid, conv_out_ready;
    logic [OUT_AW-1:0] conv_out_addr;
    logic signed [31:0] conv_out_acc;
    logic signed [31:0] active_multiplier;
    logic [7:0] quantized;
    logic invalid_multiplier;
    // Only the completed 16x16xC1 pooled feature map is retained for Conv2.
    logic [7:0] pooled_mem [0:POOL_COUNT-1];
    // During even input rows, hold the max of each horizontal pixel pair.
    // During odd rows, compare against this previous-row max and write pool RAM.
    logic [7:0] row_max [0:POOL_W-1];
    logic [7:0] horizontal_first;
    logic [7:0] horizontal_pair_max;
    logic [7:0] vertical_pair_max;
    logic [STREAM_X_W-1:0] stream_x;
    logic [STREAM_Y_W-1:0] stream_y;
    logic [POOL_AW-1:0] stream_pool_addr;

    logic [X_W-1:0] pool_x;
    logic [Y_W-1:0] pool_y;
    logic [C_W-1:0] pool_c;
    logic [7:0] pool_result;
    logic final_pool_output;

    // Verification-only CHW address/transaction contract. These counters and
    // fatal checks are excluded entirely from Yosys synthesis by SYNTHESIS.
    // An upstream Conv1 scheduler changing output order must fail fast,
    // rather than silently assigning maxima to the wrong pool addresses.
`ifndef SYNTHESIS
    integer accepted_feature_count;
    always @(posedge clk_50) begin
        if (!rst_n) begin
            accepted_feature_count <= 0;
        end else if (state == ST_IDLE && start_i) begin
            accepted_feature_count <= 0;
        end else begin
            if (state == ST_RUN && conv_out_valid && conv_out_ready) begin
                if (conv_out_addr !== accepted_feature_count)
                    $fatal(1, "Conv1 CHW stream address mismatch: got %0d expected %0d",
                           conv_out_addr, accepted_feature_count);
                accepted_feature_count <= accepted_feature_count + 1;
            end
            if (state == ST_RUN && conv_done && !conv_error &&
                !invalid_multiplier &&
                accepted_feature_count != OUT_C*IN_H*IN_W)
                $fatal(1, "Conv1 CHW stream incomplete: %0d of %0d",
                       accepted_feature_count, OUT_C*IN_H*IN_W);
        end
    end
`endif

    assign conv_out_ready = (state == ST_RUN);
    assign pool_valid_o = (state == ST_POOL_OUT);
    assign pool_data_o = $signed(pool_result);
    assign pool_addr_o = (pool_c * POOL_H + pool_y) * POOL_W + pool_x;
    assign final_pool_output = (pool_c == OUT_C-1 &&
                                pool_y == POOL_H-1 && pool_x == POOL_W-1);
    assign horizontal_pair_max =
        (quantized > horizontal_first) ? quantized : horizontal_first;
    assign vertical_pair_max =
        (horizontal_pair_max > row_max[stream_x >> 1]) ?
            horizontal_pair_max : row_max[stream_x >> 1];

    plantvision_conv_pa1 #(
        .IN_W(IN_W), .IN_H(IN_H), .IN_C(IN_C), .OUT_C(OUT_C)
    ) conv (
        .clk_50(clk_50),
        .rst_n(rst_n),
        .start_i(conv_start),
        .busy_o(conv_busy),
        .done_o(conv_done),
        .error_o(conv_error),
        .act_req_o(act_req_o),
        .act_addr_o(act_addr_o),
        .act_data_i(act_data_i),
        .weight_req_o(weight_req_o),
        .weight_addr_o(weight_addr_o),
        .weight_data_i(weight_data_i),
        .bias_req_o(bias_req_o),
        .bias_addr_o(bias_addr_o),
        .bias_data_i(bias_data_i),
        .out_valid_o(conv_out_valid),
        .out_ready_i(conv_out_ready),
        .out_addr_o(conv_out_addr),
        .out_acc_o(conv_out_acc)
    );

    plantvision_relu_q24 relu_q24 (
        .acc_i(conv_out_acc),
        .multiplier_i(active_multiplier),
        .q_o(quantized),
        .invalid_multiplier_o(invalid_multiplier)
    );

    // Streamed CHW 2x2 maximum: the Conv1 scheduler emits each tap in
    // (channel, row, column) order, and advances ONLY on valid & ready.
    // The first horizontal pixel is retained; the second forms one pair.
    // The even row writes per-column pair maxima into row_max, while the
    // corresponding odd row completes the 2x2 maximum into pooled_mem.
    // The row buffer is overwritten at each new channel's even row.
    always_ff @(posedge clk_50) begin
        if (rst_n && state == ST_RUN && conv_out_valid && conv_out_ready) begin
            if (!stream_x[0])
                horizontal_first <= quantized;
            else if (!stream_y[0])
                row_max[stream_x >> 1] <= horizontal_pair_max;
            if (stream_x[0] && stream_y[0])
                pooled_mem[stream_pool_addr] <= vertical_pair_max;
        end
        if (rst_n && state == ST_POOL_REQ)
            pool_result <= pooled_mem[pool_addr_o];
        if (rst_n && pool_read_req_i)
            pool_read_data_o <= $signed(pooled_mem[pool_read_addr_i]);
    end

    always_ff @(posedge clk_50) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            busy_o <= 1'b0;
            done_o <= 1'b0;
            error_o <= 1'b0;
            pooled_complete_o <= 1'b0;
            conv_start <= 1'b0;
            active_multiplier <= 32'sd0;
            pool_x <= '0;
            pool_y <= '0;
            pool_c <= '0;
            stream_x <= '0;
            stream_y <= '0;
            stream_pool_addr <= '0;
        end else begin
            done_o <= 1'b0;
            conv_start <= 1'b0;
            case (state)
                ST_IDLE: begin
                    if (start_i) begin
                        error_o <= 1'b0;
                        pooled_complete_o <= 1'b0;
                        pool_x <= '0;
                        pool_y <= '0;
                        pool_c <= '0;
                        stream_x <= '0;
                        stream_y <= '0;
                        stream_pool_addr <= '0;
                        if (multiplier_i <= 0) begin
                            // Invalid Q24: do not start the convolution.
                            error_o <= 1'b1;
                            done_o <= 1'b1;
                            busy_o <= 1'b0;
                        end else begin
                            active_multiplier <= multiplier_i;
                            conv_start <= 1'b1;
                            busy_o <= 1'b1;
                            state <= ST_RUN;
                        end
                    end
                end
                ST_RUN: begin
                    if (conv_out_valid && conv_out_ready) begin
                        // Conv1 output order is OC, Y, X. stream_y wraps
                        // at the end of each channel; every odd row/column
                        // advances the sequential pooled-memory write index.
                        if (stream_x[0] && stream_y[0])
                            stream_pool_addr <= stream_pool_addr + 1'b1;
                        if (stream_x == IN_W-1) begin
                            stream_x <= '0;
                            if (stream_y == IN_H-1)
                                stream_y <= '0;
                            else
                                stream_y <= stream_y + 1'b1;
                        end else begin
                            stream_x <= stream_x + 1'b1;
                        end
                    end
                    if (conv_done) begin
                        if (conv_error || invalid_multiplier) begin
                            error_o <= 1'b1;
                            busy_o <= 1'b0;
                            done_o <= 1'b1;
                            state <= ST_IDLE;
                        end else begin
                            state <= ST_POOL_REQ;
                        end
                    end
                end
                ST_POOL_REQ: state <= ST_POOL_OUT;
                ST_POOL_OUT: begin
                    if (pool_ready_i) begin
                        if (final_pool_output) begin
                            busy_o <= 1'b0;
                            done_o <= 1'b1;
                            pooled_complete_o <= 1'b1;
                            state <= ST_IDLE;
                        end else begin
                            if (pool_x == POOL_W-1) begin
                                pool_x <= '0;
                                if (pool_y == POOL_H-1) begin
                                    pool_y <= '0;
                                    pool_c <= pool_c + 1'b1;
                                end else begin
                                    pool_y <= pool_y + 1'b1;
                                end
                            end else begin
                                pool_x <= pool_x + 1'b1;
                            end
                            state <= ST_POOL_REQ;
                        end
                    end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule
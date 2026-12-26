/* PA2 Conv1 4-MAC + streaming ReLU/Q24/MaxPool. BANKED_POOL=0 retains arbitrary four-read replicas; BANKED_POOL=1 uses four conflict-free banks for the full CNN consecutive-tap schedule. No mapped memory/STA claim. */
module plantvision_conv1_pool_pa2 #(
    parameter integer IN_W    = 32,
    parameter integer IN_H    = 32,
    parameter integer IN_C    = 3,
    parameter integer OUT_C   = 4,
    parameter integer ACT_AW  = ((IN_W*IN_H*IN_C) <= 1) ? 1 : $clog2(IN_W*IN_H*IN_C),
    parameter integer WGT_AW  = ((OUT_C*IN_C*9) <= 1) ? 1 : $clog2(OUT_C*IN_C*9),
    parameter integer BIAS_AW = (OUT_C <= 1) ? 1 : $clog2(OUT_C),
    parameter integer POOL_AW = ((OUT_C*(IN_H/2)*(IN_W/2)) <= 1) ? 1 :
                                 $clog2(OUT_C*(IN_H/2)*(IN_W/2)),
    // Default standalone port contract remains arbitrary four reads.
    // Banked mode is internal to the consecutive-tap CNN scheduler.
    parameter integer BANKED_POOL = 0,
    parameter integer EXTERNAL_CONV = 0
) (
    input  logic                       clk_50,
    input  logic                       rst_n,
    input  logic                       start_i,
    input  logic signed [31:0]         multiplier_i,
    output logic                       busy_o,
    output logic                       done_o,
    output logic                       error_o,
    output logic                       pooled_complete_o,

    output logic [3:0]                 act_req_o,
    output logic [4*ACT_AW-1:0]        act_addr_o,
    input  logic signed [31:0]         act_data_i,

    output logic [3:0]                 weight_req_o,
    output logic [4*WGT_AW-1:0]        weight_addr_o,
    input  logic signed [31:0]         weight_data_i,

    output logic                       bias_req_o,
    output logic [BIAS_AW-1:0]         bias_addr_o,
    input  logic signed [31:0]         bias_data_i,

    output logic                       pool_valid_o,
    input  logic                       pool_ready_i,
    output logic [POOL_AW-1:0]         pool_addr_o,
    output logic signed [7:0]          pool_data_o,

    input  logic [3:0]                 pool_read_req_i,
    input  logic [4*POOL_AW-1:0]       pool_read_addr_i,
    output logic signed [31:0]        pool_read_data_o,
    // Optional shared engine: pool FSM still controls start and replay.
    output wire ext_start_o,
    output wire ext_ready_o,
    input logic ext_busy_i, ext_done_i, ext_error_i, ext_valid_i,
    input logic [((OUT_C*IN_H*IN_W<=1)?1:$clog2(OUT_C*IN_H*IN_W))-1:0] ext_addr_i,
    input logic signed [31:0] ext_acc_i,
    input logic [7:0] ext_quantized_i,
    input logic ext_invalid_i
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

    assign ext_start_o = conv_start;
    assign ext_ready_o = conv_out_ready;
    generate
        if (EXTERNAL_CONV != 0) begin : external_conv
            assign conv_busy = ext_busy_i;
            assign conv_done = ext_done_i;
            assign conv_error = ext_error_i;
            assign conv_out_valid = ext_valid_i;
            assign conv_out_addr = ext_addr_i;
            assign conv_out_acc = ext_acc_i;
            assign quantized = ext_quantized_i;
            assign invalid_multiplier = ext_invalid_i;
            assign act_req_o = '0;
            assign act_addr_o = '0;
            assign weight_req_o = '0;
            assign weight_addr_o = '0;
            assign bias_req_o = 1'b0;
            assign bias_addr_o = '0;
        end else begin : local_conv
        plantvision_conv4_pa2 #(
            .IN_W(IN_W), .IN_H(IN_H), .IN_C(IN_C), .OUT_C(OUT_C)
        ) conv (
            .clk_50(clk_50),
            .rst_n(rst_n),
            .start_i(conv_start), .layer2_i(1'b0),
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

        end
    endgenerate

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
        end
    end

    wire pool_write = rst_n && state == ST_RUN &&
        conv_out_valid && conv_out_ready && stream_x[0] && stream_y[0];

    generate
        if (BANKED_POOL == 0) begin : replicated_pool
            // Legacy arbitrary-address interface: four complete replicas.
            logic [7:0] pooled_mem [0:3][0:POOL_COUNT-1];
            wire [POOL_AW-1:0] replica0_read_addr =
                (state == ST_POOL_REQ) ? pool_addr_o : pool_read_addr_i[0 +: POOL_AW];
            wire [7:0] replica0_read_word = pooled_mem[0][replica0_read_addr];
            always_ff @(posedge clk_50) begin
                if (pool_write)
                    for (integer replica = 0; replica < 4; replica = replica + 1)
                        pooled_mem[replica][stream_pool_addr] <= vertical_pair_max;
                if (rst_n && state == ST_POOL_REQ)
                    pool_result <= replica0_read_word;
                else if (rst_n && pool_read_req_i[0])
                    pool_read_data_o[0 +: 8] <= replica0_read_word;
            end
            for (genvar lane = 1; lane < 4; lane = lane + 1) begin : read_lanes
                always_ff @(posedge clk_50)
                    if (rst_n && pool_read_req_i[lane])
                        pool_read_data_o[lane*8 +: 8] <=
                            pooled_mem[lane][pool_read_addr_i[lane*POOL_AW +: POOL_AW]];
            end
        end else begin : banked_pool
            // For CHW coordinate (c,y,x), bank = (9*c+3*y+x) mod 4.
            // The consecutive 3x3 taps have distinct banks, even across
            // channel boundaries; padding lanes are not requested.
            // This is NOT an arbitrary four-address memory. Replay and
            // Conv2 reads are mutually exclusive in the full CNN.
            localparam integer ROW_WORDS = (POOL_W+3)/4;
            localparam integer BANK_DEPTH = OUT_C*POOL_H*ROW_WORDS;
            localparam integer BANK_AW = BANK_DEPTH <= 1 ? 1 : $clog2(BANK_DEPTH);
            function automatic [1:0] addr_bank(input [POOL_AW-1:0] addr);
                addr_bank = 9*(addr/(POOL_W*POOL_H)) +
                            3*((addr/POOL_W)%POOL_H) + (addr%POOL_W);
            endfunction
            function automatic [BANK_AW-1:0] addr_row(input [POOL_AW-1:0] addr);
                addr_row = (addr/POOL_W)*ROW_WORDS + (addr%POOL_W)/4;
            endfunction

            wire [1:0] wr_bank = addr_bank(stream_pool_addr);
            wire [BANK_AW-1:0] wr_row = addr_row(stream_pool_addr);
            wire [1:0] replay_bank = addr_bank(pool_addr_o);
            wire [BANK_AW-1:0] replay_row = addr_row(pool_addr_o);
            wire [1:0] lane_bank [0:3];
            wire [BANK_AW-1:0] lane_row [0:3];
            wire [7:0] bank_word [0:3];

            for (genvar lane = 0; lane < 4; lane = lane + 1) begin : lane_decode
                assign lane_bank[lane] =
                    addr_bank(pool_read_addr_i[lane*POOL_AW +: POOL_AW]);
                assign lane_row[lane] =
                    addr_row(pool_read_addr_i[lane*POOL_AW +: POOL_AW]);
                // Register at the same edge as the replicated implementation.
                // Unrequested lanes hold; no extra cycle in the CNN path.
                always_ff @(posedge clk_50)
                    if (rst_n && pool_read_req_i[lane] && state != ST_POOL_REQ)
                        pool_read_data_o[lane*8 +: 8] <= bank_word[lane_bank[lane]];
            end

            for (genvar bank = 0; bank < 4; bank = bank + 1) begin : banks
                logic [7:0] mem [0:BANK_DEPTH-1];
                logic [BANK_AW-1:0] read_row;
                // Single address mux and single read expression per bank.
                always @* begin
                    read_row = '0;
                    if (state == ST_POOL_REQ) begin
                        if (replay_bank == bank)
                            read_row = replay_row;
                    end else begin
                        for (integer lane = 0; lane < 4; lane = lane + 1)
                            if (pool_read_req_i[lane] && lane_bank[lane] == bank)
                                read_row = lane_row[lane];
                    end
                end
                assign bank_word[bank] = mem[read_row];
                always_ff @(posedge clk_50)
                    if (pool_write && wr_bank == bank)
                        mem[wr_row] <= vertical_pair_max;
            end

            always_ff @(posedge clk_50)
                if (rst_n && state == ST_POOL_REQ)
                    pool_result <= bank_word[replay_bank];

`ifndef SYNTHESIS
            // Developer invariants only, not an independent acceptance TB.
            always @(posedge clk_50) begin
                if (rst_n && |pool_read_req_i) begin
                    if (!pooled_complete_o || state != ST_IDLE)
                        $fatal(1, "Banked pool read before replay complete");
                    for (integer i = 0; i < 4; i = i + 1)
                        if (pool_read_req_i[i]) begin
                            if (pool_read_addr_i[i*POOL_AW +: POOL_AW] >= POOL_COUNT)
                                $fatal(1, "Banked pool address out of bounds");
                            for (integer j = i+1; j < 4; j = j + 1)
                                if (pool_read_req_i[j] && lane_bank[i] == lane_bank[j])
                                    $fatal(1, "Banked pool conflict lanes %0d %0d", i, j);
                        end
                end
            end
`endif
        end
    endgenerate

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

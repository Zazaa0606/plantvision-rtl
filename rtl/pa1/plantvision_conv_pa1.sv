/**
 * plantvision_conv_pa1 — one-MAC SAME-padded signed INT8 convolution scheduler.
 *
 * Candidate PA1 building block; this is NOT the full CNN classifier.
 * Computes one signed INT32 pre-ReLU accumulator per output feature.
 *
 * Memory contract:
 *   - Three independent one-cycle synchronous read-only ports. req and addr
 *     are sampled on a rising edge; data becomes valid AFTER that edge and
 *     stays stable through the NEXT rising edge. No memory ready/backpressure.
 *   - Activation addresses are CHW: (ic*IN_H + y)*IN_W + x.
 *   - Weight addresses are OIHW: ((oc*IN_C + ic)*3 + ky)*3 + kx.
 *   - Bias address is oc; signed INT32, loaded before first weight tap.
 *   - For SAME zero padding, activation request is suppressed and operand 0
 *     is forwarded to MAC. Weight request remains asserted for padded taps.
 *
 * Protocol:
 *   - Synchronous active-low rst_n.
 *   - start_i accepted ONLY when busy_o=0; start while busy is ignored.
 *   - out_valid_o, out_acc_o, out_addr_o stay stable until out_ready_i=1.
 *     out_addr_o orders results OC, Y, X (each output is an INT32 word).
 *   - done_o pulses after last output handshake, or on overflow abort;
 *     error_o stays set on overflow until next START/reset.
 *   - No silent signed INT32 wraparound: MAC detects overflow and the
 *     controller aborts without sending the bad output.
 *   - ReLU, Q24 requantization, pool, GAP, FC and image buffer are downstream.
 *
 * Verification: implementer smoke checks only; an independent acceptance
 * testbench, bit-exact full CNN comparison, synthesis and PPA are pending.
 */
module plantvision_conv_pa1 #(
    parameter integer IN_W    = 32,
    parameter integer IN_H    = 32,
    parameter integer IN_C    = 3,
    parameter integer OUT_C   = 4,
    parameter integer ACT_AW  = ((IN_W*IN_H*IN_C) <= 1) ? 1 : $clog2(IN_W*IN_H*IN_C),
    parameter integer WGT_AW  = ((OUT_C*IN_C*9) <= 1) ? 1 : $clog2(OUT_C*IN_C*9),
    parameter integer BIAS_AW = (OUT_C <= 1) ? 1 : $clog2(OUT_C),
    parameter integer OUT_AW  = ((OUT_C*IN_W*IN_H) <= 1) ? 1 : $clog2(OUT_C*IN_W*IN_H)
) (
    input  logic                     clk_50,
    input  logic                     rst_n,
    input  logic                     start_i,
    output logic                     busy_o,
    output logic                     done_o,
    output logic                     error_o,

    output logic                     act_req_o,
    output logic [ACT_AW-1:0]        act_addr_o,
    input  logic signed [7:0]        act_data_i,

    output logic                     weight_req_o,
    output logic [WGT_AW-1:0]        weight_addr_o,
    input  logic signed [7:0]        weight_data_i,

    output logic                     bias_req_o,
    output logic [BIAS_AW-1:0]       bias_addr_o,
    input  logic signed [31:0]       bias_data_i,

    output logic                     out_valid_o,
    input  logic                     out_ready_i,
    output logic [OUT_AW-1:0]        out_addr_o,
    output logic signed [31:0]       out_acc_o
);

    localparam integer X_W = (IN_W <= 1) ? 1 : $clog2(IN_W);
    localparam integer Y_W = (IN_H <= 1) ? 1 : $clog2(IN_H);
    localparam integer C_W = (IN_C <= 1) ? 1 : $clog2(IN_C);
    localparam integer O_W = (OUT_C <= 1) ? 1 : $clog2(OUT_C);

    typedef enum logic [2:0] {
        ST_IDLE       = 3'd0,
        ST_BIAS_REQ   = 3'd1,
        ST_BIAS_LOAD  = 3'd2,
        ST_TAP_REQ    = 3'd3,
        ST_TAP_APPLY  = 3'd4,
        ST_TAP_CHECK  = 3'd5,
        ST_OUTPUT     = 3'd6
    } state_t;

    state_t state;
    logic [X_W-1:0] out_x;
    logic [Y_W-1:0] out_y;
    logic [O_W-1:0] out_c;
    logic [C_W-1:0] tap_c;
    logic [1:0] tap_y, tap_x;
    integer source_y, source_x;
    logic inside_image;
    logic is_last_tap, is_last_output;
    logic mac_clear, mac_enable;
    logic signed [31:0] mac_acc;
    logic mac_overflow;

    always_comb begin
        source_x = $signed({1'b0, out_x}) + $signed({1'b0, tap_x}) - 1;
        source_y = $signed({1'b0, out_y}) + $signed({1'b0, tap_y}) - 1;
    end

    assign inside_image = (source_x >= 0 && source_x < IN_W &&
                           source_y >= 0 && source_y < IN_H);

    assign bias_req_o    = (state == ST_BIAS_REQ);
    assign bias_addr_o   = out_c;

    assign weight_req_o  = (state == ST_TAP_REQ);
    assign weight_addr_o = ((out_c * IN_C + tap_c) * 9
                            + tap_y * 3 + tap_x);

    assign act_req_o     = (state == ST_TAP_REQ) && inside_image;
    assign act_addr_o    = inside_image ?
        ((tap_c * IN_H + source_y) * IN_W + source_x) : '0;

    assign mac_clear      = (state == ST_BIAS_LOAD);
    assign mac_enable     = (state == ST_TAP_APPLY);
    assign is_last_tap    = (tap_c == IN_C-1 && tap_y == 2 && tap_x == 2);
    assign is_last_output = (out_c == OUT_C-1 &&
                             out_y == IN_H-1 && out_x == IN_W-1);

    assign out_valid_o = (state == ST_OUTPUT);
    assign out_addr_o  = (out_c * IN_H + out_y) * IN_W + out_x;
    assign out_acc_o   = mac_acc;

    plantvision_mac_s8 mac (
        .clk_50         (clk_50),
        .rst_n          (rst_n),
        .clear_i        (mac_clear),
        .bias_i         (bias_data_i),
        .mac_valid_i    (mac_enable),
        .activation_i   (inside_image ? act_data_i : 8'sd0),
        .weight_i       (weight_data_i),
        .acc_o          (mac_acc),
        .mac_valid_o    (),
        .overflow_o     (mac_overflow)
    );

    always_ff @(posedge clk_50) begin
        if (!rst_n) begin
            state   <= ST_IDLE;
            busy_o  <= 1'b0;
            done_o  <= 1'b0;
            error_o <= 1'b0;
            out_x   <= '0;
            out_y   <= '0;
            out_c   <= '0;
            tap_x   <= '0;
            tap_y   <= '0;
            tap_c   <= '0;
        end else begin
            done_o <= 1'b0;
            case (state)
                ST_IDLE: begin
                    if (start_i) begin
                        busy_o  <= 1'b1;
                        error_o <= 1'b0;
                        out_x   <= '0;
                        out_y   <= '0;
                        out_c   <= '0;
                        tap_x   <= '0;
                        tap_y   <= '0;
                        tap_c   <= '0;
                        state   <= ST_BIAS_REQ;
                    end
                end
                ST_BIAS_REQ:  state <= ST_BIAS_LOAD;
                ST_BIAS_LOAD: state <= ST_TAP_REQ;
                ST_TAP_REQ:  state <= ST_TAP_APPLY;
                ST_TAP_APPLY: state <= ST_TAP_CHECK;
                ST_TAP_CHECK: begin
                    if (mac_overflow) begin
                        error_o <= 1'b1;
                        done_o  <= 1'b1;
                        busy_o  <= 1'b0;
                        state   <= ST_IDLE;
                    end else if (is_last_tap) begin
                        state <= ST_OUTPUT;
                    end else begin
                        if (tap_x == 2) begin
                            tap_x <= '0;
                            if (tap_y == 2) begin
                                tap_y <= '0;
                                tap_c <= tap_c + 1'b1;
                            end else begin
                                tap_y <= tap_y + 1'b1;
                            end
                        end else begin
                            tap_x <= tap_x + 1'b1;
                        end
                        state <= ST_TAP_REQ;
                    end
                end
                ST_OUTPUT: begin
                    if (out_ready_i) begin
                        if (is_last_output) begin
                            busy_o <= 1'b0;
                            done_o <= 1'b1;
                            state  <= ST_IDLE;
                        end else begin
                            if (out_x == IN_W-1) begin
                                out_x <= '0;
                                if (out_y == IN_H-1) begin
                                    out_y <= '0;
                                    out_c <= out_c + 1'b1;
                                end else begin
                                    out_y <= out_y + 1'b1;
                                end
                            end else begin
                                out_x <= out_x + 1'b1;
                            end
                            tap_c <= '0;
                            tap_y <= '0;
                            tap_x <= '0;
                            state <= ST_BIAS_REQ;
                        end
                    end
                end
                default: state <= ST_IDLE;
            endcase
        end
    end

endmodule

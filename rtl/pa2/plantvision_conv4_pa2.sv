/**
 * plantvision_conv4_pa2 â€” four-lane SAME-padded signed INT8 convolution.
 *
 * First PA2 building block (not yet an integrated 4-MAC TinyCNN or VGA top).
 * Arithmetic, CHW output, OIHW weights, overflow policy and valid/ready
 * handshake intentionally match plantvision_conv_pa1. Four consecutive taps
 * of ONE output are issued concurrently, then accumulated IN TAP ORDER.
 * Sequential prefix overflow checks preserve PA1's abort-on-overflow rule;
 * no reassociation is allowed to hide an intermediate INT32 overflow.
 *
 * Memory: FOUR independent registered one-cycle read ports for activations
 * and weights, one registered bias port. Each lane has its own req/addr.
 * Addresses and data are packed little-lane-first: lane k occupies bits
 * [k*AW +: AW] for an address, [k*8 +: 8] for an INT8 datum.
 * When padding lies outside the image, act_req=0 and MAC operand is zero.
 * Trailing taps beyond 9*IN_C have both requests deasserted and do not MAC.
 * At the edge during ST_TAP_REQ ROMs sample requests and update output data;
 * the following ST_TAP_APPLY edge consumes that registered data.
 * No memory-ready signal exists. A single-port ROM is NOT four read ports.
 * Experimental FSM: REQ -> APPLY, with next-tap or output decision in APPLY;
 * ordered prefix overflow still aborts before accumulator/tap advancement.
 *
 * This is candidate RTL only: independent PA2 numerical TB, integrated
 * pool/Conv2/FC, same-stimulus cycle comparison and mapped PPA remain open.
 */
module plantvision_conv4_pa2 #(
    parameter integer IN_W = 32,
    parameter integer IN_H = 32,
    parameter integer IN_C = 3,
    parameter integer OUT_C = 4,
    parameter integer ACT_AW = ((IN_W*IN_H*IN_C) <= 1) ? 1 : $clog2(IN_W*IN_H*IN_C),
    parameter integer WGT_AW = ((OUT_C*IN_C*9) <= 1) ? 1 : $clog2(OUT_C*IN_C*9),
    parameter integer BIAS_AW = (OUT_C <= 1) ? 1 : $clog2(OUT_C),
    parameter integer OUT_AW = ((OUT_C*IN_W*IN_H) <= 1) ? 1 : $clog2(OUT_C*IN_W*IN_H),
    parameter integer DUAL_LAYER = 0,
    parameter integer W2 = IN_W, H2 = IN_H, IC2 = IN_C, OC2 = OUT_C
) (
    input  logic clk_50,
    input  logic rst_n,
    input  logic start_i,
    output logic busy_o,
    output logic done_o,
    output logic error_o,

    output logic [3:0] act_req_o,
    output logic [4*ACT_AW-1:0] act_addr_o,
    input  logic signed [31:0] act_data_i,

    output logic [3:0] weight_req_o,
    output logic [4*WGT_AW-1:0] weight_addr_o,
    input  logic signed [31:0] weight_data_i,

    output logic bias_req_o,
    output logic [BIAS_AW-1:0] bias_addr_o,
    input  logic signed [31:0] bias_data_i,

    output logic out_valid_o,
    input  logic out_ready_i,
    output logic [OUT_AW-1:0] out_addr_o,
    output logic signed [31:0] out_acc_o,
    // Stable during a job. Standalone legacy instances ignore this input.
    input logic layer2_i
);
    localparam integer MAX_W = IN_W > W2 ? IN_W : W2;
    localparam integer MAX_H = IN_H > H2 ? IN_H : H2;
    localparam integer MAX_OC = OUT_C > OC2 ? OUT_C : OC2;
    localparam integer MAX_IC = IN_C > IC2 ? IN_C : IC2;
    localparam integer X_W = (MAX_W <= 1) ? 1 : $clog2(MAX_W);
    localparam integer Y_W = (MAX_H <= 1) ? 1 : $clog2(MAX_H);
    localparam integer O_W = (MAX_OC <= 1) ? 1 : $clog2(MAX_OC);
    wire second = DUAL_LAYER != 0 && layer2_i;
    wire [7:0] active_w = second ? W2 : IN_W;
    wire [7:0] active_h = second ? H2 : IN_H;
    wire [5:0] active_ic = second ? IC2 : IN_C;
    wire [5:0] active_oc = second ? OC2 : OUT_C;
    // One extra representable channel value indicates all taps are consumed.
    localparam integer C_W = (MAX_IC <= 1) ? 1 : $clog2(MAX_IC+1);

    generate
        if (IN_W < 1 || IN_W > 128 || IN_H < 1 || IN_H > 128 ||
            IN_C < 1 || IN_C > 32 || OUT_C < 1 || OUT_C > 32 ||
            (DUAL_LAYER != 0 && (W2 < 1 || W2 > 128 || H2 < 1 || H2 > 128 ||
             IC2 < 1 || IC2 > 32 || OC2 < 1 || OC2 > 32))) begin : bad_shape
            initial $fatal(1, "Unsupported PA2 convolution dimensions/channels");
        end
    endgenerate

    typedef enum logic [2:0] {
        ST_IDLE = 3'd0,
        ST_BIAS_REQ = 3'd1,
        ST_BIAS_LOAD = 3'd2,
        ST_TAP_REQ = 3'd3,
        ST_TAP_APPLY = 3'd4,
        ST_OUTPUT = 3'd6
    } state_t;

    state_t state;
    logic [X_W-1:0] out_x;
    logic [Y_W-1:0] out_y;
    logic [O_W-1:0] out_c;
    logic [C_W-1:0] tap_c;
    logic [1:0] tap_y;
    logic [1:0] tap_x;
    logic [C_W-1:0] lane_c [0:4];
    logic [1:0] lane_y [0:4];
    logic [1:0] lane_x [0:4];
    logic signed [31:0] acc;
    logic [3:0] lane_active;
    logic [3:0] lane_inside;
    // These flags describe the same registered ROM response as the data.
    // Capture while issuing requests, not in the arithmetic cycle.
    logic [3:0] active_q, inside_q;
    logic signed [15:0] products [0:3];
    logic signed [32:0] prefix [0:4];
    logic prefix_overflow;
    logic last_group, last_output;

    // Enumerate four consecutive taps using tiny radix-3 counters. Avoid
    // expensive division/modulo on a variable 32-bit flattened tap index.
    always_comb begin : addresses
        integer sy;
        integer sx;
        act_req_o = '0;
        act_addr_o = '0;
        weight_req_o = '0;
        weight_addr_o = '0;
        lane_active = '0;
        lane_inside = '0;
        lane_c[0] = tap_c;
        lane_y[0] = tap_y;
        lane_x[0] = tap_x;
        for (integer lane = 0; lane < 4; lane = lane + 1) begin
            sy = $unsigned(out_y) + $unsigned(lane_y[lane]) - 1;
            sx = $unsigned(out_x) + $unsigned(lane_x[lane]) - 1;
            lane_c[lane+1] = lane_c[lane];
            lane_y[lane+1] = lane_y[lane];
            lane_x[lane+1] = lane_x[lane];
            if (lane_c[lane] < active_ic) begin
                lane_active[lane] = 1'b1;
                weight_req_o[lane] = (state == ST_TAP_REQ);
                weight_addr_o[lane*WGT_AW +: WGT_AW] =
                    (second ? out_c * IC2 : out_c * IN_C) * 9 +
                    lane_c[lane] * 9 + lane_y[lane] * 3 + lane_x[lane];
                if (sx >= 0 && sx < active_w && sy >= 0 && sy < active_h) begin
                    lane_inside[lane] = 1'b1;
                    act_req_o[lane] = (state == ST_TAP_REQ);
                    act_addr_o[lane*ACT_AW +: ACT_AW] =
                        (second ? (lane_c[lane] * H2 + sy) * W2 :
                                  (lane_c[lane] * IN_H + sy) * IN_W) + sx;
                end
                if (lane_x[lane] == 2) begin
                    lane_x[lane+1] = 2'd0;
                    if (lane_y[lane] == 2) begin
                        lane_y[lane+1] = 2'd0;
                        lane_c[lane+1] = lane_c[lane] + 1'b1;
                    end else begin
                        lane_y[lane+1] = lane_y[lane] + 1'b1;
                    end
                end else begin
                    lane_x[lane+1] = lane_x[lane] + 1'b1;
                end
            end
        end
    end

    // Four signed INT8 products and narrow exact partial sums.
    // The maximum four-product magnitude fits signed 18 bits. Calculate
    // each ordered prefix against the SAME original accumulator in parallel
    // (not four serial 33-bit additions). Every prefix is still checked:
    // an intermediate overflow cancelled by a later tap must abort.
    logic signed [16:0] pair01, pair23;
    logic signed [17:0] partial [0:3];
    always_comb begin : accumulate
        for (integer lane = 0; lane < 4; lane = lane + 1) begin
            if (active_q[lane])
                products[lane] =
                    (inside_q[lane] ? $signed(act_data_i[lane*8 +: 8]) : 8'sd0) *
                    $signed(weight_data_i[lane*8 +: 8]);
            else
                products[lane] = 16'sd0;
        end
        pair01 = $signed({products[0][15], products[0]}) +
                 $signed({products[1][15], products[1]});
        pair23 = $signed({products[2][15], products[2]}) +
                 $signed({products[3][15], products[3]});
        partial[0] = {{2{products[0][15]}}, products[0]};
        partial[1] = {{1{pair01[16]}}, pair01};
        partial[2] = $signed({pair01[16], pair01}) +
                     $signed({{2{products[2][15]}}, products[2]});
        partial[3] = $signed({pair01[16], pair01}) +
                     $signed({pair23[16], pair23});
        prefix[0] = {acc[31], acc};
        prefix_overflow = 1'b0;
        for (integer lane = 0; lane < 4; lane = lane + 1) begin
            prefix[lane+1] = $signed({acc[31], acc}) +
                             $signed({{15{partial[lane][17]}}, partial[lane]});
            if (prefix[lane+1][32] != prefix[lane+1][31])
                prefix_overflow = 1'b1;
        end
    end

    assign bias_req_o = (state == ST_BIAS_REQ);
    assign bias_addr_o = out_c;
    assign out_valid_o = (state == ST_OUTPUT);
    assign out_addr_o = (second ? (out_c * H2 + out_y) * W2 : (out_c * IN_H + out_y) * IN_W) + out_x;
    assign out_acc_o = acc;
    assign last_group = (lane_c[4] == active_ic);
    assign last_output = (out_c == active_oc-1 && out_y == active_h-1 && out_x == active_w-1);

    always_ff @(posedge clk_50) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            busy_o <= 1'b0;
            done_o <= 1'b0;
            error_o <= 1'b0;
            out_x <= '0;
            out_y <= '0;
            out_c <= '0;
            tap_c <= '0;
            tap_y <= '0;
            tap_x <= '0;
            acc <= '0;
            active_q <= '0;
            inside_q <= '0;
        end else begin
            done_o <= 1'b0;
            case (state)
                ST_IDLE: if (start_i) begin
                    busy_o <= 1'b1;
                    error_o <= 1'b0;
                    out_x <= '0;
                    out_y <= '0;
                    out_c <= '0;
                    tap_c <= '0;
                    tap_y <= '0;
                    tap_x <= '0;
                    acc <= '0;
                    state <= ST_BIAS_REQ;
                end
                ST_BIAS_REQ: state <= ST_BIAS_LOAD;
                ST_BIAS_LOAD: begin
                    acc <= bias_data_i;
                    state <= ST_TAP_REQ;
                end
                ST_TAP_REQ: begin
                    active_q <= lane_active;
                    inside_q <= lane_inside;
                    state <= ST_TAP_APPLY;
                end
                ST_TAP_APPLY: begin
                    if (prefix_overflow) begin
                        error_o <= 1'b1;
                        done_o <= 1'b1;
                        busy_o <= 1'b0;
                        state <= ST_IDLE;
                    end else begin
                        // ROM data and ordered prefix-overflow status are
                        // already valid here. Advance taps at the same edge
                        // as acc, then issue the next registered ROM request.
                        // Final output is exposed only after acc updates.
                        acc <= prefix[4][31:0];
                        if (last_group) begin
                            state <= ST_OUTPUT;
                        end else begin
                            tap_c <= lane_c[4];
                            tap_y <= lane_y[4];
                            tap_x <= lane_x[4];
                            state <= ST_TAP_REQ;
                        end
                    end
                end
                ST_OUTPUT: if (out_ready_i) begin
                    if (last_output) begin
                        busy_o <= 1'b0;
                        done_o <= 1'b1;
                        state <= ST_IDLE;
                    end else begin
                        if (out_x == active_w-1) begin
                            out_x <= '0;
                            if (out_y == active_h-1) begin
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
                default: state <= ST_IDLE;
            endcase
        end
    end
endmodule

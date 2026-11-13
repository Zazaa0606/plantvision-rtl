/**
 * plantvision_mac_s8 — single-cycle signed 8x8 multiply-accumulate primitive.
 *
 * Architectural role:
 *   Reusable arithmetic element for PA1's single-MAC engine and four instances
 *   in PA2. This unit does not fetch weights or pixels, perform convolution
 *   address generation, or define a complete CNN layer.
 *
 * Port contract (all sampled on rising clk_50):
 *   rst_n       : synchronous active-low reset, highest priority
 *   clear_i     : begin a new dot product by loading signed bias_i into acc_o;
 *                 overrides mac_valid_i when both are high
 *   mac_valid_i : accept a paired signed activation_i and weight_i
 *   mac_valid_o : pulses high in the same registered cycle as the updated acc_o
 *   overflow_o  : sticky signed INT32 accumulation overflow flag; cleared only
 *                 by reset or clear_i. Overflow saturates to INT32 min/max and
 *                 later MAC operations are ignored until the next clear_i.
 *                 Ignored pairs must not raise mac_valid_o.
 *
 * Latency/handshake:
 *   Operand pair is captured on an active edge, updated accumulator and
 *   mac_valid_o become visible immediately after that edge. No backpressure;
 *   producer is responsible for aligning data/weight after ROM latency.
 *   Input zero padding is performed upstream by supplying activation_i=0.
 *   The controller counts 27/36 valid pairs per output depending on layer.
 *
 * Numerical policy (candidate D1, not frozen):
 *   activation_i and weight_i are two's-complement signed INT8.
 *   Product is exact signed INT16; bias and accumulator signed INT32.
 *   Overflow is a flagged error rather than silent wraparound. ReLU, Q24
 *   rounding/requantization and FC argmax are handled by other modules.
 *
 * This design has NOT yet passed independently authored acceptance TB or PPA.
 */
module plantvision_mac_s8 (
    input  logic               clk_50,
    input  logic               rst_n,
    input  logic               clear_i,
    input  logic signed [31:0] bias_i,
    input  logic               mac_valid_i,
    input  logic signed [7:0]  activation_i,
    input  logic signed [7:0]  weight_i,
    output logic signed [31:0] acc_o,
    output logic               mac_valid_o,
    output logic               overflow_o
);

    logic signed [15:0] product;
    logic signed [32:0] expanded_acc;
    logic signed [32:0] expanded_product;
    logic signed [32:0] expanded_sum;

    assign product          = activation_i * weight_i;
    assign expanded_acc     = {acc_o[31], acc_o};
    assign expanded_product = {{17{product[15]}}, product};
    assign expanded_sum     = expanded_acc + expanded_product;

    always_ff @(posedge clk_50) begin
        if (!rst_n) begin
            acc_o       <= 32'sd0;
            mac_valid_o <= 1'b0;
            overflow_o  <= 1'b0;
        end else if (clear_i) begin
            acc_o       <= bias_i;
            mac_valid_o <= 1'b0;
            overflow_o  <= 1'b0;
        end else begin
            mac_valid_o <= mac_valid_i && !overflow_o;
            if (mac_valid_i && !overflow_o) begin
                if (expanded_sum > 33'sd2147483647) begin
                    acc_o      <= 32'sh7fffffff;
                    overflow_o <= 1'b1;
                end else if (expanded_sum < -33'sd2147483648) begin
                    acc_o      <= 32'sh80000000;
                    overflow_o <= 1'b1;
                end else begin
                    acc_o <= expanded_sum[31:0];
                end
            end
        end
    end

endmodule

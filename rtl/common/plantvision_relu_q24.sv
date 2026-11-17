/**
 * plantvision_relu_q24 — candidate combinational ReLU + Q24 conversion.
 *
 * Signed INT32 accumulator and strictly positive signed INT32 multiplier.
 * The caller must reject invalid_multiplier_o before accepting output.
 * The product and rounding constant are both represented in signed INT64:
 *   q = min(127, floor((max(acc,0)*M + 2^23)/2^24)).
 * Positive ties go up, equivalent to round-half-away-from-zero after ReLU.
 * This mirrors sw/model/int8_reference.py integer_conv_relu().
 * No shift/rounding occurs outside this fixed-point operation.
 *
 * No complete CNN inference or independent hardware acceptance is implied.
 */
module plantvision_relu_q24 (
    input  logic signed [31:0] acc_i,
    input  logic signed [31:0] multiplier_i,
    output wire         [7:0] q_o,
    output wire               invalid_multiplier_o
);
    wire signed [63:0] product;
    wire signed [63:0] scaled;

    assign invalid_multiplier_o = (multiplier_i <= 0);
    assign product = $signed(acc_i) * $signed(multiplier_i);
    assign scaled = (product + 64'sd8388608) >>> 24;

    assign q_o = (invalid_multiplier_o || acc_i <= 0) ? 8'd0 :
                 (scaled > 64'sd127) ? 8'd127 : scaled[7:0];
endmodule
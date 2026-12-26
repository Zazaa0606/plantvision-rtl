`timescale 1ns/1ps
/**
 * Synthetic full-CNN cancellation regression for both PA variants.
 * 4x4 centered inputs are +1. Untested convolution layers produce constant
 * ones via bias and unity Q24. A registered ROM supplies opposite unit taps
 * at the INT32 boundary. A one-cycle START must lead to either a valid score
 * or a one-cycle DONE with ERROR and no valid result. No reset between jobs.
 */
module tb_ordered_mac;
`ifdef PA1
    localparam integer L = 1;
`else
    localparam integer L = 4;
`endif
    bit clk = 0, rst_n = 0, start = 0;
    always #10 clk = ~clk;
    wire busy, done, error, valid, cls;
    wire signed [31:0] s0, s1;
    wire [L-1:0] ir, r1, r2;
    wire [6*L-1:0] ia;
    wire [7*L-1:0] a1;
    wire [9*L-1:0] a2;
    logic [8*L-1:0] image, w1, w2;
    wire br1, br2, fr, fbr, fba;
    wire [1:0] ba1;
    wire [2:0] ba2;
    wire [3:0] fa;
    logic [7:0] fw;
    logic [31:0] b1, b2, fb;

`ifdef PA1
    plantvision_tiny_cnn_pa1
`else
    plantvision_tiny_cnn_pa2
`endif
    #(.IMG_W(4), .IMG_H(4)) dut (
        .clk_50(clk), .rst_n(rst_n), .start_i(start),
        .conv1_q24_i(32'sd16777216), .conv2_q24_i(32'sd16777216),
        .busy_o(busy), .done_o(done), .error_o(error), .result_valid_o(valid),
        .class_id_o(cls), .score0_o(s0), .score1_o(s1),
        .img_req_o(ir), .img_addr_o(ia), .img_data_i(image),
        .c1_weight_req_o(r1), .c1_weight_addr_o(a1), .c1_weight_data_i(w1),
        .c2_weight_req_o(r2), .c2_weight_addr_o(a2), .c2_weight_data_i(w2),
        .c1_bias_req_o(br1), .c1_bias_addr_o(ba1), .c1_bias_data_i(b1),
        .c2_bias_req_o(br2), .c2_bias_addr_o(ba2), .c2_bias_data_i(b2),
        .fc_weight_req_o(fr), .fc_weight_addr_o(fa), .fc_weight_data_i(fw),
        .fc_bias_req_o(fbr), .fc_bias_addr_o(fba), .fc_bias_data_i(fb)
    );

    localparam integer CONV1 = 0, CONV2 = 1, FC0 = 2, FC1 = 3;
    integer stage, tap, jobs = 0, aborts = 0;
    logic signed [31:0] boundary;
    logic signed [7:0] first;
    logic [3:0] fault;
    logic fc_applied;
    bit guard_left;

    /** Return the signed weight for a pair of adjacent, cancelling taps. */
    function automatic [7:0] weight(input integer addr);
        if (addr == tap) weight = first;
        else if (addr == tap + 1) weight = -first;
        // At x=0 this tap is padding. Elsewhere it prevents a missing
        // rightmost pixel from making the final sum itself overflow.
        else if (guard_left && addr == tap - 1) weight = -first;
        else weight = 0;
    endfunction

    always @(posedge clk) if (rst_n) begin
        for (integer i = 0; i < L; i++) begin
            if (ir[i]) begin
                if (ia[6*i+:6] >= 48) $fatal(1, "image address");
                image[8*i+:8] <= 8'd1;
            end
            if (r1[i]) w1[8*i+:8] <= stage == CONV1 ? weight(int'(a1[7*i+:7])) : 0;
            if (r2[i]) w2[8*i+:8] <= stage == CONV2 ? weight(int'(a2[9*i+:9])) : 0;
        end
        if (br1) b1 <= stage == CONV1 && ba1 == 0 ? boundary : 1;
        if (br2) b2 <= stage == CONV2 && ba2 == 0 ? boundary : 1;
        if (fr) fw <= stage >= FC0 ? weight(int'(fa)) : 0;
        if (fbr) fb <= stage >= FC0 && fba == (stage == FC1) ? boundary : 0;
    end

    // Only count a fault from the active operation. MAC overflow stays
    // sticky until clear, so FC is sampled at the controller's check state.
    always @(posedge clk) begin
        fc_applied <= rst_n && busy && dut.fc_mac_valid;
        if (!rst_n || start) fault <= 0;
        else if (busy) begin
            if (dut.conv1_done && dut.conv1_error) fault[CONV1] <= 1;
            if (dut.conv2_done && dut.conv2_error) fault[CONV2] <= 1;
            if (dut.fc_overflow && fc_applied)
                fault[dut.fc_class ? FC1 : FC0] <= 1;
        end
    end

    /** Drive one boundary and order, check stage, completion and recovery. */
    task automatic run_case(input integer layer, offset, input bit high, must_abort);
        integer ticks;
        logic signed [31:0] want0, want1;
        begin
            stage = layer;
            tap = offset;
            guard_left = must_abort && layer < FC0;
            boundary = high ? 32'sh7fffffff : 32'sh80000000;
            first = (high == must_abort) ? 8'sd1 : -8'sd1;
            want0 = layer == FC0 ? boundary : 0;
            want1 = layer == FC1 ? boundary : 0;
            start = 1;
            @(negedge clk);
            start = 0;
            ticks = 1;
            while (done === 0 && ticks < 20000) begin
                if ({busy,error,valid} !== 3'b100) $fatal(1, "busy contract");
                @(negedge clk);
                ticks++;
            end
            if ({busy,done,error,valid} !== {2'b01,must_abort,!must_abort} ||
                fault !== (must_abort ? (4'b0001 << layer) : 4'b0000))
                $fatal(1, "stage=%0d tap=%0d first=%0d abort=%b fault=%b err=%b valid=%b",
                       stage, tap, first, must_abort, fault, error, valid);
            if (!must_abort && (s0 !== want0 || s1 !== want1 || cls !== (want1 > want0)))
                $fatal(1, "control scores or class");
            @(negedge clk);
            if ({done,error,valid} !== {1'b0,must_abort,!must_abort}) $fatal(1, "done pulse");
            jobs++;
            if (must_abort) aborts++;
            $display("CASE_PASS lanes=%0d stage=%0d tap=%0d high=%b abort=%b", L, layer, tap, high, must_abort);
        end
    endtask

    initial begin
        repeat (4) @(negedge clk);
        rst_n = 1;
        // At (0,0), taps 4/5 and 7/8 are real pixels. The second
        // pair crosses a PA2 four-lane group boundary.
        for (integer k = CONV1; k <= FC1; k++)
            for (integer t = (k < FC0 ? 4 : (k-FC0)*8); t <= (k < FC0 ? 7 : (k-FC0)*8); t += 3)
                for (integer h = 0; h < 2; h++) begin
                    run_case(k, t, h[0], 1);
                    run_case(k, t, h[0], 0);
                end
        if (jobs != 24 || aborts != 12) $fatal(1, "case count");
        $display("ORDERED_MAC_PASS lanes=%0d cases=%0d aborts=%0d controls=%0d", L, jobs, aborts, jobs-aborts);
        $finish;
    end
endmodule

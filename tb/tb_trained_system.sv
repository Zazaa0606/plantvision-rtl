/**
 * Independent simulation of one 32x32 sample through plantvision_top.
 * Compile with -DPA1 for one lane, otherwise four. Drive synchronous reset
 * and one START at 50 MHz. Read the fixture ROMs and Python expectations
 * from the simulation directory. Sample every accepted layer output before
 * the rising edge updates state. Fail on missing, reordered or unequal data,
 * timeout or incorrect completion. VGA is checked separately on real frames.
 */
`timescale 1ns/1ps
module tb_trained_system;
`ifdef PA1
    localparam LANES = 1;
    `define CORE dut.pa1.cnn
`else
    localparam LANES = 4;
    `define CORE dut.pa2.cnn
`endif
    bit clk = 0, rst_n = 0, start = 0;
    always #10 clk = !clk;
    wire busy, done, err, valid, cls;
    wire signed [31:0] score0, score1;
    wire [3:0] img_req, w1_req, w2_req, id, fw_addr;
    wire [47:0] img_addr;
    wire [27:0] w1_addr;
    wire [35:0] w2_addr;
    wire [1:0] b1_addr;
    wire [2:0] b2_addr;
    wire b1_req, b2_req, fw_req, fb_req, fb_addr;
    logic [31:0] img_d, w1_d, w2_d, b1_d, b2_d, fb_d;
    logic [7:0] fw_d;
    logic [7:0] img[0:3071], w1[0:107], w2[0:287], fw[0:15];
    logic [31:0] b1[0:3], b2[0:7], fb[0:1], mult[0:1];
    logic [31:0] acc1[0:4095], acc2[0:2047], scores[0:1];
    logic [7:0] q1[0:4095], pooled[0:1023], q2[0:2047], gap[0:7];
    integer sid, cycles, n1 = 0, np = 0, n2 = 0;

    plantvision_top #(.CNN_LANES(LANES)) dut (
        .clk_50(clk), .rst_n(rst_n), .start_i(start), .sample_id_i(sid[3:0]),
        .cnn_sample_id_o(id), .display_rgb_i(12'd0),
        .conv1_q24_i(mult[0]), .conv2_q24_i(mult[1]),
        .busy_o(busy), .done_o(done), .error_o(err), .result_valid_o(valid),
        .class_id_o(cls), .score0_o(score0), .score1_o(score1),
        .img_req_o(img_req), .img_addr_o(img_addr), .img_data_i(img_d),
        .c1_weight_req_o(w1_req), .c1_weight_addr_o(w1_addr), .c1_weight_data_i(w1_d),
        .c2_weight_req_o(w2_req), .c2_weight_addr_o(w2_addr), .c2_weight_data_i(w2_d),
        .c1_bias_req_o(b1_req), .c1_bias_addr_o(b1_addr), .c1_bias_data_i(b1_d),
        .c2_bias_req_o(b2_req), .c2_bias_addr_o(b2_addr), .c2_bias_data_i(b2_d),
        .fc_weight_req_o(fw_req), .fc_weight_addr_o(fw_addr), .fc_weight_data_i(fw_d),
        .fc_bias_req_o(fb_req), .fc_bias_addr_o(fb_addr), .fc_bias_data_i(fb_d)
    );

    always @(posedge clk) if (rst_n) begin
        for (integer i = 0; i < LANES; i++) begin
            if (img_req[i]) img_d[8*i+:8] <= img[img_addr[12*i+:12]];
            if (w1_req[i]) w1_d[8*i+:8] <= w1[w1_addr[7*i+:7]];
            if (w2_req[i]) w2_d[8*i+:8] <= w2[w2_addr[9*i+:9]];
        end
        if (b1_req) b1_d <= b1[b1_addr];
        if (b2_req) b2_d <= b2[b2_addr];
        if (fw_req) fw_d <= fw[fw_addr];
        if (fb_req) fb_d <= fb[fb_addr];
    end

`ifdef PA1
    wire c1_fire = `CORE.conv1_and_pool.conv_out_valid && `CORE.conv1_and_pool.conv_out_ready;
    wire [11:0] c1_addr = `CORE.conv1_and_pool.conv_out_addr;
    wire [31:0] c1_acc = `CORE.conv1_and_pool.conv_out_acc;
    wire [7:0] c1_q = `CORE.conv1_and_pool.quantized;
`else
    wire c1_fire = !`CORE.second_layer && `CORE.engine_valid && `CORE.engine_ready1;
    wire [11:0] c1_addr = `CORE.engine_addr;
    wire [31:0] c1_acc = `CORE.engine_acc;
    wire [7:0] c1_q = `CORE.engine_q;
`endif
    always @(posedge clk) if (rst_n) begin
        if (c1_fire) begin
            if (n1 >= 4096 || c1_addr !== n1 || c1_acc !== acc1[n1] || c1_q !== q1[n1])
                $fatal(1, "Conv1 mismatch at %0d", n1);
            n1++;
        end
        if (`CORE.c1_pool_valid) begin
            if (np >= 1024 || `CORE.c1_pool_addr !== np || `CORE.c1_pool_word !== pooled[np])
                $fatal(1, "Pool mismatch at %0d", np);
            np++;
        end
        if (`CORE.c2_out_valid) begin
            if (n2 >= 2048 || `CORE.c2_out_addr !== n2 ||
                `CORE.c2_out_acc !== acc2[n2] || `CORE.c2_q !== q2[n2])
                $fatal(1, "Conv2 mismatch at %0d", n2);
            n2++;
        end
    end

    initial begin
        if (!$value$plusargs("sample=%d", sid) || sid < 0 || sid > 1)
            $fatal(1, "Expected +sample=0 or +sample=1");
        $readmemh("train_sample_chw8.mem", img);
        $readmemh("conv1_w8.mem", w1);
        $readmemh("conv1_b32.mem", b1);
        $readmemh("conv2_w8.mem", w2);
        $readmemh("conv2_b32.mem", b2);
        $readmemh("fc_w8.mem", fw);
        $readmemh("fc_b32.mem", fb);
        $readmemh("conv_q24_m32.mem", mult);
        $readmemh("acc1.hex", acc1);
        $readmemh("q1.hex", q1);
        $readmemh("pooled.hex", pooled);
        $readmemh("acc2.hex", acc2);
        $readmemh("q2.hex", q2);
        $readmemh("gap.hex", gap);
        $readmemh("scores.hex", scores);
        repeat (4) @(negedge clk);
        if ({busy, done, err, valid} !== 4'b0000) $fatal(1, "reset");
        rst_n = 1;
        start = 1;
        @(negedge clk);
        start = 0;
        cycles = 1;
        while (done === 1'b0 && cycles < 700000) begin
            if ({busy, err, valid} !== 3'b100 || id !== sid[3:0]) $fatal(1, "busy or ID");
            @(negedge clk);
            cycles++;
        end
        if ({busy, done, err, valid} !== 4'b0101 || id !== sid[3:0] ||
            cycles != (LANES == 1 ? 573501 : 114749)) $fatal(1, "completion %0d", cycles);
        if (n1 != 4096 || np != 1024 || n2 != 2048) $fatal(1, "layer length");
        for (integer j = 0; j < 8; j++)
            if (`CORE.gap_data[j] !== gap[j]) $fatal(1, "GAP mismatch at %0d", j);
        if (score0 !== scores[0] || score1 !== scores[1] ||
            cls !== ($signed(scores[1]) > $signed(scores[0]))) $fatal(1, "scores or class");
        @(negedge clk);
        if ({done, valid} !== 2'b01) $fatal(1, "done pulse");
        $display("LAYERS_PASS lanes=%0d sample=%0d conv1=%0d pool=%0d conv2=%0d gap=8 scores=%0d,%0d class=%0d cycles=%0d",
                 LANES, sid, n1, np, n2, score0, score1, cls, cycles);
        $finish;
    end
`undef CORE
endmodule

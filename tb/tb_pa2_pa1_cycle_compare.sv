`timescale 1ns/1ps
// Same-input, same-registered-ROM-latency, ready-always-high comparison of
// PA1 single-MAC and PA2 four-lane convolution KERNELS. Synthetic only.
// This measures simulation cycles from common accepted START to DONE.
// It does not measure whole-CNN latency, cell area, frequency or ASIC PPA.
module tb_pa2_pa1_cycle_compare;
`ifdef PA2_C1
    localparam integer W=4, H=4, IC=1, OC=2;
`else
    localparam integer W=4, H=4, IC=3, OC=2;
`endif
    localparam integer AN=W*H*IC, WN=OC*IC*9, ON=W*H*OC;
    localparam integer AA=$clog2(AN), WA=$clog2(WN), OA=$clog2(ON);
    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0, start_i=0;
    wire p1_busy, p1_done, p1_error, p1_out_valid;
    wire p1_act_req, p1_weight_req, p1_bias_req;
    wire [AA-1:0] p1_act_addr;
    wire [WA-1:0] p1_weight_addr;
    wire [0:0] p1_bias_addr;
    wire [OA-1:0] p1_out_addr;
    wire signed [31:0] p1_out_acc;
    reg signed [7:0] p1_act_data=0, p1_weight_data=0;
    reg signed [31:0] p1_bias_data=0;

    wire p2_busy, p2_done, p2_error, p2_out_valid;
    wire [3:0] p2_act_req, p2_weight_req;
    wire [4*AA-1:0] p2_act_addr;
    wire [4*WA-1:0] p2_weight_addr;
    wire p2_bias_req;
    wire [0:0] p2_bias_addr;
    wire [OA-1:0] p2_out_addr;
    wire signed [31:0] p2_out_acc;
    reg signed [31:0] p2_act_data=0, p2_weight_data=0, p2_bias_data=0;
    reg signed [7:0] a_rom [0:AN-1], w_rom [0:WN-1];
    reg signed [31:0] b_rom [0:OC-1];
    reg signed [31:0] p1_seen_data [0:ON-1];
    reg signed [31:0] p2_seen_data [0:ON-1];

    plantvision_conv_pa1 #(.IN_W(W),.IN_H(H),.IN_C(IC),.OUT_C(OC)) p1 (
        .clk_50(clk),.rst_n(rst_n),.start_i(start_i),
        .busy_o(p1_busy),.done_o(p1_done),.error_o(p1_error),
        .act_req_o(p1_act_req),.act_addr_o(p1_act_addr),.act_data_i(p1_act_data),
        .weight_req_o(p1_weight_req),.weight_addr_o(p1_weight_addr),.weight_data_i(p1_weight_data),
        .bias_req_o(p1_bias_req),.bias_addr_o(p1_bias_addr),.bias_data_i(p1_bias_data),
        .out_valid_o(p1_out_valid),.out_ready_i(1'b1),
        .out_addr_o(p1_out_addr),.out_acc_o(p1_out_acc)
    );
    plantvision_conv4_pa2 #(.IN_W(W),.IN_H(H),.IN_C(IC),.OUT_C(OC)) p2 (
        .clk_50(clk),.rst_n(rst_n),.start_i(start_i),
        .busy_o(p2_busy),.done_o(p2_done),.error_o(p2_error),
        .act_req_o(p2_act_req),.act_addr_o(p2_act_addr),.act_data_i(p2_act_data),
        .weight_req_o(p2_weight_req),.weight_addr_o(p2_weight_addr),.weight_data_i(p2_weight_data),
        .bias_req_o(p2_bias_req),.bias_addr_o(p2_bias_addr),.bias_data_i(p2_bias_data),
        .out_valid_o(p2_out_valid),.out_ready_i(1'b1),
        .out_addr_o(p2_out_addr),.out_acc_o(p2_out_acc)
    );

    integer n, lane, pa2_addr_a, pa2_addr_w;
    initial begin
        for (n=0;n<AN;n=n+1)
            a_rom[n]=(n%11==0)? -128 : (n%13==0)? 127 : ((n*7+5)%31)-15;
        for (n=0;n<WN;n=n+1)
            w_rom[n]=(n%17==0)? -128 : (n%19==0)? 127 : ((n*5+9)%17)-8;
        b_rom[0]=-325;
        b_rom[1]=917;
    end
    // Separate NBA-registered interfaces. No read is combinational.
    always @(posedge clk) if (rst_n) begin
        if (p1_act_req) begin
            if (p1_act_addr>=AN) $fatal(1,"PA1 activation OOB");
            p1_act_data<=a_rom[p1_act_addr];
        end
        if (p1_weight_req) begin
            if (p1_weight_addr>=WN) $fatal(1,"PA1 weight OOB");
            p1_weight_data<=w_rom[p1_weight_addr];
        end
        if (p1_bias_req) p1_bias_data<=b_rom[p1_bias_addr];
        for (lane=0;lane<4;lane=lane+1) begin
            pa2_addr_a=p2_act_addr[lane*AA +: AA];
            pa2_addr_w=p2_weight_addr[lane*WA +: WA];
            if (p2_act_req[lane]) begin
                if (pa2_addr_a>=AN) $fatal(1,"PA2 activation OOB");
                p2_act_data[lane*8 +: 8]<=a_rom[pa2_addr_a];
            end
            if (p2_weight_req[lane]) begin
                if (pa2_addr_w>=WN) $fatal(1,"PA2 weight OOB");
                p2_weight_data[lane*8 +: 8]<=w_rom[pa2_addr_w];
            end
        end
        if (p2_bias_req) p2_bias_data<=b_rom[p2_bias_addr];
    end

    integer ticks=0, start_cycle=-1, p1_done_cycle=-1, p2_done_cycle=-1;
    integer p1_seen=0, p2_seen=0, j;
    always @(posedge clk) if (rst_n) begin
        ticks=ticks+1;
        if (ticks>6000) $fatal(1,"Comparable kernel cycle run timed out");
        if (start_i && start_cycle<0) start_cycle=ticks;
        if (p1_error || p2_error) $fatal(1,"Unexpected kernel overflow");
        if (p1_out_valid) begin
            if (p1_seen>=ON || p1_out_addr !== p1_seen)
                $fatal(1,"PA1 output order mismatch");
            p1_seen_data[p1_seen]=p1_out_acc;
            p1_seen=p1_seen+1;
        end
        if (p2_out_valid) begin
            if (p2_seen>=ON || p2_out_addr !== p2_seen)
                $fatal(1,"PA2 output order mismatch");
            p2_seen_data[p2_seen]=p2_out_acc;
            p2_seen=p2_seen+1;
        end
        if (p1_done && p1_done_cycle<0) p1_done_cycle=ticks;
        if (p2_done && p2_done_cycle<0) p2_done_cycle=ticks;
    end
    initial begin
        repeat (3) @(negedge clk);
        rst_n=1;
        start_i=1;
        @(negedge clk);
        start_i=0;
        wait (p1_done_cycle>=0 && p2_done_cycle>=0);
        @(negedge clk);
        if (p1_seen!=ON || p2_seen!=ON)
            $fatal(1,"Incomplete comparison PA1=%0d PA2=%0d",p1_seen,p2_seen);
        for (j=0;j<ON;j=j+1)
            if (p1_seen_data[j] !== p2_seen_data[j])
                $fatal(1,"PA1/PA2 unequal at CHW %0d: %0d vs %0d",
                       j,p1_seen_data[j],p2_seen_data[j]);
        if (p2_done_cycle>=p1_done_cycle)
            $fatal(1,"Expected PA2 to complete before PA1 for this fixture");
        $display("PA2_PA1_KERNEL_CYCLE_PASS IN_C=%0d outputs=%0d PA1_cycles=%0d PA2_cycles=%0d speedup=%0.3f",
                 IC,ON,p1_done_cycle-start_cycle,p2_done_cycle-start_cycle,
                 1.0*(p1_done_cycle-start_cycle)/(p2_done_cycle-start_cycle));
        $finish;
    end
endmodule

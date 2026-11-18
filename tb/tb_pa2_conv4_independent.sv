`timescale 1ns/1ps
// Independently authored synthetic verification for the 4-lane PA2 conv.
// Reference calculation uses only the mathematical SAME/OIHW/CHW contract.
// No PA2 internal state or implementer smoke-test vectors are consulted.
module tb_pa2_conv4_independent;
`ifdef PA2_LARGE
    localparam integer W = 32, H = 32, IC = 3, OC = 4;
`elsif PA2_C1
    localparam integer W = 4, H = 4, IC = 1, OC = 2;
`else
    localparam integer W = 4, H = 4, IC = 3, OC = 2;
`endif
    localparam integer ACT_N = W*H*IC, WGT_N = OC*IC*9;
    localparam integer OUT_N = W*H*OC, TAPS = IC*9;
    localparam integer GROUPS = (TAPS+3)/4;
    localparam integer ACT_AW = $clog2(ACT_N);
    localparam integer WGT_AW = $clog2(WGT_N);
    localparam integer BIAS_AW = $clog2(OC);
    localparam integer OUT_AW = $clog2(OUT_N);
    localparam integer JOB_LIMIT = OUT_N*(GROUPS*5+20)+1000;
    localparam integer GLOBAL_LIMIT = JOB_LIMIT*8;
    localparam integer EXPECTED_ACT_READS = OC*IC*(3*W-2)*(3*H-2);
    reg clk = 0;
    always #5 clk = ~clk;
    reg rst_n = 0;
    reg kick = 0;
    reg stray_start = 0;
    wire start_i = kick | stray_start;
    reg out_ready_i = 0;
    wire busy_o, done_o, error_o, out_valid_o, bias_req_o;
    wire [3:0] act_req_o, weight_req_o;
    wire [4*ACT_AW-1:0] act_addr_o;
    wire [4*WGT_AW-1:0] weight_addr_o;
    wire [BIAS_AW-1:0] bias_addr_o;
    wire [OUT_AW-1:0] out_addr_o;
    wire signed [31:0] out_acc_o;
    // Nonzero inactive-lane value detects accidental use of stale ROM data
    // on a padded/no-request activation lane.
    reg signed [31:0] act_data_i = 32'h817f_55aa, weight_data_i = 32'hf0c3_5a87;
    reg signed [31:0] bias_data_i = 0;
    reg signed [7:0] activations [0:ACT_N-1];
    reg signed [7:0] weights [0:WGT_N-1];
    reg signed [31:0] biases [0:OC-1];
    reg signed [31:0] golden [0:OUT_N-1];

    plantvision_conv4_pa2 #(
        .IN_W(W), .IN_H(H), .IN_C(IC), .OUT_C(OC)
    ) dut (
        .clk_50(clk), .rst_n(rst_n), .start_i(start_i),
        .busy_o(busy_o), .done_o(done_o), .error_o(error_o),
        .act_req_o(act_req_o), .act_addr_o(act_addr_o),
        .act_data_i(act_data_i),
        .weight_req_o(weight_req_o), .weight_addr_o(weight_addr_o),
        .weight_data_i(weight_data_i),
        .bias_req_o(bias_req_o), .bias_addr_o(bias_addr_o),
        .bias_data_i(bias_data_i),
        .out_valid_o(out_valid_o), .out_ready_i(out_ready_i),
        .out_addr_o(out_addr_o), .out_acc_o(out_acc_o)
    );

    // Physical memory model: four independent one-cycle registered S8 read
    // ports for each tensor, plus one registered S32 bias read port.
    // Outputs HOLD when req is low. NBA updates forbid same-edge bypass.
    integer mem_lane, aa, wa;
    always @(posedge clk) if (rst_n) begin
        for (mem_lane = 0; mem_lane < 4; mem_lane = mem_lane+1) begin
            if (act_req_o[mem_lane]) begin
                aa = act_addr_o[mem_lane*ACT_AW +: ACT_AW];
                if (aa < 0 || aa >= ACT_N)
                    $fatal(1, "Activation ROM out of range lane=%0d addr=%0d", mem_lane, aa);
                act_data_i[mem_lane*8 +: 8] <= activations[aa];
            end
            if (weight_req_o[mem_lane]) begin
                wa = weight_addr_o[mem_lane*WGT_AW +: WGT_AW];
                if (wa < 0 || wa >= WGT_N)
                    $fatal(1, "Weight ROM out of range lane=%0d addr=%0d", mem_lane, wa);
                weight_data_i[mem_lane*8 +: 8] <= weights[wa];
            end
        end
        if (bias_req_o) begin
            if (bias_addr_o >= OC) $fatal(1, "Bias ROM out of range");
            bias_data_i <= biases[bias_addr_o];
        end
    end

    // Synthetic patterns include negative values and INT8 endpoints.
    // Modes 2/3 construct positive/negative prefix overflow cancelled by
    // the next tap in the same four-tap group. Mode 4 isolates signed
    // weights in the final, incomplete group with a negative bias.
    task automatic fill_rom(input integer mode);
        integer i;
        begin
            for (i = 0; i < ACT_N; i = i+1) begin
                if (mode == 2 || mode == 3) activations[i] = 8'sd1;
                else if (mode == 1)
                    activations[i] = (i%11==0) ? -128 :
                                     (i%13==0) ? 127 : ((i*7+5)%31)-15;
                else
                    activations[i] = (i*17+13)%45-22;
            end
            for (i = 0; i < WGT_N; i = i+1) begin
                if (mode == 2 || mode == 3 || mode == 4) weights[i] = 0;
                else if (mode == 1)
                    weights[i] = (i%17==0) ? -128 :
                                 (i%19==0) ? 127 : ((i*5+9)%17)-8;
                else
                    weights[i] = (i*11+7)%23-11;
            end
            for (i = 0; i < OC; i = i+1) begin
                if (mode == 2 || mode == 3) biases[i] = 0;
                else if (mode == 4) biases[i] = -10000-137*i;
                else if (mode == 1)
                    biases[i] = (i%2==0) ? -325-17*i : 917+19*i;
                else
                    biases[i] = (i%2==0) ? 128+23*i : -79-11*i;
            end
            if (mode == 2 || mode == 3) begin
                // At output (oc,y,x)=(0,0,0), taps 0..3 are padded,
                // tap 4 crosses the INT32 limit and tap 5 cancels it.
                weights[4] = (mode == 2) ? 127 : -127;
                weights[5] = (mode == 2) ? -127 : 127;
                biases[0] = (mode == 2) ? 32'sh7fff_fff0 : -32'sh7fff_fff0;
            end else if (mode == 4) begin
                for (i = 0; i < OC; i = i+1) begin
                    // For IC=3, exactly these three taps form group 7.
                    // The unused fourth lane must not contribute stale ROM.
                    weights[i*TAPS+TAPS-3] = 31+i;
                    weights[i*TAPS+TAPS-2] = -43-i;
                    weights[i*TAPS+TAPS-1] = 57+i;
                end
            end
        end
    endtask

    // Independent, slow scalar convolution, separate nested spatial/kernel
    // loops and 64-bit accumulation so the oracle does not silently wrap.
    task automatic compute_golden;
        integer oc, y, x, ic, ky, kx, sy, sx, a, w;
        longint signed sum;
        begin
            for (oc=0; oc<OC; oc=oc+1)
                for (y=0; y<H; y=y+1)
                    for (x=0; x<W; x=x+1) begin
                        sum = $signed(biases[oc]);
                        for (ic=0; ic<IC; ic=ic+1)
                            for (ky=0; ky<3; ky=ky+1)
                                for (kx=0; kx<3; kx=kx+1) begin
                                    sy = y+ky-1;
                                    sx = x+kx-1;
                                    if (sy>=0 && sy<H && sx>=0 && sx<W) begin
                                        a = $signed(activations[(ic*H+sy)*W+sx]);
                                        w = $signed(weights[(oc*IC+ic)*9+ky*3+kx]);
                                        sum = sum + a*w;
                                    end
                                end
                        if (sum > 64'sd2147483647 || sum < -64'sd2147483648)
                            $fatal(1, "Golden stimulus unexpectedly overflowed");
                        golden[(oc*H+y)*W+x] = sum[31:0];
                    end
        end
    endtask

    integer ticks=0, seen=0, bias_reads=0, groups_seen=0;
    integer group_in_output=0, weight_reads=0, act_reads=0;
    integer padded_reads=0, stall_cycles=0, busy_start_pulses=0;
    integer completed=0, aborted=0, partial_groups=0;
    integer last_act_addr_hits=0, last_weight_addr_hits=0, last_output_hits=0;
    reg job_active=0, expect_abort=0, hold_watch=0;
    reg [OUT_AW-1:0] held_addr=0;
    reg signed [31:0] held_acc=0;

    // Exercise backpressure and illegal extra START while busy. In particular,
    // the first output must stall for several clocks.
    always @(negedge clk) begin
        if (rst_n && job_active) begin
            out_ready_i = (seen==0 && stall_cycles<4) ?
                          1'b0 : ((ticks%17)>5);
            stray_start = busy_o && (ticks%47==7);
        end else begin
            out_ready_i = 0;
            stray_start = 0;
        end
    end

    integer lane, oc_now, y_now, x_now, idx, ic_now, ky_now;
    integer kx_now, sy_now, sx_now, expected_aa, expected_wa;
    integer actual_aa, actual_wa;
    reg [3:0] expected_act_mask, expected_wgt_mask;
    always @(posedge clk) begin
        if (rst_n) begin
            ticks = ticks+1;
            if (ticks > GLOBAL_LIMIT) $fatal(1, "PA2 independent TB global timeout");
            if (job_active) begin
                if (start_i && busy_o) busy_start_pulses=busy_start_pulses+1;
                if (!busy_o && !done_o && !kick)
                    $fatal(1, "DUT unexpectedly idle before job completion");
                if ((act_req_o != 0) && (weight_req_o == 0))
                    $fatal(1, "Activation request without matching weight group");
                if (bias_req_o) begin
                    if (seen>=OUT_N || bias_addr_o !== (seen/(W*H)))
                        $fatal(1, "Bias address mismatch output=%0d got=%0d",
                               seen, bias_addr_o);
                    if (group_in_output!=0 || bias_reads!=seen)
                        $fatal(1, "Duplicate/misordered bias read out=%0d", seen);
                    bias_reads=bias_reads+1;
                end
                if (weight_req_o!=0) begin
                    if (seen>=OUT_N || group_in_output>=GROUPS)
                        $fatal(1, "Unexpected extra weight request");
                    oc_now=seen/(W*H);
                    y_now=(seen/W)%H;
                    x_now=seen%W;
                    expected_act_mask=0;
                    expected_wgt_mask=0;
                    for (lane=0; lane<4; lane=lane+1) begin
                        idx=group_in_output*4+lane;
                        actual_aa=act_addr_o[lane*ACT_AW +: ACT_AW];
                        actual_wa=weight_addr_o[lane*WGT_AW +: WGT_AW];
                        expected_aa=0;
                        expected_wa=0;
                        if (idx<TAPS) begin
                            expected_wgt_mask[lane]=1;
                            expected_wa=oc_now*TAPS+idx;
                            ic_now=idx/9;
                            ky_now=(idx%9)/3;
                            kx_now=idx%3;
                            sy_now=y_now+ky_now-1;
                            sx_now=x_now+kx_now-1;
                            if (sy_now>=0 && sy_now<H && sx_now>=0 && sx_now<W) begin
                                expected_act_mask[lane]=1;
                                expected_aa=(ic_now*H+sy_now)*W+sx_now;
                            end
                        end
                        if (actual_aa !== expected_aa || actual_wa !== expected_wa)
                            $fatal(1, "Address mismatch out=%0d group=%0d lane=%0d act=%0d/%0d weight=%0d/%0d",
                                   seen, group_in_output, lane, actual_aa,
                                   expected_aa, actual_wa, expected_wa);
                        if (expected_wgt_mask[lane]) weight_reads=weight_reads+1;
                        if (expected_wgt_mask[lane] && actual_wa==WGT_N-1)
                            last_weight_addr_hits=last_weight_addr_hits+1;
                        if (expected_act_mask[lane]) begin
                            act_reads=act_reads+1;
                            if (actual_aa==ACT_N-1)
                                last_act_addr_hits=last_act_addr_hits+1;
                        end
                        else if (expected_wgt_mask[lane]) padded_reads=padded_reads+1;
                    end
                    if (act_req_o !== expected_act_mask ||
                        weight_req_o !== expected_wgt_mask)
                        $fatal(1, "ROM request mask mismatch out=%0d group=%0d act=%b/%b weight=%b/%b",
                               seen, group_in_output, act_req_o, expected_act_mask,
                               weight_req_o, expected_wgt_mask);
                    if (group_in_output==GROUPS-1) begin
                        if (expected_wgt_mask !== ((1 << (TAPS%4))-1))
                            $fatal(1, "Trailing partial-group lane mask mismatch");
                        partial_groups=partial_groups+1;
                    end
                    groups_seen=groups_seen+1;
                    group_in_output=group_in_output+1;
                end
                if (hold_watch &&
                    (!out_valid_o || out_addr_o !== held_addr ||
                     out_acc_o !== held_acc))
                    $fatal(1, "Output changed under backpressure");
                hold_watch = out_valid_o && !out_ready_i;
                if (hold_watch) begin
                    held_addr=out_addr_o;
                    held_acc=out_acc_o;
                    stall_cycles=stall_cycles+1;
                end
                if (out_valid_o) begin
                    if (expect_abort) $fatal(1, "Overflow emitted an invalid output");
                    if (group_in_output!=GROUPS || bias_reads!=seen+1)
                        $fatal(1, "Output before all 27 taps/bias reads");
                    if (act_req_o!=0 || weight_req_o!=0 || bias_req_o)
                        $fatal(1, "Unexpected ROM request while output valid");
                    if (out_addr_o !== seen || out_acc_o !== golden[seen])
                        $fatal(1, "Scalar mismatch CHW[%0d]: RTL addr=%0d value=%0d golden=%0d",
                               seen, out_addr_o, out_acc_o, golden[seen]);
                    if (out_ready_i) begin
                        if (seen==OUT_N-1) last_output_hits=last_output_hits+1;
                        seen=seen+1;
                        group_in_output=0;
                    end
                end
            end
        end
    end

    task automatic reset_dut;
        begin
            @(negedge clk);
            job_active=0;
            kick=0;
            rst_n=0;
            repeat (3) @(negedge clk);
            if (busy_o!==0 || done_o!==0 || error_o!==0 || out_valid_o!==0)
                $fatal(1, "Synchronous reset did not clear outputs");
            rst_n=1;
        end
    endtask

    task automatic begin_job(input integer mode);
        begin
            @(negedge clk);
            if (busy_o!==0 || done_o!==0)
                $fatal(1, "Job started while DUT not idle");
            fill_rom(mode);
            if (mode!=2 && mode!=3) compute_golden();
            seen=0;
            bias_reads=0;
            groups_seen=0;
            group_in_output=0;
            weight_reads=0;
            act_reads=0;
            padded_reads=0;
            stall_cycles=0;
            busy_start_pulses=0;
            partial_groups=0;
            last_act_addr_hits=0;
            last_weight_addr_hits=0;
            last_output_hits=0;
            hold_watch=0;
            expect_abort=(mode==2 || mode==3);
            job_active=1;
            kick=1;
            @(negedge clk);
            kick=0;
            if (!busy_o || done_o || error_o)
                $fatal(1, "START not accepted or sticky error failed to clear");
        end
    endtask

    task automatic finish_job(input integer mode);
        integer count;
        begin
            count=0;
            while (!done_o && count<JOB_LIMIT) begin
                @(negedge clk);
                count=count+1;
            end
            if (!done_o) $fatal(1, "Job timeout mode=%0d", mode);
            if (busy_o || out_valid_o)
                $fatal(1, "DONE must deassert BUSY and VALID");
            if (mode==2 || mode==3) begin
                if (!error_o || seen!=0 || bias_reads!=1 || groups_seen!=2)
                    $fatal(1, "Prefix-overflow abort wrong: err=%b out=%0d bias=%0d groups=%0d",
                           error_o,seen,bias_reads,groups_seen);
                aborted=aborted+1;
                if (mode==2)
                    $display("PA2_PREFIX_OVERFLOW_PASS outputs=%0d issued_groups=%0d",seen,groups_seen);
                else
                    $display("PA2_PREFIX_UNDERFLOW_PASS outputs=%0d issued_groups=%0d",seen,groups_seen);
            end else begin
                if (error_o || seen!=OUT_N || bias_reads!=OUT_N ||
                    groups_seen!=OUT_N*GROUPS ||
                    weight_reads!=OUT_N*TAPS || act_reads!=EXPECTED_ACT_READS ||
                    padded_reads!=OUT_N*TAPS-EXPECTED_ACT_READS ||
                    partial_groups!=OUT_N || last_act_addr_hits==0 ||
                    last_weight_addr_hits==0 || last_output_hits!=1 ||
                    stall_cycles<4 || busy_start_pulses==0)
                    $fatal(1, "Coverage/stream mismatch mode=%0d: error=%b out=%0d bias=%0d groups=%0d weight=%0d act=%0d pad=%0d stall=%0d busy_start=%0d",
                           mode,error_o,seen,bias_reads,groups_seen,weight_reads,
                           act_reads,padded_reads,stall_cycles,busy_start_pulses);
                completed=completed+1;
                $display("PA2_SCALAR_PASS mode=%0d shape=%0dx%0d C=%0d OC=%0d outputs=%0d groups=%0d weight_reads=%0d act_reads=%0d padding=%0d tail_groups=%0d last_addr_hits=%0d/%0d stalls=%0d busy_start=%0d",
                         mode,W,H,IC,OC,
                         seen,groups_seen,weight_reads,act_reads,padded_reads,
                         partial_groups,last_act_addr_hits,last_weight_addr_hits,
                         stall_cycles,busy_start_pulses);
            end
            job_active=0;
            @(negedge clk);
            if (done_o) $fatal(1, "done_o was not a one-cycle pulse");
            if ((mode==2 || mode==3) && !error_o)
                $fatal(1, "Overflow error flag was not sticky in idle");
        end
    endtask

    initial begin
        reset_dut();
`ifdef PA2_LARGE
        begin_job(4);
        finish_job(4);
        begin_job(0);
        finish_job(0);
        if (completed!=2 || aborted!=0)
            $fatal(1, "Wrong 32x32 completion counts");
        $display("PA2_32X32_BOUNDARY_ALL_PASS full_jobs=%0d output_end=%0d",completed,OUT_N-1);
`else
        begin_job(0);
        finish_job(0);
        // Two consecutive full jobs without reset, with changed ROM tensors.
        begin_job(1);
        finish_job(1);
        // An in-flight reset must abort progress and permit clean retry.
        begin_job(0);
        repeat (95) @(negedge clk);
        if (!busy_o || seen==0 || seen>=OUT_N)
            $fatal(1, "Reset test did not reach an in-flight computation");
        reset_dut();
        begin_job(1);
        finish_job(1);
        begin_job(2);
        finish_job(2);
        begin_job(3);
        finish_job(3);
`ifndef PA2_C1
        begin_job(4);
        finish_job(4);
`endif
        // START clears the sticky overflow error and permits valid outputs.
        begin_job(0);
        finish_job(0);
        if (completed!=(
`ifdef PA2_C1
            4
`else
            5
`endif
            ) || aborted!=2)
            $fatal(1, "Wrong test scenario completion counts");
        $display("PA2_INDEPENDENT_ALL_PASS full_jobs=%0d overflow_aborts=%0d reset_retry=1",
                 completed,aborted);
`endif
        $finish;
    end
endmodule

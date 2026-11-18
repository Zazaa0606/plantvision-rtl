`timescale 1ns/1ps
// Independent PA2 Conv1 + streaming MaxPool acceptance simulation.
// Synthetic-only scalar SAME/OIHW/CHW oracle; no RTL or smoke-test oracle.
module tb_pa2_conv1_pool_independent;
`ifdef PA2_POOL_32
    localparam integer W=32, H=32, IC=3, OC=4;
`else
    localparam integer W=4, H=4, IC=3, OC=2;
`endif
    localparam integer PW=W/2, PH=H/2;
    localparam integer ACT_N=W*H*IC, WGT_N=OC*IC*9;
    localparam integer CONV_N=OC*W*H, POOL_N=OC*PW*PH;
    localparam integer TAPS=9*IC, GROUPS=(TAPS+3)/4;
    localparam integer ACT_AW=$clog2(ACT_N), WGT_AW=$clog2(WGT_N);
    localparam integer BIAS_AW=(OC<=1)?1:$clog2(OC);
    localparam integer POOL_AW=(POOL_N<=1)?1:$clog2(POOL_N);
    localparam integer ACT_EXPECT=OC*IC*(3*W-2)*(3*H-2);
    localparam integer JOB_LIMIT=CONV_N*(GROUPS*5+16)+POOL_N*12+1000;
    localparam integer GLOBAL_LIMIT=JOB_LIMIT*8;

    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0, kick=0, stray_start=0;
    wire start_i=kick|stray_start;
    reg signed [31:0] multiplier_i=32'sd8388608;
    wire busy_o, done_o, error_o, pooled_complete_o;
    wire [3:0] act_req_o, weight_req_o;
    wire [ACT_AW*4-1:0] act_addr_o;
    wire [WGT_AW*4-1:0] weight_addr_o;
    reg signed [31:0] act_data_i=32'h8067_cd21;
    reg signed [31:0] weight_data_i=32'hde83_6ac1;
    wire bias_req_o;
    wire [BIAS_AW-1:0] bias_addr_o;
    reg signed [31:0] bias_data_i=32'h5a13_7064;
    wire pool_valid_o;
    reg pool_ready_i=0;
    wire [POOL_AW-1:0] pool_addr_o;
    wire signed [7:0] pool_data_o;
    reg [3:0] pool_read_req_i=0;
    reg [POOL_AW*4-1:0] pool_read_addr_i=0;
    wire signed [31:0] pool_read_data_o;

    reg signed [7:0] act_rom[0:ACT_N-1];
    reg signed [7:0] weight_rom[0:WGT_N-1];
    reg signed [31:0] bias_rom[0:OC-1];
    reg signed [31:0] golden_acc[0:CONV_N-1];
    reg signed [7:0] golden_pool[0:POOL_N-1];
    integer golden_q[0:CONV_N-1];
    reg signed [31:0] reference_multiplier=32'sd8388608;

    plantvision_conv1_pool_pa2 #(
        .IN_W(W),.IN_H(H),.IN_C(IC),.OUT_C(OC)
    ) dut (
        .clk_50(clk),.rst_n(rst_n),.start_i(start_i),
        .multiplier_i(multiplier_i),.busy_o(busy_o),
        .done_o(done_o),.error_o(error_o),
        .pooled_complete_o(pooled_complete_o),
        .act_req_o(act_req_o),.act_addr_o(act_addr_o),
        .act_data_i(act_data_i),.weight_req_o(weight_req_o),
        .weight_addr_o(weight_addr_o),.weight_data_i(weight_data_i),
        .bias_req_o(bias_req_o),.bias_addr_o(bias_addr_o),
        .bias_data_i(bias_data_i),.pool_valid_o(pool_valid_o),
        .pool_ready_i(pool_ready_i),.pool_addr_o(pool_addr_o),
        .pool_data_o(pool_data_o),.pool_read_req_i(pool_read_req_i),
        .pool_read_addr_i(pool_read_addr_i),
        .pool_read_data_o(pool_read_data_o)
    );

    // Four physically separate synchronous read ports. Only requested lanes
    // update at the clock edge (NBA); invalid lanes retain stale nonzero data.
    integer mem_lane, aa, wa;
    always @(posedge clk) if (rst_n) begin
        for(mem_lane=0;mem_lane<4;mem_lane=mem_lane+1) begin
            if(act_req_o[mem_lane]) begin
                aa=act_addr_o[mem_lane*ACT_AW +: ACT_AW];
                if(aa<0 || aa>=ACT_N)
                    $fatal(1,"Act port %0d out of range %0d",mem_lane,aa);
                act_data_i[mem_lane*8 +: 8] <= act_rom[aa];
            end
            if(weight_req_o[mem_lane]) begin
                wa=weight_addr_o[mem_lane*WGT_AW +: WGT_AW];
                if(wa<0 || wa>=WGT_N)
                    $fatal(1,"Weight port %0d out of range %0d",mem_lane,wa);
                weight_data_i[mem_lane*8 +: 8] <= weight_rom[wa];
            end
        end
        if(bias_req_o) begin
            if(bias_addr_o>=OC)
                $fatal(1,"Bias port out of range %0d",bias_addr_o);
            bias_data_i<=bias_rom[bias_addr_o];
        end
    end

    // Scalar math computes a full reference feature tensor, then pools all
    // four spatial values per output; no internal DUT datapath is the oracle.
    function automatic integer quant(input longint signed accumulator,
                                      input longint signed factor);
        longint signed scaled;
        begin
            if(accumulator<=0) quant=0;
            else begin
                scaled=(accumulator*factor+64'sd8388608) >>> 24;
                if(scaled>127) quant=127;
                else quant=integer'(scaled);
            end
        end
    endfunction

    task automatic prepare_rom(input integer mode);
        integer i,oc;
        begin
            reference_multiplier=(mode==1)?32'sd16777216:32'sd8388608;
            multiplier_i=reference_multiplier;
            for(i=0;i<ACT_N;i=i+1)
                act_rom[i]=(i%41==0)?-128:
                           (i%47==0)?127:((i*17+9)%53)-26;
            for(i=0;i<WGT_N;i=i+1)
                weight_rom[i]=(i%29==0)?-9:
                              (i%31==0)?11:((i*7+3)%19)-9;
            for(oc=0;oc<OC;oc=oc+1)
                bias_rom[oc]=(oc%2==0)?(53+oc*17):(-91-oc*23);
            if(mode==1) begin
                for(i=0;i<ACT_N;i=i+1) act_rom[i]=8'sd32;
                for(i=0;i<WGT_N;i=i+1) weight_rom[i]=8'sd8;
                for(oc=0;oc<OC;oc=oc+1)
                    bias_rom[oc]=(oc%2==0)?32'sd1100:-32'sd9000;
            end
            if(mode==3 || mode==4) begin
                for(i=0;i<ACT_N;i=i+1) act_rom[i]=8'sd1;
                for(i=0;i<WGT_N;i=i+1) weight_rom[i]=8'sd0;
                for(oc=0;oc<OC;oc=oc+1) bias_rom[oc]=0;
                weight_rom[4]=(mode==3)?127:-127;
                weight_rom[5]=(mode==3)?-127:127;
                bias_rom[0]=(mode==3)?32'sh7fff_fff0:-32'sh7fff_fff0;
            end
        end
    endtask

    task automatic compute_golden;
        integer oc,oy,ox,ic,ky,kx,sy,sx,pos,py,px,dy,dx,v,best;
        longint signed accumulator;
        begin
            for(oc=0;oc<OC;oc=oc+1)
                for(oy=0;oy<H;oy=oy+1)
                    for(ox=0;ox<W;ox=ox+1) begin
                        accumulator=$signed(bias_rom[oc]);
                        for(ic=0;ic<IC;ic=ic+1)
                            for(ky=0;ky<3;ky=ky+1)
                                for(kx=0;kx<3;kx=kx+1) begin
                                    sy=oy+ky-1;
                                    sx=ox+kx-1;
                                    if(sy>=0 && sy<H && sx>=0 && sx<W)
                                        accumulator=accumulator+
                                            $signed(act_rom[(ic*H+sy)*W+sx])*
                                            $signed(weight_rom[(oc*IC+ic)*9+ky*3+kx]);
                                end
                        if(accumulator>64'sd2147483647 ||
                           accumulator< -64'sd2147483648)
                            $fatal(1,"Reference overflow on valid scenario");
                        pos=(oc*H+oy)*W+ox;
                        golden_acc[pos]=accumulator[31:0];
                        golden_q[pos]=quant(accumulator,$signed(reference_multiplier));
                    end
            for(oc=0;oc<OC;oc=oc+1)
                for(py=0;py<PH;py=py+1)
                    for(px=0;px<PW;px=px+1) begin
                        best=0;
                        for(dy=0;dy<2;dy=dy+1)
                            for(dx=0;dx<2;dx=dx+1) begin
                                v=golden_q[(oc*H+2*py+dy)*W+2*px+dx];
                                if(v>best) best=v;
                            end
                        golden_pool[(oc*PH+py)*PW+px]=best;
                    end
        end
    endtask

    integer tick=0, conv_seen=0, pool_seen=0, bias_seen=0;
    integer group_idx=0, groups_seen=0, weight_reads=0;
    integer act_reads=0, padded_reads=0, tail_groups=0;
    integer last_act_reads=0,last_weight_reads=0,last_pool_seen=0;
    integer stall_cycles=0, stray_pulses=0, completed=0,aborts=0;
    reg active=0, abort_expected=0, held=0;
    reg [POOL_AW-1:0] held_addr=0;
    reg signed [7:0] held_data=0;

    always @(negedge clk) begin
        if(rst_n && active) begin
            pool_ready_i=(pool_seen==0 && stall_cycles<5)?1'b0:
                         ((tick%19)>6);
            stray_start=busy_o && (tick%53==3);
        end else begin
            pool_ready_i=0;
            stray_start=0;
        end
    end

    integer lane,idx,oc_now,y_now,x_now,ic_now,ky_now,kx_now;
    integer sy_now,sx_now,expected_aa,expected_wa,actual_aa,actual_wa;
    reg [3:0] expected_act_mask,expected_weight_mask;
    always @(posedge clk) if(rst_n) begin
        tick=tick+1;
        if(tick>GLOBAL_LIMIT) $fatal(1,"PA2 Conv1+Pool global timeout");
        if(active) begin
            if(start_i && busy_o) stray_pulses=stray_pulses+1;
            if(act_req_o!=0 && weight_req_o==0)
                $fatal(1,"Act request without a corresponding weight group");
            if(bias_req_o) begin
                if(conv_seen>=CONV_N ||
                   bias_addr_o !== (conv_seen/(W*H)) ||
                   group_idx!=0 || bias_seen!=conv_seen)
                    $fatal(1,"Bias address/order mismatch at conv %0d",conv_seen);
                bias_seen=bias_seen+1;
            end
            if(weight_req_o!=0) begin
                if(conv_seen>=CONV_N || group_idx>=GROUPS)
                    $fatal(1,"Extra convolution weight request");
                oc_now=conv_seen/(W*H);
                y_now=(conv_seen/W)%H;
                x_now=conv_seen%W;
                expected_act_mask=0;
                expected_weight_mask=0;
                for(lane=0;lane<4;lane=lane+1) begin
                    idx=group_idx*4+lane;
                    expected_aa=0;
                    expected_wa=0;
                    if(idx<TAPS) begin
                        expected_weight_mask[lane]=1;
                        expected_wa=oc_now*TAPS+idx;
                        ic_now=idx/9;
                        ky_now=(idx%9)/3;
                        kx_now=idx%3;
                        sy_now=y_now+ky_now-1;
                        sx_now=x_now+kx_now-1;
                        if(sy_now>=0 && sy_now<H && sx_now>=0 && sx_now<W) begin
                            expected_act_mask[lane]=1;
                            expected_aa=(ic_now*H+sy_now)*W+sx_now;
                        end
                    end
                    actual_aa=act_addr_o[lane*ACT_AW +: ACT_AW];
                    actual_wa=weight_addr_o[lane*WGT_AW +: WGT_AW];
                    if(actual_aa !== expected_aa ||
                       actual_wa !== expected_wa)
                        $fatal(1,"ROM address mismatch conv=%0d group=%0d lane=%0d act=%0d/%0d weight=%0d/%0d",
                               conv_seen,group_idx,lane,
                               actual_aa,expected_aa,actual_wa,expected_wa);
                    if(expected_weight_mask[lane]) begin
                        weight_reads=weight_reads+1;
                        if(expected_wa==WGT_N-1)
                            last_weight_reads=last_weight_reads+1;
                    end
                    if(expected_act_mask[lane]) begin
                        act_reads=act_reads+1;
                        if(expected_aa==ACT_N-1)
                            last_act_reads=last_act_reads+1;
                    end else if(expected_weight_mask[lane])
                        padded_reads=padded_reads+1;
                end
                if(act_req_o !== expected_act_mask ||
                   weight_req_o !== expected_weight_mask)
                    $fatal(1,"ROM lane mask mismatch conv=%0d group=%0d act=%b/%b weight=%b/%b",
                           conv_seen,group_idx,act_req_o,expected_act_mask,
                           weight_req_o,expected_weight_mask);
                if(group_idx==GROUPS-1) begin
                    if(expected_weight_mask !== 4'b0111)
                        $fatal(1,"Trailing 27-tap group did not use 3 lanes");
                    tail_groups=tail_groups+1;
                end
                groups_seen=groups_seen+1;
                group_idx=group_idx+1;
            end
            if(dut.conv_out_valid && dut.conv_out_ready) begin
                if(abort_expected) $fatal(1,"Overflow published a Conv1 feature");
                if(conv_seen>=CONV_N || group_idx!=GROUPS ||
                   bias_seen!=conv_seen+1 ||
                   dut.conv_out_addr !== conv_seen ||
                   dut.conv_out_acc !== golden_acc[conv_seen])
                    $fatal(1,"Conv1 scalar mismatch [%0d] got addr=%0d acc=%0d expected=%0d",
                           conv_seen,dut.conv_out_addr,dut.conv_out_acc,
                           golden_acc[conv_seen]);
                conv_seen=conv_seen+1;
                group_idx=0;
            end
            if(held && (!pool_valid_o || pool_addr_o !== held_addr ||
                        pool_data_o !== held_data))
                $fatal(1,"Pool output changed during backpressure");
            held=pool_valid_o && !pool_ready_i;
            if(held) begin
                held_addr=pool_addr_o;
                held_data=pool_data_o;
                stall_cycles=stall_cycles+1;
            end
            if(pool_valid_o) begin
                if(abort_expected || pool_seen>=POOL_N ||
                   pool_addr_o !== pool_seen ||
                   pool_data_o !== golden_pool[pool_seen])
                    $fatal(1,"Pool scalar mismatch [%0d] addr=%0d got=%0d expected=%0d",
                           pool_seen,pool_addr_o,pool_data_o,golden_pool[pool_seen]);
                if(pool_ready_i) begin
                    if(pool_seen==POOL_N-1) last_pool_seen=last_pool_seen+1;
                    pool_seen=pool_seen+1;
                end
            end
            // On an accepted START edge, the old transaction's sticky
            // pooled_complete is still visible until the NBA state update.
            if(pooled_complete_o && pool_seen!=POOL_N && !kick)
                $fatal(1,"Pooled complete asserted before final output handshake");
        end
    end

    task automatic reset_dut;
        begin
            @(negedge clk);
            active=0;
            kick=0;
            rst_n=0;
            pool_read_req_i='0;
            repeat(3) @(negedge clk);
            if(busy_o!==0 || done_o!==0 || error_o!==0 ||
               pooled_complete_o!==0 || pool_valid_o!==0)
                $fatal(1,"Synchronous reset outputs invalid");
            rst_n=1;
        end
    endtask

    task automatic begin_job(input integer mode);
        begin
            @(negedge clk);
            if(busy_o!==0 || done_o!==0)
                $fatal(1,"START while DUT is not idle");
            prepare_rom(mode);
            if(mode!=3 && mode!=4) compute_golden();
            conv_seen=0;
            pool_seen=0;
            bias_seen=0;
            group_idx=0;
            groups_seen=0;
            act_reads=0;
            weight_reads=0;
            padded_reads=0;
            tail_groups=0;
            last_act_reads=0;
            last_weight_reads=0;
            last_pool_seen=0;
            stall_cycles=0;
            stray_pulses=0;
            held=0;
            abort_expected=(mode==3 || mode==4);
            active=1;
            kick=1;
            @(negedge clk);
            kick=0;
            if(!busy_o || done_o || error_o || pooled_complete_o)
                $fatal(1,"START failed to enter busy state");
            // The multiplier must be captured on START, not sampled per MAC.
            multiplier_i=32'sd1048576;
        end
    endtask

    task automatic check_pool_ram;
        integer p,lane,addr;
        reg signed [31:0] old_read;
        begin
            if(!pooled_complete_o)
                $fatal(1,"Attempted pool RAM read before completion");
            // All four synchronous read ports must support distinct,
            // simultaneous addresses with independent one-cycle responses.
            for(p=0;p<POOL_N;p=p+4) begin
                @(negedge clk);
                for(lane=0;lane<4;lane=lane+1) begin
                    addr=p+lane;
                    pool_read_req_i[lane]=(addr<POOL_N);
                    pool_read_addr_i[lane*POOL_AW +: POOL_AW]=
                        (addr<POOL_N)?addr:0;
                end
                @(negedge clk);
                for(lane=0;lane<4;lane=lane+1) begin
                    addr=p+lane;
                    if(addr<POOL_N &&
                       $signed(pool_read_data_o[lane*8 +: 8]) !==
                       golden_pool[addr])
                        $fatal(1,"Synchronous pool RAM lane=%0d addr=%0d got %0d expected %0d",
                               lane,addr,
                               $signed(pool_read_data_o[lane*8 +: 8]),
                               golden_pool[addr]);
                end
            end
            pool_read_req_i=4'b0001;
            pool_read_addr_i[0 +: POOL_AW]=0;
            old_read=pool_read_data_o;
            @(negedge clk);
            if(pool_read_data_o[31:8] !== old_read[31:8] ||
               $signed(pool_read_data_o[7:0]) !== golden_pool[0])
                $fatal(1,"Four-port pool RAM hold/update separation failed");
            pool_read_req_i='0;
            old_read=pool_read_data_o;
            repeat(3) @(negedge clk);
            if(pool_read_data_o !== old_read)
                $fatal(1,"Pool RAM output did not hold without read request");
        end
    endtask

    task automatic finish_job(input integer mode);
        integer t;
        begin
            t=0;
            while(!done_o && t<JOB_LIMIT) begin
                @(negedge clk);
                t=t+1;
            end
            if(!done_o)
                $fatal(1,"Conv1+Pool timeout mode %0d at conv=%0d pool=%0d",
                       mode,conv_seen,pool_seen);
            if(busy_o || pool_valid_o)
                $fatal(1,"DONE has live BUSY or VALID");
            if(mode==3 || mode==4) begin
                if(!error_o || pooled_complete_o ||
                   conv_seen!=0 || pool_seen!=0 ||
                   bias_seen!=1 || groups_seen!=2)
                    $fatal(1,"Overflow must abort without publishing pool data");
                aborts=aborts+1;
                $display("PA2_POOL_PREFIX_ABORT_PASS mode=%0d groups=%0d",mode,groups_seen);
            end else begin
                if(error_o || !pooled_complete_o ||
                   conv_seen!=CONV_N || pool_seen!=POOL_N ||
                   bias_seen!=CONV_N || groups_seen!=CONV_N*GROUPS ||
                   tail_groups!=CONV_N || weight_reads!=CONV_N*TAPS ||
                   act_reads!=ACT_EXPECT ||
                   padded_reads!=CONV_N*TAPS-ACT_EXPECT ||
                   last_act_reads==0 || last_weight_reads==0 ||
                   last_pool_seen!=1 || stall_cycles<5 || stray_pulses==0)
                    $fatal(1,"Coverage mismatch mode=%0d conv=%0d/%0d pool=%0d/%0d bias=%0d groups=%0d weight=%0d act=%0d/%0d pad=%0d stalls=%0d stray=%0d",
                           mode,conv_seen,CONV_N,pool_seen,POOL_N,bias_seen,
                           groups_seen,weight_reads,act_reads,ACT_EXPECT,
                           padded_reads,stall_cycles,stray_pulses);
                completed=completed+1;
                $display("PA2_POOL_SCALAR_PASS mode=%0d W=%0d H=%0d IC=%0d OC=%0d conv=%0d pool=%0d groups=%0d act_reads=%0d pad=%0d stalls=%0d",
                         mode,W,H,IC,OC,conv_seen,pool_seen,groups_seen,
                         act_reads,padded_reads,stall_cycles);
            end
            active=0;
            @(negedge clk);
            if(done_o) $fatal(1,"done_o is not a one-cycle pulse");
            if(mode==3 || mode==4) begin
                if(!error_o || pooled_complete_o)
                    $fatal(1,"Overflow error not sticky after DONE");
            end else begin
                if(!pooled_complete_o)
                    $fatal(1,"pooled_complete_o must remain high in idle");
                check_pool_ram();
            end
        end
    endtask

    initial begin
        reset_dut();
        begin_job(0);
        finish_job(0);
        begin_job(1);
        finish_job(1);
`ifndef PA2_POOL_32
        // Invalid multiplier must abort without reading any input memories.
        @(negedge clk);
        multiplier_i=0;
        kick=1;
        @(negedge clk);
        kick=0;
        if(!done_o || !error_o || busy_o || pooled_complete_o)
            $fatal(1,"Invalid Q24 multiplier was accepted");
        @(negedge clk);
        if(done_o || !error_o)
            $fatal(1,"Invalid Q24 DONE pulse/error persistence wrong");
        // Repeat with a valid job to ensure START clears the sticky error.
        begin_job(0);
        repeat(100) @(negedge clk);
        if(!busy_o || conv_seen==0 || conv_seen>=CONV_N)
            $fatal(1,"Reset coverage did not reach active convolution");
        reset_dut();
        begin_job(0);
        finish_job(0);
        begin_job(3);
        finish_job(3);
        begin_job(4);
        finish_job(4);
        begin_job(1);
        finish_job(1);
        if(completed!=4 || aborts!=2)
            $fatal(1,"Incorrect small job completion counts");
`else
        if(completed!=2 || aborts!=0)
            $fatal(1,"Incorrect full-size job completion counts");
`endif
        $display("PA2_CONV1_POOL_INDEPENDENT_ALL_PASS shape=%0dx%0d full_jobs=%0d aborts=%0d last_pool_addr=%0d",
                 W,H,completed,aborts,POOL_N-1);
        $finish;
    end
endmodule

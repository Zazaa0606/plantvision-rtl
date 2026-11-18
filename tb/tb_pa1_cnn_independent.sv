`timescale 1ns/1ps
// Independent AI-authored PA1 verification. The golden pipeline is derived from
// the published numeric/ROM contract, not the implementer's smoke-test sources.
// All built-in tensors are synthetic. +TRAIN_ROM loads files from outside Git.
module tb_pa1_cnn_independent;
`ifdef TRAIN_ROM
    localparam integer W=32, H=32, I=3, K=4, N=8;
`elsif PA1_FULL_SIZE
    // Synthetic-only full-size geometry; no private ROM data.
    localparam integer W=32, H=32, I=3, K=4, N=8;
`else
    localparam integer W=4, H=4, I=2, K=2, N=3;
`endif
    localparam integer P=W/2, Q=H/2, AREA=P*Q;
    localparam integer NUM_IMG=W*H*I, NUM_W1=K*I*9,
                       NUM_W2=N*K*9, NUM_FC=2*N;
    localparam integer IW=$clog2(NUM_IMG), W1W=$clog2(NUM_W1),
                       W2W=$clog2(NUM_W2), FW=$clog2(NUM_FC);
    localparam integer KB=(K<=1)?1:$clog2(K), NB=(N<=1)?1:$clog2(N);

    logic clk=0;
    always #5 clk=~clk;
    logic rst_n=0, start=0;
    logic signed [31:0] m1=32'sd16777216, m2=32'sd16777216;
    wire busy, done, err, valid, class_id;
    wire signed [31:0] score0, score1;
    wire img_req,w1_req,b1_req,w2_req,b2_req,fcw_req,fcb_req;
    wire [IW-1:0] img_addr;
    wire [W1W-1:0] w1_addr;
    wire [W2W-1:0] w2_addr;
    wire [FW-1:0] fcw_addr;
    wire [KB-1:0] b1_addr;
    wire [NB-1:0] b2_addr;
    wire fcb_addr;
    logic signed [7:0] img_data,w1_data,w2_data,fcw_data;
    logic signed [31:0] b1_data,b2_data,fcb_data;
    logic signed [7:0] image_rom [0:NUM_IMG-1];
    logic signed [7:0] w1_rom [0:NUM_W1-1];
    logic signed [31:0] b1_rom [0:K-1];
    logic signed [7:0] w2_rom [0:NUM_W2-1];
    logic signed [31:0] b2_rom [0:N-1];
    logic signed [7:0] fcw_rom [0:NUM_FC-1];
    logic signed [31:0] fcb_rom [0:1];
    logic signed [31:0] q_rom [0:1];

    plantvision_tiny_cnn_pa1 #(.IMG_W(W),.IMG_H(H),.C0(I),.C1(K),.C2(N)) dut (
        .clk_50(clk),.rst_n(rst_n),.start_i(start),
        .conv1_q24_i(m1),.conv2_q24_i(m2),
        .busy_o(busy),.done_o(done),.error_o(err),
        .result_valid_o(valid),.class_id_o(class_id),
        .score0_o(score0),.score1_o(score1),
        .img_req_o(img_req),.img_addr_o(img_addr),.img_data_i(img_data),
        .c1_weight_req_o(w1_req),.c1_weight_addr_o(w1_addr),.c1_weight_data_i(w1_data),
        .c1_bias_req_o(b1_req),.c1_bias_addr_o(b1_addr),.c1_bias_data_i(b1_data),
        .c2_weight_req_o(w2_req),.c2_weight_addr_o(w2_addr),.c2_weight_data_i(w2_data),
        .c2_bias_req_o(b2_req),.c2_bias_addr_o(b2_addr),.c2_bias_data_i(b2_data),
        .fc_weight_req_o(fcw_req),.fc_weight_addr_o(fcw_addr),.fc_weight_data_i(fcw_data),
        .fc_bias_req_o(fcb_req),.fc_bias_addr_o(fcb_addr),.fc_bias_data_i(fcb_data)
    );

    // Seven independent, truly registered ROM ports. No combinational
    // address-to-data forwarding; data holds through the following edge.
    integer memory_reads=0;
    always @(posedge clk) if (rst_n) begin
        if (img_req) begin
            if (img_addr>=NUM_IMG) $fatal(1,"image ROM OOB %0d",img_addr);
            img_data<=image_rom[img_addr]; memory_reads=memory_reads+1;
        end
        if (w1_req) begin
            if (w1_addr>=NUM_W1) $fatal(1,"conv1 weight ROM OOB %0d",w1_addr);
            w1_data<=w1_rom[w1_addr]; memory_reads=memory_reads+1;
        end
        if (b1_req) begin
            if (b1_addr>=K) $fatal(1,"conv1 bias ROM OOB %0d",b1_addr);
            b1_data<=b1_rom[b1_addr]; memory_reads=memory_reads+1;
        end
        if (w2_req) begin
            if (w2_addr>=NUM_W2) $fatal(1,"conv2 weight ROM OOB %0d",w2_addr);
            w2_data<=w2_rom[w2_addr]; memory_reads=memory_reads+1;
        end
        if (b2_req) begin
            if (b2_addr>=N) $fatal(1,"conv2 bias ROM OOB %0d",b2_addr);
            b2_data<=b2_rom[b2_addr]; memory_reads=memory_reads+1;
        end
        if (fcw_req) begin
            if (fcw_addr>=NUM_FC) $fatal(1,"FC weight ROM OOB %0d",fcw_addr);
            fcw_data<=fcw_rom[fcw_addr]; memory_reads=memory_reads+1;
        end
        if (fcb_req) begin
            fcb_data<=fcb_rom[fcb_addr]; memory_reads=memory_reads+1;
        end
    end

    integer expected_c1_acc [0:K*W*H-1];
    integer expected_c1 [0:K*W*H-1];
    integer expected_pool [0:K*AREA-1];
    integer expected_c2_acc [0:N*AREA-1];
    integer expected_gap [0:N-1];
    longint signed golden_scores [0:1];
    integer count_c1=0,count_pool=0,count_c2=0;
    integer checks=0, cases=0, cycles=0;
    bit check_stream=0;

    function automatic integer quant(input longint signed a,
                                     input longint signed mult);
        longint signed v;
        begin
            if(a<=0) quant=0;
            else begin
                v=(a*mult+64'sd8388608) >>> 24;
                quant=(v>127)?127:integer'(v);
            end
        end
    endfunction

    // Slow, direct mathematical loops: SAME spatial padding; OIHW weights;
    // non-overlapping 2x2 pool; GAP nearest integer; signed FC and argmax.
    // Distinct loop structure and no DUT intermediate values used as inputs.
    task automatic golden_compute;
        integer oc,ic,yy,xx,ky,kx,a,b,px,py,v,maxv,pos;
        longint signed s,ss;
        begin
            for (oc=0;oc<K;oc=oc+1)
                for(yy=0;yy<H;yy=yy+1)
                    for(xx=0;xx<W;xx=xx+1) begin
                        s=$signed(b1_rom[oc]);
                        for(ic=0;ic<I;ic=ic+1)
                            for(ky=0;ky<3;ky=ky+1)
                                for(kx=0;kx<3;kx=kx+1) begin
                                    a=yy+ky-1; b=xx+kx-1;
                                    if(a>=0 && a<H && b>=0 && b<W)
                                        s=s+$signed(image_rom[(ic*H+a)*W+b])*
                                            $signed(w1_rom[((oc*I+ic)*3+ky)*3+kx]);
                                end
                        pos=(oc*H+yy)*W+xx;
                        expected_c1_acc[pos]=integer'(s);
                        expected_c1[pos]=quant(s,$signed(m1));
                    end
            for (oc=0;oc<K;oc=oc+1)
                for(py=0;py<Q;py=py+1)
                    for(px=0;px<P;px=px+1) begin
                        maxv=0;
                        for(a=0;a<2;a=a+1)
                            for(b=0;b<2;b=b+1) begin
                                v=expected_c1[(oc*H+2*py+a)*W+2*px+b];
                                if(v>maxv) maxv=v;
                            end
                        expected_pool[(oc*Q+py)*P+px]=maxv;
                    end
            for (oc=0;oc<N;oc=oc+1) begin
                ss=0;
                for(py=0;py<Q;py=py+1)
                    for(px=0;px<P;px=px+1) begin
                        s=$signed(b2_rom[oc]);
                        for(ic=0;ic<K;ic=ic+1)
                            for(ky=0;ky<3;ky=ky+1)
                                for(kx=0;kx<3;kx=kx+1) begin
                                    a=py+ky-1; b=px+kx-1;
                                    if(a>=0 && a<Q && b>=0 && b<P)
                                        s=s+expected_pool[(ic*Q+a)*P+b]*
                                            $signed(w2_rom[((oc*K+ic)*3+ky)*3+kx]);
                                end
                        expected_c2_acc[(oc*Q+py)*P+px]=integer'(s);
                        ss=ss+quant(s,$signed(m2));
                    end
                expected_gap[oc]=integer'((ss+AREA/2)/AREA);
            end
            for(oc=0;oc<2;oc=oc+1) begin
                s=$signed(fcb_rom[oc]);
                for(ic=0;ic<N;ic=ic+1)
                    s=s+expected_gap[ic]*$signed(fcw_rom[oc*N+ic]);
                golden_scores[oc]=s;
            end
        end
    endtask

    // Observe real layer outputs as they are transferred, independently
    // comparing each tensor against the reference's fixed address ordering.
    always @(negedge clk) if(rst_n && check_stream) begin
        if(dut.conv1_and_pool.conv_out_valid && dut.conv1_and_pool.conv_out_ready) begin
            if(count_c1>=K*W*H) $fatal(1,"extra Conv1 output");
            if(dut.conv1_and_pool.conv_out_addr!==count_c1 ||
               dut.conv1_and_pool.conv_out_acc!==expected_c1_acc[count_c1])
                $fatal(1,"Conv1[%0d] addr=%0d acc=%0d expected=%0d",
                    count_c1,dut.conv1_and_pool.conv_out_addr,
                    dut.conv1_and_pool.conv_out_acc,expected_c1_acc[count_c1]);
            count_c1=count_c1+1; checks=checks+1;
        end
        if(dut.c1_pool_valid) begin
            if(count_pool>=K*AREA) $fatal(1,"extra Pool output");
            if(dut.c1_pool_addr!==count_pool ||
               dut.c1_pool_word!==expected_pool[count_pool])
                $fatal(1,"Pool[%0d] addr=%0d got=%0d expected=%0d",
                    count_pool,dut.c1_pool_addr,dut.c1_pool_word,expected_pool[count_pool]);
            count_pool=count_pool+1; checks=checks+1;
        end
        if(dut.c2_out_valid) begin
            if(count_c2>=N*AREA) $fatal(1,"extra Conv2 output");
            if(dut.c2_out_addr!==count_c2 ||
               dut.c2_out_acc!==expected_c2_acc[count_c2])
                $fatal(1,"Conv2[%0d] addr=%0d acc=%0d expected=%0d",
                    count_c2,dut.c2_out_addr,dut.c2_out_acc,expected_c2_acc[count_c2]);
            count_c2=count_c2+1; checks=checks+1;
        end
    end

    task automatic reset_dut;
        begin
            @(negedge clk); rst_n=0; start=0; check_stream=0;
            repeat(2) @(negedge clk);
            if(busy!==0 || done!==0 || err!==0 || valid!==0 ||
               score0!==0 || score1!==0) $fatal(1,"reset contract failure");
            checks=checks+1;
            rst_n=1;
        end
    endtask

    task automatic prepare_synthetic(input integer mode);
        integer i;
        begin
            m1=32'sd8388608; m2=32'sd16777216;
            for(i=0;i<NUM_IMG;i=i+1)
                image_rom[i]=((i*17+9)%47)-23;
            for(i=0;i<NUM_W1;i=i+1)
                w1_rom[i]=((i*13+5)%9)-4;
            for(i=0;i<K;i=i+1)
                b1_rom[i]=(i==0)?13:-17;
            for(i=0;i<NUM_W2;i=i+1)
                w2_rom[i]=((i*5+9)%7)-3;
            for(i=0;i<N;i=i+1)
                b2_rom[i]=i*11-7;
            for(i=0;i<NUM_FC;i=i+1)
                fcw_rom[i]=((i*7+1)%11)-5;
            fcb_rom[0]=-12; fcb_rom[1]=9;
            if(mode==1) begin // force an exact score tie through identical FC rows
                for(i=0;i<N;i=i+1)
                    fcw_rom[N+i]=fcw_rom[i];
                fcb_rom[1]=fcb_rom[0];
            end
            if(mode==2) begin // saturating ReLU at 127, negative FC score
                m1=32'sd16777216;
                for(i=0;i<NUM_IMG;i=i+1) image_rom[i]=8'sd5;
                for(i=0;i<NUM_W1;i=i+1) w1_rom[i]=8'sd2;
                for(i=0;i<K;i=i+1) b1_rom[i]=32'sd900;
                for(i=0;i<NUM_W2;i=i+1) w2_rom[i]=8'sd2;
                for(i=0;i<N;i=i+1) b2_rom[i]=32'sd1100;
                for(i=0;i<N;i=i+1) begin
                    fcw_rom[i]=-8'sd7; fcw_rom[N+i]=8'sd4;
                end
                fcb_rom[0]=-32'sd25; fcb_rom[1]=-32'sd19;
            end
            if(mode==3) begin // positive Conv1 MAC overflow
                for(i=0;i<NUM_IMG;i=i+1) image_rom[i]=8'sd5;
                for(i=0;i<NUM_W1;i=i+1) w1_rom[i]=8'sd1;
                b1_rom[0]=32'sh7fffffff;
            end
            if(mode==4) begin // positive FC MAC overflow
                for(i=0;i<NUM_IMG;i=i+1) image_rom[i]=8'sd5;
                for(i=0;i<NUM_W1;i=i+1) w1_rom[i]=8'sd1;
                for(i=0;i<K;i=i+1) b1_rom[i]=32'sd100;
                for(i=0;i<NUM_W2;i=i+1) w2_rom[i]=8'sd2;
                for(i=0;i<N;i=i+1) b2_rom[i]=32'sd120;
                for(i=0;i<NUM_FC;i=i+1) fcw_rom[i]=8'sd1;
                fcb_rom[0]=32'sh7fffffff;
            end
            if(mode==5) begin // Conv2 must abort before publishing GAP/FC
                for(i=0;i<NUM_IMG;i=i+1) image_rom[i]=8'sd5;
                for(i=0;i<NUM_W1;i=i+1) w1_rom[i]=8'sd1;
                for(i=0;i<K;i=i+1) b1_rom[i]=32'sd100;
                for(i=0;i<NUM_W2;i=i+1) w2_rom[i]=8'sd1;
                b2_rom[0]=32'sh7fffffff;
            end
        end
    endtask

    task automatic begin_run;
        begin
            @(negedge clk); start=1;
            @(negedge clk); start=0;
        end
    endtask

    task automatic await_done(input integer maxclks, input bit expected_error,
                              input bit require_layers);
        integer i,lo;
        bit reached;
        begin
            reached=done;
            for(i=0;i<maxclks && !reached;i=i+1) begin
                @(negedge clk);
                if(done) reached=1;
                else if(!busy) $fatal(1,"busy dropped without done, cycle %0d",i);
            end
            if(!reached) $fatal(1,"watchdog expired after %0d cycles",maxclks);
            cycles=cycles+i;
            if(err!==expected_error || valid===expected_error || busy!==0)
                $fatal(1,"done status wrong err=%b valid=%b busy=%b expected_error=%b",
                    err,valid,busy,expected_error);
            checks=checks+1;
            if(!expected_error) begin
                if(score0!==golden_scores[0] || score1!==golden_scores[1] ||
                   class_id!==(golden_scores[1]>golden_scores[0]))
                    $fatal(1,"FC/class mismatch got %0d %0d class=%0d expected %0d %0d class=%0d",
                        score0,score1,class_id,golden_scores[0],golden_scores[1],
                        golden_scores[1]>golden_scores[0]);
                if(require_layers && (count_c1!=K*W*H || count_pool!=K*AREA || count_c2!=N*AREA))
                    $fatal(1,"missing outputs c1=%0d/%0d pool=%0d/%0d c2=%0d/%0d",
                        count_c1,K*W*H,count_pool,K*AREA,count_c2,N*AREA);
                for(lo=0;lo<N;lo=lo+1)
                    if(dut.gap_data[lo]!==expected_gap[lo])
                        $fatal(1,"GAP[%0d] got %0d expect %0d",lo,dut.gap_data[lo],expected_gap[lo]);
                checks=checks+N+3;
            end
            check_stream=0;
            @(negedge clk);
            if(done!==0) $fatal(1,"done was not one clock pulse");
            repeat(3) @(negedge clk);
            if(done!==0 || busy!==0 || err!==expected_error ||
               valid!==!expected_error) $fatal(1,"sticky output contract failed");
            checks=checks+2;
            cases=cases+1;
        end
    endtask

    task automatic normal_run(input integer mode, input bit disturb);
        begin
            reset_dut();
            prepare_synthetic(mode);
            golden_compute();
            count_c1=0;count_pool=0;count_c2=0;
            check_stream=1;
            begin_run();
            if(disturb) begin
                // A queued START and changed multipliers must be ignored.
                repeat(17) @(negedge clk);
                if(busy!==1) $fatal(1,"busy was not asserted");
                start=1; m1=32'sd1; m2=32'sd1;
                @(negedge clk); start=0;
            end
            await_done(1500000,0,1);
            $display("PASS SYNTH mode=%0d disturb=%0d score=%0d,%0d class=%0d",
                     mode,disturb,score0,score1,class_id);
        end
    endtask

    string rom_dir;
    integer expected0,expected1,expected_class;
    initial begin
`ifdef TRAIN_ROM
        if(!$value$plusargs("rom_dir=%s",rom_dir))
            $fatal(1,"TRAIN_ROM requires +rom_dir=absolute/temp/path");
        if(!$value$plusargs("expect0=%d",expected0) ||
           !$value$plusargs("expect1=%d",expected1) ||
           !$value$plusargs("expect_class=%d",expected_class))
            $fatal(1,"TRAIN_ROM requires manifest golden +expect0/1/class");
        $readmemh($sformatf("%s/train_sample_chw8.mem",rom_dir),image_rom);
        $readmemh($sformatf("%s/conv1_w8.mem",rom_dir),w1_rom);
        $readmemh($sformatf("%s/conv1_b32.mem",rom_dir),b1_rom);
        $readmemh($sformatf("%s/conv2_w8.mem",rom_dir),w2_rom);
        $readmemh($sformatf("%s/conv2_b32.mem",rom_dir),b2_rom);
        $readmemh($sformatf("%s/fc_w8.mem",rom_dir),fcw_rom);
        $readmemh($sformatf("%s/fc_b32.mem",rom_dir),fcb_rom);
        $readmemh($sformatf("%s/conv_q24_m32.mem",rom_dir),q_rom);
        reset_dut();
        m1=q_rom[0]; m2=q_rom[1];
        golden_compute();
        if(golden_scores[0]!==expected0 || golden_scores[1]!==expected1 ||
           (golden_scores[1]>golden_scores[0])!==expected_class)
            $fatal(1,"TRAIN manifest mismatch in independent model %0d,%0d class=%0d",
                golden_scores[0],golden_scores[1],golden_scores[1]>golden_scores[0]);
        count_c1=0;count_pool=0;count_c2=0;check_stream=1;
        begin_run();
        await_done(1500000,0,1);
        $display("PASS TRAIN_ONLY scores=%0d,%0d class=%0d",score0,score1,class_id);
`else
        normal_run(0,1);
        normal_run(1,0);
        if(class_id!==0 || score0!==score1) $fatal(1,"tie must favor class 0");
        checks=checks+1;
        normal_run(2,0);
        reset_dut(); prepare_synthetic(3); begin_run(); await_done(3000,1,0);
        $display("PASS expected Conv1 overflow abort");
        reset_dut(); prepare_synthetic(4); begin_run(); await_done(1500000,1,0);
        $display("PASS expected FC overflow abort");
        reset_dut(); prepare_synthetic(5); begin_run(); await_done(1500000,1,0);
        $display("PASS expected Conv2 overflow abort");
        reset_dut(); prepare_synthetic(0); m1=0; begin_run(); await_done(3,1,0);
        $display("PASS invalid Q24 abort");
        reset_dut(); prepare_synthetic(0); m2=-32'sd1;
        begin_run(); await_done(3,1,0);
        $display("PASS negative Q24 abort");
        reset_dut(); prepare_synthetic(0);
        begin_run(); repeat(23) @(negedge clk);
        if(!busy) $fatal(1,"no busy before mid-run reset");
        reset_dut();
        prepare_synthetic(0); golden_compute();
        count_c1=0; count_pool=0; count_c2=0;check_stream=1;
        begin_run(); await_done(1500000,0,1);
        $display("PASS reset-during-Conv1 + fresh retry");
`endif
        if(memory_reads<1) $fatal(1,"registered ROM ports never used");
        $display("PASS independent PA1 dims=%0dx%0d channels=%0d/%0d/%0d cases=%0d checks=%0d rom_requests=%0d cycles=%0d",
            W,H,I,K,N,cases,checks,memory_reads,cycles);
        $finish;
    end
endmodule

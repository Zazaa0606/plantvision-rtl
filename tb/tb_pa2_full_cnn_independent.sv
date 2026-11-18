`timescale 1ns/1ps
// Independent PA2 full TinyCNN test with synthetic-only signed tensors.
// Golden is a scalar SAME/OIHW/CHW -> Q24/ReLU -> 2x2 MaxPool ->
// SAME/OIHW/CHW -> Q24/ReLU -> integer GAP -> FC, not RTL intermediate data.
module tb_pa2_full_cnn_independent;
`ifdef PA2_FULL_32
    localparam integer W=32, H=32, C0=3, C1=4, C2=8;
`else
    localparam integer W=4, H=4, C0=3, C1=2, C2=3;
`endif
    localparam integer PW=W/2, PH=H/2, AREA=PW*PH;
    localparam integer N_IMG=W*H*C0, N_W1=C1*C0*9, N_B1=C1;
    localparam integer N_POOL=C1*AREA, N_W2=C2*C1*9;
    localparam integer N_B2=C2, N_FCW=2*C2;
    localparam integer N_OUT1=C1*W*H, N_OUT2=C2*AREA;
    localparam integer T1=C0*9, T2=C1*9;
    localparam integer G1=(T1+3)/4, G2=(T2+3)/4;
    localparam integer IW=$clog2(N_IMG), W1W=$clog2(N_W1),
                       W2W=$clog2(N_W2), FCW=$clog2(N_FCW);
    localparam integer B1W=(C1<=1)?1:$clog2(C1);
    localparam integer B2W=(C2<=1)?1:$clog2(C2);
    localparam integer PWID=(N_POOL<=1)?1:$clog2(N_POOL);
    localparam integer VALID1=C1*C0*(3*W-2)*(3*H-2);
    localparam integer VALID2=C2*C1*(3*PW-2)*(3*PH-2);
    localparam integer LIMIT=N_OUT1*(G1*5+20)+N_OUT2*(G2*5+20)+10000;

    reg clk=0;
    always #5 clk=~clk;
    reg rst_n=0, start=0;
    reg signed [31:0] m1=32'sd8388608, m2=32'sd16777216;
    wire busy,done,err,valid,class_id;
    wire signed [31:0] score0,score1;
    wire [3:0] img_req,w1_req,w2_req;
    wire [IW*4-1:0] img_addr;
    wire [W1W*4-1:0] w1_addr;
    wire [W2W*4-1:0] w2_addr;
    reg signed [31:0] img_data=32'h86a2_17e1,
                      w1_data=32'hd1f7_8491,
                      w2_data=32'h89ce_15a2;
    wire b1_req,b2_req,fcw_req,fcb_req;
    wire [B1W-1:0] b1_addr;
    wire [B2W-1:0] b2_addr;
    wire [FCW-1:0] fcw_addr;
    wire fcb_addr;
    reg signed [31:0] b1_data=0,b2_data=0,fcb_data=0;
    reg signed [7:0] fcw_data=0;

    reg signed [7:0] rom_img[0:N_IMG-1];
    reg signed [7:0] rom_w1[0:N_W1-1];
    reg signed [31:0] rom_b1[0:N_B1-1];
    reg signed [7:0] rom_w2[0:N_W2-1];
    reg signed [31:0] rom_b2[0:N_B2-1];
    reg signed [7:0] rom_fcw[0:N_FCW-1];
    reg signed [31:0] rom_fcb[0:1];
    reg signed [31:0] ref_conv1[0:N_OUT1-1];
    reg signed [31:0] ref_conv2[0:N_OUT2-1];
    reg signed [7:0] ref_pool[0:N_POOL-1];
    integer ref_q1[0:N_OUT1-1];
    integer ref_q2[0:N_OUT2-1];
    integer ref_gap[0:C2-1];
    longint signed ref_scores[0:1];
    reg signed [31:0] ref_m1,ref_m2;

    plantvision_tiny_cnn_pa2 #(
        .IMG_W(W),.IMG_H(H),.C0(C0),.C1(C1),.C2(C2)
    ) dut (
        .clk_50(clk),.rst_n(rst_n),.start_i(start),
        .conv1_q24_i(m1),.conv2_q24_i(m2),
        .busy_o(busy),.done_o(done),.error_o(err),
        .result_valid_o(valid),.class_id_o(class_id),
        .score0_o(score0),.score1_o(score1),
        .img_req_o(img_req),.img_addr_o(img_addr),.img_data_i(img_data),
        .c1_weight_req_o(w1_req),.c1_weight_addr_o(w1_addr),
        .c1_weight_data_i(w1_data),
        .c1_bias_req_o(b1_req),.c1_bias_addr_o(b1_addr),
        .c1_bias_data_i(b1_data),
        .c2_weight_req_o(w2_req),.c2_weight_addr_o(w2_addr),
        .c2_weight_data_i(w2_data),
        .c2_bias_req_o(b2_req),.c2_bias_addr_o(b2_addr),
        .c2_bias_data_i(b2_data),
        .fc_weight_req_o(fcw_req),.fc_weight_addr_o(fcw_addr),
        .fc_weight_data_i(fcw_data),
        .fc_bias_req_o(fcb_req),.fc_bias_addr_o(fcb_addr),
        .fc_bias_data_i(fcb_data)
    );

    // Four separate positive-edge registered ROM ports per convolution.
    // Unrequested byte lanes HOLD stale data, including padded and tail taps.
    integer mem_lane,mem_addr1,mem_addr2,mem_addr3;
    always @(posedge clk) if(rst_n) begin
        for(mem_lane=0;mem_lane<4;mem_lane=mem_lane+1) begin
            if(img_req[mem_lane]) begin
                mem_addr1=img_addr[mem_lane*IW +: IW];
                if(mem_addr1>=N_IMG) $fatal(1,"Image ROM OOB");
                img_data[mem_lane*8 +: 8] <= rom_img[mem_addr1];
            end
            if(w1_req[mem_lane]) begin
                mem_addr2=w1_addr[mem_lane*W1W +: W1W];
                if(mem_addr2>=N_W1) $fatal(1,"Conv1 weight ROM OOB");
                w1_data[mem_lane*8 +: 8] <= rom_w1[mem_addr2];
            end
            if(w2_req[mem_lane]) begin
                mem_addr3=w2_addr[mem_lane*W2W +: W2W];
                if(mem_addr3>=N_W2) $fatal(1,"Conv2 weight ROM OOB");
                w2_data[mem_lane*8 +: 8] <= rom_w2[mem_addr3];
            end
        end
        if(b1_req) begin
            if(b1_addr>=N_B1) $fatal(1,"Conv1 bias ROM OOB");
            b1_data<=rom_b1[b1_addr];
        end
        if(b2_req) begin
            if(b2_addr>=N_B2) $fatal(1,"Conv2 bias ROM OOB");
            b2_data<=rom_b2[b2_addr];
        end
        if(fcw_req) begin
            if(fcw_addr>=N_FCW) $fatal(1,"FC weight ROM OOB");
            fcw_data<=rom_fcw[fcw_addr];
        end
        if(fcb_req) fcb_data<=rom_fcb[fcb_addr];
    end

    function automatic integer q24(input longint signed accum,
                                   input longint signed mult);
        longint signed scaled;
        begin
            if(accum<=0) q24=0;
            else begin
                scaled=(accum*mult+64'sd8388608) >>> 24;
                q24=(scaled>127) ? 127 : integer'(scaled);
            end
        end
    endfunction

    // Simple independent signed patterns, with edge-focused modes.
    // mode0: mixed signed; 1: FC tie; 2: saturation + class1;
    // mode3: Conv1 overflow; 4: Conv2 overflow; 5: FC overflow;
    // mode6: Conv1 negative prefix underflow (cancelling later tap).
    task automatic fill_rom(input integer mode);
        integer i,c;
        begin
            ref_m1=(mode==2)?32'sd16777216:32'sd8388608;
            ref_m2=32'sd16777216;
            m1=ref_m1; m2=ref_m2;
            for(i=0;i<N_IMG;i=i+1)
                rom_img[i]=(i%23==0)?-128:
                           (i%31==0)?127:((i*17+9)%55)-27;
            for(i=0;i<N_W1;i=i+1)
                rom_w1[i]=(i%17==0)?-8:((i*11+5)%21)-10;
            for(i=0;i<N_W2;i=i+1)
                rom_w2[i]=(i%19==0)?12:((i*7+13)%17)-8;
            for(i=0;i<N_B1;i=i+1)
                rom_b1[i]=(i%2)?-75-i*11:147+i*19;
            for(i=0;i<N_B2;i=i+1)
                rom_b2[i]=(i%2)?-97-i*13:111+i*17;
            for(i=0;i<N_FCW;i=i+1)
                rom_fcw[i]=((i*13+7)%25)-12;
            rom_fcb[0]=-53;
            rom_fcb[1]=19;
            if(mode==1) begin
                for(c=0;c<C2;c=c+1)
                    rom_fcw[C2+c]=rom_fcw[c];
                rom_fcb[1]=rom_fcb[0];
            end
            if(mode==2) begin
                for(i=0;i<N_IMG;i=i+1) rom_img[i]=8'sd32;
                for(i=0;i<N_W1;i=i+1) rom_w1[i]=8'sd8;
                for(i=0;i<N_B1;i=i+1) rom_b1[i]=32'sd2000;
                for(i=0;i<N_W2;i=i+1) rom_w2[i]=8'sd8;
                for(i=0;i<N_B2;i=i+1) rom_b2[i]=32'sd2000;
                for(c=0;c<C2;c=c+1) begin
                    rom_fcw[c]=-8'sd5;
                    rom_fcw[C2+c]=8'sd7;
                end
                rom_fcb[0]=-100; rom_fcb[1]=31;
            end
            if(mode==3 || mode==4 || mode==5 || mode==6) begin
                for(i=0;i<N_IMG;i=i+1) rom_img[i]=8'sd1;
                for(i=0;i<N_W1;i=i+1) rom_w1[i]=8'sd1;
                for(i=0;i<N_B1;i=i+1) rom_b1[i]=32'sd100;
                for(i=0;i<N_W2;i=i+1) rom_w2[i]=8'sd1;
                for(i=0;i<N_B2;i=i+1) rom_b2[i]=32'sd100;
                for(i=0;i<N_FCW;i=i+1) rom_fcw[i]=8'sd1;
                rom_fcb[0]=10;
                rom_fcb[1]=20;
                if(mode==3) rom_b1[0]=32'sh7fff_ffff;
                if(mode==4) rom_b2[0]=32'sh7fff_ffff;
                if(mode==5) rom_fcb[0]=32'sh7fff_ffff;
                if(mode==6) begin
                    for(i=0;i<N_W1;i=i+1) rom_w1[i]=0;
                    rom_w1[4]=-127;
                    rom_w1[5]=127;
                    rom_b1[0]=-32'sh7fff_fff0;
                end
            end
        end
    endtask

    // Reference stage limit: 1 through Conv1/Pool, 2 through Conv2/GAP,
    // 3 through FC. For directed failure modes, compute all preceding
    // valid stages without asking the oracle to wrap an overflowing stage.
    task automatic compute_reference(input integer stage_limit);
        integer oc,ic,y,x,ky,kx,sy,sx,py,px,dy,dx,p,v,maxv,i,cls;
        longint signed sum,fc_sum,gap_sum;
        begin
            for(oc=0;oc<C1;oc=oc+1)
                for(y=0;y<H;y=y+1)
                    for(x=0;x<W;x=x+1) begin
                        sum=$signed(rom_b1[oc]);
                        for(ic=0;ic<C0;ic=ic+1)
                            for(ky=0;ky<3;ky=ky+1)
                                for(kx=0;kx<3;kx=kx+1) begin
                                    sy=y+ky-1; sx=x+kx-1;
                                    if(sy>=0 && sy<H && sx>=0 && sx<W)
                                        sum=sum+
                                            $signed(rom_img[(ic*H+sy)*W+sx])*
                                            $signed(rom_w1[(oc*C0+ic)*9+ky*3+kx]);
                                end
                        if(sum>64'sd2147483647 || sum< -64'sd2147483648)
                            $fatal(1,"Reference Conv1 overflow in successful job");
                        p=(oc*H+y)*W+x;
                        ref_conv1[p]=sum[31:0];
                        ref_q1[p]=q24(sum,$signed(ref_m1));
                    end
            for(oc=0;oc<C1;oc=oc+1)
                for(py=0;py<PH;py=py+1)
                    for(px=0;px<PW;px=px+1) begin
                        maxv=0;
                        for(dy=0;dy<2;dy=dy+1)
                            for(dx=0;dx<2;dx=dx+1) begin
                                v=ref_q1[(oc*H+2*py+dy)*W+2*px+dx];
                                if(v>maxv) maxv=v;
                            end
                        ref_pool[(oc*PH+py)*PW+px]=maxv;
                    end
            if(stage_limit>=2) for(oc=0;oc<C2;oc=oc+1) begin
                gap_sum=0;
                for(y=0;y<PH;y=y+1)
                    for(x=0;x<PW;x=x+1) begin
                        sum=$signed(rom_b2[oc]);
                        for(ic=0;ic<C1;ic=ic+1)
                            for(ky=0;ky<3;ky=ky+1)
                                for(kx=0;kx<3;kx=kx+1) begin
                                    sy=y+ky-1; sx=x+kx-1;
                                    if(sy>=0 && sy<PH && sx>=0 && sx<PW)
                                        sum=sum+
                                            $signed(ref_pool[(ic*PH+sy)*PW+sx])*
                                            $signed(rom_w2[(oc*C1+ic)*9+ky*3+kx]);
                                end
                        if(sum>64'sd2147483647 || sum< -64'sd2147483648)
                            $fatal(1,"Reference Conv2 overflow in successful job");
                        p=(oc*PH+y)*PW+x;
                        ref_conv2[p]=sum[31:0];
                        ref_q2[p]=q24(sum,$signed(ref_m2));
                        gap_sum=gap_sum+ref_q2[p];
                    end
                ref_gap[oc]=integer'((gap_sum+AREA/2)/AREA);
            end
            if(stage_limit>=3) for(cls=0;cls<2;cls=cls+1) begin
                fc_sum=$signed(rom_fcb[cls]);
                for(i=0;i<C2;i=i+1)
                    fc_sum=fc_sum+ref_gap[i]*$signed(rom_fcw[cls*C2+i]);
                if(fc_sum>64'sd2147483647 ||
                   fc_sum< -64'sd2147483648)
                    $fatal(1,"Reference FC overflow in successful job");
                ref_scores[cls]=fc_sum;
            end
        end
    endtask

    integer count1=0,countpool=0,count2=0,bias1=0,bias2=0;
    integer group1=0,group2=0,groups1=0,groups2=0;
    integer read_img=0,read_w1=0,read_w2=0,read_pool=0;
    integer padded1=0,padded2=0,tail1=0,tail2=0;
    integer fc_bias_count=0,fc_weight_count=0;
    integer last_image_hits=0,last_weight1_hits=0,last_weight2_hits=0;
    integer last_pool_hits=0,busy_starts=0,checks=0,cases=0,cycles=0;
    integer global_cycles=0;
    reg monitor=0,expect_error=0;
    integer reference_stage=0;
    reg [3:0] known_pool=0;
    reg signed [7:0] held_pool[0:3];
    integer lane,idx,oc_now,y_now,x_now,ic_now,ky_now,kx_now;
    integer sy_now,sx_now,expect_aa,expect_wa,actual_aa,actual_wa;
    reg [3:0] expect_act_mask,expect_w_mask;

    // Check each concurrent pool-buffer registered data response after NBA.
    always @(negedge clk) if(rst_n && monitor) begin
        for(integer l=0;l<4;l=l+1)
            if(reference_stage>=1 && known_pool[l] &&
               $signed(dut.c2_act_data[l*8 +: 8]) !== held_pool[l])
                $fatal(1,"Conv2 pool registered read mismatch lane=%0d got=%0d want=%0d",
                       l,$signed(dut.c2_act_data[l*8 +: 8]),held_pool[l]);
    end

    // ROM address/mask oracle checks the same flattened OIHW and CHW
    // contract by independent integer division/modulo, for both kernels.
    always @(posedge clk) if(rst_n) begin
        global_cycles=global_cycles+1;
        if(global_cycles>LIMIT*18)
            $fatal(1,"Global full CNN watchdog");
        if(monitor) begin
            if(start && busy) busy_starts=busy_starts+1;
            if(img_req!=0 && w1_req==0)
                $fatal(1,"Conv1 activation request without weight group");
            if(dut.c2_act_req!=0 && w2_req==0)
                $fatal(1,"Conv2 pool request without weight group");
            if(w1_req!=0 && w2_req!=0)
                $fatal(1,"Overlapping Conv1 and Conv2 ROM requests");
            if(b1_req) begin
                if(bias1!=count1 || group1!=0 ||
                   b1_addr !== count1/(W*H))
                    $fatal(1,"Conv1 bias request/address mismatch");
                bias1=bias1+1;
            end
            if(b2_req) begin
                if(bias2!=count2 || group2!=0 ||
                   b2_addr !== count2/AREA)
                    $fatal(1,"Conv2 bias request/address mismatch");
                bias2=bias2+1;
            end
            if(w1_req!=0 || w2_req!=0) begin
                if(w1_req!=0) begin
                    if(count1>=N_OUT1 || group1>=G1)
                        $fatal(1,"Extra Conv1 weight group");
                    oc_now=count1/(W*H); y_now=(count1/W)%H; x_now=count1%W;
                    expect_act_mask=0; expect_w_mask=0;
                    for(lane=0;lane<4;lane=lane+1) begin
                        idx=group1*4+lane;
                        expect_aa=0; expect_wa=0;
                        if(idx<T1) begin
                            expect_w_mask[lane]=1;
                            expect_wa=oc_now*T1+idx;
                            ic_now=idx/9; ky_now=(idx%9)/3; kx_now=idx%3;
                            sy_now=y_now+ky_now-1; sx_now=x_now+kx_now-1;
                            if(sy_now>=0 && sy_now<H && sx_now>=0 && sx_now<W) begin
                                expect_act_mask[lane]=1;
                                expect_aa=(ic_now*H+sy_now)*W+sx_now;
                            end
                        end
                        actual_aa=img_addr[lane*IW +: IW];
                        actual_wa=w1_addr[lane*W1W +: W1W];
                        if(actual_aa !== expect_aa || actual_wa !== expect_wa)
                            $fatal(1,"Conv1 address mismatch output=%0d group=%0d lane=%0d got act=%0d w=%0d expected act=%0d w=%0d",
                                   count1,group1,lane,actual_aa,actual_wa,
                                   expect_aa,expect_wa);
                        if(expect_act_mask[lane]) begin
                            read_img=read_img+1;
                            if(expect_aa==N_IMG-1) last_image_hits=last_image_hits+1;
                        end else if(expect_w_mask[lane]) padded1=padded1+1;
                        if(expect_w_mask[lane]) begin
                            read_w1=read_w1+1;
                            if(expect_wa==N_W1-1) last_weight1_hits=last_weight1_hits+1;
                        end
                    end
                    if(img_req !== expect_act_mask || w1_req !== expect_w_mask)
                        $fatal(1,"Conv1 request mask mismatch output=%0d group=%0d",count1,group1);
                    if(group1==G1-1) begin
                        if(expect_w_mask !== ((T1%4==0)?15:((1<<(T1%4))-1)))
                            $fatal(1,"Conv1 trailing 4-lane group mask");
                        tail1=tail1+1;
                    end
                    groups1=groups1+1; group1=group1+1;
                end
                if(w2_req!=0) begin
                    if(count2>=N_OUT2 || group2>=G2)
                        $fatal(1,"Extra Conv2 weight group");
                    oc_now=count2/AREA; y_now=(count2/PW)%PH; x_now=count2%PW;
                    expect_act_mask=0; expect_w_mask=0;
                    for(lane=0;lane<4;lane=lane+1) begin
                        idx=group2*4+lane;
                        expect_aa=0; expect_wa=0;
                        if(idx<T2) begin
                            expect_w_mask[lane]=1;
                            expect_wa=oc_now*T2+idx;
                            ic_now=idx/9; ky_now=(idx%9)/3; kx_now=idx%3;
                            sy_now=y_now+ky_now-1; sx_now=x_now+kx_now-1;
                            if(sy_now>=0 && sy_now<PH && sx_now>=0 && sx_now<PW) begin
                                expect_act_mask[lane]=1;
                                expect_aa=(ic_now*PH+sy_now)*PW+sx_now;
                            end
                        end
                        actual_aa=dut.c2_act_addr[lane*PWID +: PWID];
                        actual_wa=w2_addr[lane*W2W +: W2W];
                        if(actual_aa !== expect_aa || actual_wa !== expect_wa)
                            $fatal(1,"Conv2 address mismatch output=%0d group=%0d lane=%0d got act=%0d w=%0d expected act=%0d w=%0d",
                                   count2,group2,lane,actual_aa,actual_wa,
                                   expect_aa,expect_wa);
                        if(expect_act_mask[lane]) begin
                            read_pool=read_pool+1;
                            held_pool[lane]=ref_pool[expect_aa];
                            known_pool[lane]=1;
                            if(expect_aa==N_POOL-1) last_pool_hits=last_pool_hits+1;
                        end else if(expect_w_mask[lane]) padded2=padded2+1;
                        if(expect_w_mask[lane]) begin
                            read_w2=read_w2+1;
                            if(expect_wa==N_W2-1) last_weight2_hits=last_weight2_hits+1;
                        end
                    end
                    if(dut.c2_act_req !== expect_act_mask ||
                       w2_req !== expect_w_mask)
                        $fatal(1,"Conv2 request mask mismatch output=%0d group=%0d",count2,group2);
                    if(group2==G2-1) begin
                        if(expect_w_mask !== ((T2%4==0)?15:((1<<(T2%4))-1)))
                            $fatal(1,"Conv2 trailing 4-lane group mask");
                        tail2=tail2+1;
                    end
                    groups2=groups2+1; group2=group2+1;
                end
            end
            if(dut.conv1_and_pool.conv_out_valid &&
               dut.conv1_and_pool.conv_out_ready) begin
                if(reference_stage>=1 && (count1>=N_OUT1 ||
                            dut.conv1_and_pool.conv_out_addr !== count1 ||
                            dut.conv1_and_pool.conv_out_acc !== ref_conv1[count1] ||
                            dut.conv1_and_pool.quantized !== ref_q1[count1]))
                    $fatal(1,"Conv1 scalar/Q24 mismatch at CHW[%0d] got addr=%0d acc=%0d q=%0d expected acc=%0d q=%0d",
                           count1,dut.conv1_and_pool.conv_out_addr,
                           dut.conv1_and_pool.conv_out_acc,
                           dut.conv1_and_pool.quantized,
                           ref_conv1[count1],ref_q1[count1]);
                if(group1!=G1 || bias1!=count1+1)
                    $fatal(1,"Conv1 output before complete ROM groups/bias");
                count1=count1+1; group1=0; checks=checks+1;
            end
            if(dut.c1_pool_valid) begin
                if(reference_stage>=1 &&
                   (countpool>=N_POOL ||
                    dut.c1_pool_addr !== countpool ||
                    dut.c1_pool_word !== ref_pool[countpool]))
                    $fatal(1,"Pool mismatch [%0d] addr=%0d value=%0d expected=%0d",
                           countpool,dut.c1_pool_addr,
                           dut.c1_pool_word,ref_pool[countpool]);
                countpool=countpool+1; checks=checks+1;
            end
            if(dut.c2_out_valid && dut.state==2) begin
                if(reference_stage>=2 &&
                   (count2>=N_OUT2 || dut.c2_out_addr !== count2 ||
                    dut.c2_out_acc !== ref_conv2[count2] ||
                    dut.c2_q !== ref_q2[count2]))
                    $fatal(1,"Conv2 scalar mismatch CHW[%0d]: addr=%0d acc=%0d expected=%0d q=%0d expected=%0d",
                           count2,dut.c2_out_addr,dut.c2_out_acc,
                           ref_conv2[count2],dut.c2_q,ref_q2[count2]);
                if(group2!=G2 || bias2!=count2+1)
                    $fatal(1,"Conv2 output before complete ROM groups/bias");
                count2=count2+1; group2=0; checks=checks+1;
            end
            if(fcb_req) begin
                if(fcb_addr !== fc_bias_count || fc_bias_count>=2)
                    $fatal(1,"FC bias request address/order wrong");
                fc_bias_count=fc_bias_count+1;
            end
            if(fcw_req) begin
                if(fcw_addr !== fc_weight_count || fc_weight_count>=N_FCW)
                    $fatal(1,"FC weight request address/order wrong");
                fc_weight_count=fc_weight_count+1;
            end
        end
    end

    task automatic reset_dut;
        begin
            @(negedge clk); rst_n=0; start=0; monitor=0;
            repeat(3) @(negedge clk);
            if(busy!==0 || done!==0 || err!==0 ||
               valid!==0 || score0!==0 || score1!==0 || class_id!==0)
                $fatal(1,"Full CNN synchronous reset contract failed");
            rst_n=1;
        end
    endtask

    task automatic begin_job(input integer mode);
        begin
            @(negedge clk);
            if(busy || done) $fatal(1,"Unexpected busy/done before START");
            fill_rom(mode);
            reference_stage=(mode==4)?1:((mode==5)?2:
                             ((mode==3 || mode==6)?0:3));
            if(reference_stage>0) compute_reference(reference_stage);
            count1=0;countpool=0;count2=0;bias1=0;bias2=0;
            group1=0;group2=0;groups1=0;groups2=0;
            read_img=0;read_w1=0;read_w2=0;read_pool=0;
            padded1=0;padded2=0;tail1=0;tail2=0;
            fc_bias_count=0;fc_weight_count=0;last_image_hits=0;
            last_weight1_hits=0;last_weight2_hits=0;last_pool_hits=0;
            busy_starts=0; known_pool=0;
            expect_error=(mode>=3);
            monitor=1;
            start=1;
            @(negedge clk); start=0;
            if(!busy || done || err || valid)
                $fatal(1,"Valid START not accepted");
        end
    endtask

    task automatic wait_job(input integer mode,input integer maxclks);
        integer t,k;
        reg signed [31:0] saved_score0,saved_score1;
        reg saved_class;
        begin
            t=0;
            while(!done && t<maxclks) begin
                @(negedge clk); t=t+1;
                if(!done && !busy)
                    $fatal(1,"BUSY fell before DONE mode=%0d cycle=%0d",mode,t);
            end
            if(!done)
                $fatal(1,"Full CNN timeout mode=%0d after=%0d conv1=%0d pool=%0d conv2=%0d",
                       mode,t,count1,countpool,count2);
            if(busy || err !== expect_error || valid === expect_error)
                $fatal(1,"Full CNN DONE/error/result status wrong mode=%0d",mode);
            saved_score0=score0;
            saved_score1=score1;
            saved_class=class_id;
            if(!expect_error) begin
                if(count1!=N_OUT1 || countpool!=N_POOL || count2!=N_OUT2 ||
                   bias1!=N_OUT1 || bias2!=N_OUT2 ||
                   groups1!=N_OUT1*G1 || groups2!=N_OUT2*G2 ||
                   read_img!=VALID1 || read_pool!=VALID2 ||
                   read_w1!=N_OUT1*T1 || read_w2!=N_OUT2*T2 ||
                   padded1!=N_OUT1*T1-VALID1 ||
                   padded2!=N_OUT2*T2-VALID2 ||
                   tail1!=N_OUT1 || tail2!=N_OUT2 ||
                   fc_bias_count!=2 || fc_weight_count!=N_FCW ||
                   last_image_hits==0 || last_weight1_hits==0 ||
                   last_weight2_hits==0 || last_pool_hits==0)
                    $fatal(1,"Full CNN coverage failure c1=%0d pool=%0d c2=%0d act1=%0d/%0d act2=%0d/%0d fc=%0d/%0d",
                           count1,countpool,count2,read_img,VALID1,
                           read_pool,VALID2,fc_bias_count,fc_weight_count);
                for(k=0;k<C2;k=k+1)
                    if(dut.gap_data[k] !== ref_gap[k])
                        $fatal(1,"GAP[%0d] got=%0d expected=%0d",
                               k,dut.gap_data[k],ref_gap[k]);
                if(score0 !== ref_scores[0] || score1 !== ref_scores[1] ||
                   class_id !== (ref_scores[1]>ref_scores[0]))
                    $fatal(1,"FC/class mismatch actual=%0d,%0d class=%b ref=%0d,%0d class=%b",
                           score0,score1,class_id,
                           ref_scores[0],ref_scores[1],
                           ref_scores[1]>ref_scores[0]);
                checks=checks+C2+3;
            end
            cases=cases+1;
            cycles=cycles+t;
            monitor=0;
            $display("PA2_FULL_CNN_CASE_PASS mode=%0d shape=%0dx%0d C=%0d/%0d/%0d err=%b conv1=%0d pool=%0d conv2=%0d scores=%0d,%0d class=%b cycles=%0d",
                     mode,W,H,C0,C1,C2,err,count1,countpool,count2,
                     score0,score1,class_id,t);
            @(negedge clk);
            if(done) $fatal(1,"DONE must pulse for one cycle");
            repeat(3) @(negedge clk);
            if(err!==expect_error || valid===expect_error || busy ||
               score0 !== saved_score0 || score1 !== saved_score1 ||
               class_id !== saved_class)
                $fatal(1,"Sticky error/result after DONE incorrect");
        end
    endtask

    initial begin
`ifdef PA2_FULL_32
        reset_dut();
        begin_job(0);
        // Test Q24 latch and ignore busy START without altering reference.
        repeat(36) @(negedge clk);
        start=1; m1=32'sd1; m2=32'sd1;
        @(negedge clk); start=0;
        wait_job(0,LIMIT);
        begin_job(2);
        wait_job(2,LIMIT);
        if(cases!=2) $fatal(1,"Wrong full-size scenario count");
`else
        reset_dut();
        begin_job(0);
        repeat(36) @(negedge clk);
        start=1; m1=32'sd1; m2=32'sd1;
        @(negedge clk); start=0;
        wait_job(0,LIMIT);
        if(busy_starts!=1)
            $fatal(1,"Did not exercise busy START ignore");
        begin_job(1); wait_job(1,LIMIT);
        if(score0!==score1 || class_id!==0)
            $fatal(1,"FC score tie must select class 0");
        begin_job(2); wait_job(2,LIMIT);
        if(class_id!==1)
            $fatal(1,"High-activation scenario must select class 1");
        reset_dut();
        begin_job(3); wait_job(3,LIMIT);
        reset_dut();
        begin_job(4); wait_job(4,LIMIT);
        reset_dut();
        begin_job(5); wait_job(5,LIMIT);
        reset_dut();
        begin_job(6); wait_job(6,LIMIT);

        // Reject both bad Q24 coefficients before issuing any ROM request.
        reset_dut();
        @(negedge clk); m1=0; m2=32'sd16777216; start=1;
        @(negedge clk); start=0;
        if(!done || !err || busy || valid || img_req!=0)
            $fatal(1,"Invalid Conv1 Q24 accepted");
        cases=cases+1;
        reset_dut();
        @(negedge clk); m1=32'sd16777216; m2=-32'sd1; start=1;
        @(negedge clk); start=0;
        if(!done || !err || busy || valid || img_req!=0)
            $fatal(1,"Invalid Conv2 Q24 accepted");
        cases=cases+1;

        reset_dut();
        begin_job(0);
        repeat(110) @(negedge clk);
        if(!busy || count1==0 || count1>=N_OUT1)
            $fatal(1,"Reset test not reached in-flight Conv1");
        reset_dut();
        begin_job(0); wait_job(0,LIMIT);
        cases=cases+1; // reset-abort and clean restart is a directed scenario
        if(cases!=11) $fatal(1,"Wrong 4x4 scenario count %0d",cases);
`endif
        $display("PA2_FULL_CNN_INDEPENDENT_ALL_PASS dims=%0dx%0d C=%0d/%0d/%0d cases=%0d checks=%0d cycles=%0d",
                 W,H,C0,C1,C2,cases,checks,cycles);
        $finish;
    end
endmodule

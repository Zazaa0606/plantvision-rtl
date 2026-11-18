// Developer smoke for 640x480/25MHz VGA raster and RTL RGB/status overlay.
// Not an independently authored acceptance test or physical VGA signal test.
module tb_vga_timing_developer;
    reg clk=0, rst_n=0, busy=0, err=0, valid=0, cls=0;
    wire hs, vs, tick, active, image_visible;
    wire [3:0] r,g,b;
    wire [9:0] x,y;
    wire [4:0] ix,iy;
    wire [11:0] image_rgb={ix[3:0],iy[3:0],4'hb};
    integer expect_x=0, expect_y=0, n=0, visible_count=0;
    integer hsync_low_count=0, vsync_low_count=0;
    always #10 clk=~clk;
    plantvision_vga_640x480 dut(
        .clk_50(clk), .rst_n(rst_n), .busy_i(busy), .error_i(err),
        .result_valid_i(valid), .class_id_i(cls),
        .image_rgb_i(image_rgb), .image_x_o(ix), .image_y_o(iy),
        .image_visible_o(image_visible),
        .hsync_o(hs), .vsync_o(vs), .red_o(r),
        .green_o(g), .blue_o(b), .pixel_tick_o(tick),
        .x_o(x), .y_o(y), .active_o(active)
    );
    initial begin
        repeat (3) @(negedge clk);
        rst_n=1;
        while (n < 800*525) begin
            @(negedge clk);
            if (tick) begin
                if (x!==expect_x || y!==expect_y)
                    $fatal(1,"VGA raster mismatch pixel=%0d got=%0d,%0d expected=%0d,%0d",
                           n,x,y,expect_x,expect_y);
                if (hs !== !(x>=656 && x<752) ||
                    vs !== !(y>=490 && y<492))
                    $fatal(1,"Sync pulse mismatch at x=%0d y=%0d",x,y);
                if (active !== (x<640 && y<480))
                    $fatal(1,"Active-video mismatch at %0d,%0d",x,y);
                if (active) visible_count=visible_count+1;
                if (!hs) hsync_low_count=hsync_low_count+1;
                if (!vs) vsync_low_count=vsync_low_count+1;
                if (x==42 && y==110 && {r,g,b}!==12'h11b)
                    $fatal(1,"32x32 source pixel lookup mismatch");
                if (x==390 && y==150 && {r,g,b}!==12'h344)
                    $fatal(1,"VGA ready color mismatch");
                if (x==390 && y==200 && {r,g,b}!==12'hba0)
                    $fatal(1,"VGA busy color mismatch");
                if (x==390 && y==260 && {r,g,b}!==12'h900)
                    $fatal(1,"VGA error color mismatch");
                if (x==390 && y==320 && {r,g,b}!==12'h1a4)
                    $fatal(1,"VGA class 0 color mismatch");
                if (x==390 && y==360 && {r,g,b}!==12'hc22)
                    $fatal(1,"VGA class 1 color mismatch");
                n=n+1;
                if (expect_x==799) begin
                    expect_x=0;
                    expect_y=expect_y==524 ? 0 : expect_y+1;
                end else expect_x=expect_x+1;
                if (x==0 && y==160) busy=1;
                if (x==0 && y==220) begin busy=0; err=1; end
                if (x==0 && y==280) begin err=0;valid=1;cls=0; end
                if (x==0 && y==340) cls=1;
            end
        end
        if (visible_count != 640*480 ||
            hsync_low_count != 96*525 ||
            vsync_low_count != 2*800)
            $fatal(1,"VGA frame totals incorrect visible=%0d hs=%0d vs=%0d",
                   visible_count,hsync_low_count,vsync_low_count);
        $display("VGA_DEVELOPER_RASTER_PASS pixels=%0d visible=%0d hs_low=%0d vs_low=%0d",
                 n,visible_count,hsync_low_count,vsync_low_count);
        $finish;
    end
endmodule

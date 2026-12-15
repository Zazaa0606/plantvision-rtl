#include "Vplantvision_top.h"
#include "verilated.h"
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#ifndef PLANTVISION_CNN_LANES
#define PLANTVISION_CNN_LANES 4
#endif
static_assert(PLANTVISION_CNN_LANES == 1 || PLANTVISION_CNN_LANES == 4);
namespace fs = std::filesystem;
using Words = std::vector<uint32_t>;
static void require(bool ok, const char* why) { if(!ok) throw std::runtime_error(why); }
static Words rom(const fs::path& p, size_t count, unsigned width) {
    std::ifstream f(p);
    require(bool(f), "ROM open");
    Words a; std::string s;
    const uint64_t limit = uint64_t(1)<<width;
    while(f>>s) {
        size_t used=0; auto n=std::stoull(s,&used,16);
        require(used==s.size() && n<limit,"ROM word width");
        a.push_back(uint32_t(n));
    }
    require(a.size()==count,"ROM length"); return a;
}
struct Sample {
    Words chw;
    std::array<uint16_t,1024> rgb{};
    int32_t a,b;
    unsigned cls;
};
struct Model {
    Words w1,b1,w2,b2,wf,bf,m;
    explicit Model(const fs::path& p):w1(rom(p/"conv1_w8.mem",108,8)),b1(rom(p/"conv1_b32.mem",4,32)),
        w2(rom(p/"conv2_w8.mem",288,8)),b2(rom(p/"conv2_b32.mem",8,32)),
        wf(rom(p/"fc_w8.mem",16,8)),bf(rom(p/"fc_b32.mem",2,32)),m(rom(p/"conv_q24_m32.mem",2,32)) {
        require(m[0]>0 && m[0]<=0x7fffffff && m[1]>0 && m[1]<=0x7fffffff,"Q24 positive");
    }
    bool same(const Model& x) const {return w1==x.w1&&b1==x.b1&&w2==x.w2&&b2==x.b2&&wf==x.wf&&bf==x.bf&&m==x.m;}
};
static Sample load(const fs::path& p, int32_t a,int32_t b) {
    Sample s{}; s.a=a;s.b=b;s.cls=b>a;
    s.chw=rom(p/"train_sample_chw8.mem",3072,8);
    std::ifstream f(p/"source_rgb32.ppm",std::ios::binary);
    std::string line; std::getline(f,line); require(line=="P6","PPM magic");
    std::getline(f,line); require(line=="32 32","PPM dims");
    std::getline(f,line); require(line=="255","PPM maxval");
    for(unsigned i=0;i<1024;++i) {
        unsigned char c[3]; require(bool(f.read(reinterpret_cast<char*>(c),3)),"PPM truncated");
        for(unsigned ch=0;ch<3;++ch) require(((unsigned(c[ch])+128)&255)==s.chw.at(ch*1024+i),"CHW/RGB mismatch");
        s.rgb[i]=uint16_t((c[0]>>4)*256+(c[1]>>4)*16+(c[2]>>4));
    }
    require(f.peek()==EOF,"PPM trailing bytes"); return s;
}
class Demo {
    Vplantvision_top d;
    Model m;
    std::array<Sample,2> samples;
    uint64_t clocks=0, reads=0, frames=0;
    unsigned pixel=0, vis=0, hl=0, vl=0, imgchecks=0, id=0, state=0, valid=0;
    unsigned last_id=0,last_state=0,last_valid=0;
    std::vector<uint8_t> capture=std::vector<uint8_t>(640*480*3), last;
    static uint32_t packed(uint32_t old,unsigned req,uint64_t addr,unsigned width,const Words& mem) {
        for(unsigned l=0;l<4;++l) if(req&(1u<<l)) {
            uint64_t ix=(addr>>(l*width))&((uint64_t(1)<<width)-1);
            old=(old&~(0xffu<<(8*l)))|(mem.at(ix)<<(8*l));
        }
        return old;
    }
    void display_input() {
        d.display_rgb_i=d.display_sample_valid_o ?
            samples.at(d.display_sample_id_o).rgb.at(32*d.display_y_o+d.display_x_o):0;
        d.eval();
    }
    void pixel_capture() {
        if(!d.rst_n || !d.vga_pixel_tick_o) return;
        unsigned x=pixel%800,y=pixel/800;
        require(d.vga_x_o==x && d.vga_y_o==y,"raster coordinates");
        require(bool(d.vga_hsync_o)==!(x>=656&&x<752),"HSYNC");
        require(bool(d.vga_vsync_o)==!(y>=490&&y<492),"VSYNC");
        if(pixel==0) { id=d.display_sample_id_o;state=d.display_state_o;valid=d.display_sample_valid_o; }
        require(id==d.display_sample_id_o && state==d.display_state_o && valid==d.display_sample_valid_o,"frame snapshot changed");
        hl+=!d.vga_hsync_o;vl+=!d.vga_vsync_o;
        bool active=x<640&&y<480;
        require(bool(d.vga_active_o)==active,"active video");
        unsigned rgb=(d.vga_red_o<<8)|(d.vga_green_o<<4)|d.vga_blue_o;
        if(active) {
            size_t i=(size_t(y)*640+x)*3;
            capture[i]=17*d.vga_red_o;capture[i+1]=17*d.vga_green_o;capture[i+2]=17*d.vga_blue_o;++vis;
        } else require(rgb==0,"blanking");
        bool inside=x>=32&&x<352&&y>=100&&y<420;
        require(bool(d.display_visible_o)==inside,"image region");
        if(inside) {
            require(d.display_x_o==(x-32)/10&&d.display_y_o==(y-100)/10,"image lookup");
            unsigned want=valid?samples.at(id).rgb.at(((y-100)/10)*32+(x-32)/10):0;
            require(rgb==want,"image pixel mismatch");++imgchecks;
        }
        if(x==400&&y==150) {
            const unsigned colors[]={0x344,0xba0,0x1a4,0xc22,0x900};
            require(state<5&&rgb==colors[state],"status pin color");
        }
        if(++pixel==420000) {
            require(vis==307200&&hl==50400&&vl==1600&&imgchecks==102400,"frame counts");
            last=capture;last_id=id;last_state=state;last_valid=valid;
            std::cout<<"FRAME "<<frames<<" sample="<<id<<" valid="<<valid<<" state="<<state<<" pixels="<<vis<<" image="<<imgchecks<<"\n";
            ++frames;pixel=vis=hl=vl=imgchecks=0;
        }
    }
    void tick() {
        d.clk_50=0;d.eval();display_input();
        uint32_t img=d.img_data_i,w1=d.c1_weight_data_i,w2=d.c2_weight_data_i,
                 b1=d.c1_bias_data_i,b2=d.c2_bias_data_i,bf=d.fc_bias_data_i;
        uint8_t wf=d.fc_weight_data_i;
        if(d.rst_n) {
            if constexpr (PLANTVISION_CNN_LANES == 1) {
                require((d.img_req_o & 14)==0 && (d.c1_weight_req_o & 14)==0 &&
                        (d.c2_weight_req_o & 14)==0, "PA1 unused lane request");
                require((d.img_addr_o >> 12)==0 && (d.c1_weight_addr_o >> 7)==0 &&
                        (d.c2_weight_addr_o >> 9)==0, "PA1 unused lane address");
            }
            if(d.img_req_o) img=packed(img,d.img_req_o,d.img_addr_o,12,samples.at(d.cnn_sample_id_o).chw);
            w1=packed(w1,d.c1_weight_req_o,d.c1_weight_addr_o,7,m.w1);
            w2=packed(w2,d.c2_weight_req_o,d.c2_weight_addr_o,9,m.w2);
            if(d.c1_bias_req_o)b1=m.b1.at(d.c1_bias_addr_o);
            if(d.c2_bias_req_o)b2=m.b2.at(d.c2_bias_addr_o);
            if(d.fc_weight_req_o)wf=m.wf.at(d.fc_weight_addr_o);
            if(d.fc_bias_req_o)bf=m.bf.at(d.fc_bias_addr_o);
            reads+=d.img_req_o||d.c1_weight_req_o||d.c2_weight_req_o||d.c1_bias_req_o||d.c2_bias_req_o||d.fc_weight_req_o||d.fc_bias_req_o;
        }
        d.clk_50=1;d.eval();
        d.img_data_i=img;d.c1_weight_data_i=w1;d.c2_weight_data_i=w2;
        d.c1_bias_data_i=b1;d.c2_bias_data_i=b2;d.fc_weight_data_i=wf;d.fc_bias_data_i=bf;
        display_input();++clocks;pixel_capture();
    }
    void reset() {
        d.rst_n=0;d.start_i=0;pixel=vis=hl=vl=imgchecks=0;
        for(int i=0;i<4;++i)tick();
        require(!d.busy_o&&!d.done_o&&!d.error_o&&!d.result_valid_o&&!d.display_sample_valid_o&&d.display_state_o==0,"reset contract");
        d.rst_n=1;
    }
    void start(unsigned sid) {d.sample_id_i=sid;d.start_i=1;tick();d.start_i=0;}
    void seek_middle() {
        for(unsigned i=0;i<840001;++i) {
            if(d.vga_pixel_tick_o&&d.vga_x_o==400&&d.vga_y_o==150)return;
            tick();
        }
        throw std::runtime_error("seek timeout");
    }
    void job(unsigned sid) {
        auto begin=clocks;
        start(sid);
        require(d.busy_o&&!d.done_o&&!d.result_valid_o&&!d.error_o&&d.cnn_sample_id_o==sid,"START contract");
        for(unsigned i=0;i<20;++i)tick();
        start(15); // ignored while busy; must neither change ID nor raise error
        require(d.busy_o&&!d.error_o&&d.cnn_sample_id_o==sid,"busy START ignored");
        for(unsigned i=0;!d.done_o&&i<(PLANTVISION_CNN_LANES==1 ? 700000u : 200000u);++i) {
            d.sample_id_i=(i&1)?1:0;tick();
            require(d.cnn_sample_id_o==sid,"CNN ID changed");
        }
        auto& s=samples.at(sid);
        require(d.done_o&&!d.busy_o&&!d.error_o&&d.result_valid_o,"completion contract");
        require(int32_t(d.score0_o)==s.a&&int32_t(d.score1_o)==s.b&&d.class_id_o==s.cls,"CNN score mismatch");
        require(clocks-begin==(PLANTVISION_CNN_LANES==1 ? 573501u : 114749u),"inference cycles");
        std::cout<<"CNN_DONE sample="<<sid<<" scores="<<s.a<<","<<s.b<<" class="<<s.cls<<" cycles="<<clocks-begin<<"\n";
        tick();require(!d.done_o&&d.result_valid_o,"done pulse");
    }
    void wait_result(unsigned sid,const fs::path& path) {
        auto first=frames;bool processing=false;
        while(frames-first<5) {
            auto n=frames;
            do tick();while(frames==n);
            if(last_valid&&last_id==sid&&last_state==1)processing=true;
            if(last_valid&&last_id==sid&&last_state==2+samples.at(sid).cls) {
                require(processing,"missing PROCESSING frame");
                std::ofstream f(path,std::ios::binary);f<<"P6\n640 480\n255\n";
                f.write(reinterpret_cast<const char*>(last.data()),last.size());require(bool(f),"capture write");
                return;
            }
        }
        throw std::runtime_error("result frame timeout");
    }
public:
    Demo(const fs::path& in,int a,int b,int c,int e):
        m(in/"train_truth_0"),samples{load(in/"train_truth_0",a,b),load(in/"train_truth_1",c,e)} {
        require(m.same(Model(in/"train_truth_1")),"samples use different weights");
        d.clk_50=0;d.rst_n=0;d.start_i=0;d.sample_id_i=0;
        d.conv1_q24_i=m.m[0];d.conv2_q24_i=m.m[1];
        d.img_data_i=d.c1_weight_data_i=d.c2_weight_data_i=d.c1_bias_data_i=d.c2_bias_data_i=d.fc_bias_data_i=d.fc_weight_data_i=0;
        d.display_rgb_i=0;
    }
    void run(const fs::path& out) {
        fs::create_directories(out);reset();
        job(0);wait_result(0,out/"sample0.ppm");
        seek_middle();require(d.display_sample_valid_o&&d.display_sample_id_o==0,"previous snapshot missing");
        job(1);wait_result(1,out/"sample1.ppm");
        seek_middle();auto prior=reads;start(15);
        require(!d.busy_o&&d.done_o&&d.error_o&&!d.result_valid_o&&d.score0_o==0&&d.score1_o==0,"invalid sample handling");
        auto first=frames;
        while(frames-first<3) {
            auto n=frames;do tick();while(frames==n);
            if(last_state==4){require(!last_valid,"invalid sample display not blank");break;}
        }
        require(last_state==4&&!last_valid&&reads==prior,"invalid ID accessed ROM");
        std::cout<<"INVALID_ID_PASS no ROM access\n";
        start(0);require(d.busy_o&&!d.error_o,"recovery START");
        for(int i=0;i<20;++i)tick();
        reset();job(0);wait_result(0,out/"recovered_sample0.ppm");
        std::cout<<"SYSTEM_DEVELOPER_DEMO_PASS frames="<<frames<<" reset_recovery=PASS\n";
        d.final();
    }
};
int main(int argc,char** argv) {
    Verilated::commandArgs(argc,argv);
    if(argc!=7){std::cerr<<"usage: demo fixture_dir output_dir score00 score01 score10 score11\n";return 2;}
    try {Demo demo(argv[1],std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]),std::stoi(argv[6]));demo.run(argv[2]);}
    catch(const std::exception& e){std::cerr<<"DEMO_FAIL: "<<e.what()<<"\n";return 1;}
}

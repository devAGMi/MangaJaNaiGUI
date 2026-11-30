// Direct ABI smoke test, no dispatcher or Python.
#include "aji_image.h"
#include <cstdio>
#include <vector>
#include <stdexcept>
#include <fstream>
#include <iostream>
#include <algorithm>

static int progress(void*,int done,int total) {
    std::cout<<"tile="<<done<<"/"<<total<<"\n"; return 0;
}
static int cancel(void*,int done,int) {return done>=1;}
static void memory(aji_img_ctx* c,aji_img_model* m,const char* stage) {
    aji_img_memory v{};
    int rc=aji_img_memory_get(c,m,&v);
    if(rc!=0) throw std::runtime_error(std::string("memory query ")+stage+": "+aji_img_last_error(c));
    std::cout<<"memory_stage="<<stage<<" free_bytes="<<v.device_free<<" total_bytes="<<v.device_total<<"\n";
}
int main(int argc,char** argv) {
    aji_img_ctx* c=nullptr; aji_img_model* m=nullptr;
    try {
        if(argc!=2 && argc!=3) throw std::runtime_error("usage: aji_zluda_smoke MODEL [TILE]");
        int tile=argc==3?std::stoi(argv[2]):64;
        if(tile<64 || tile>512) throw std::runtime_error("tile must be 64..512");
        aji_img_device d{};
        int n=aji_img_enum_devices(5,&d,1);
        if(n<1) throw std::runtime_error("no ZLUDA device");
        std::cout<<"device="<<d.name<<" vram_bytes="<<d.vram_bytes<<" id="<<d.id<<"\n";
        aji_img_create_params p{}; p.api_version=AJI_IMAGE_API_VERSION;p.backend=5;p.device_id=d.id;
        char err[1024]{};
        c=aji_img_create(&p,err,sizeof(err));
        if(!c) throw std::runtime_error(err);
        memory(c,nullptr,"before_load");
        aji_img_model_params mp{}; mp.onnx_path=argv[1];mp.tile_w=tile;mp.tile_h=tile;mp.overlap=std::min(128,tile/2);
        m=aji_img_load(c,&mp);
        if(!m) throw std::runtime_error(aji_img_last_error(c));
        memory(c,m,"after_load");
        aji_img_model_info info{};
        if(aji_img_model_info_get(m,&info)!=0 || (info.scale!=2 && info.scale!=4)) throw std::runtime_error("expected 2x or 4x model");
        std::cout<<"scale="<<info.scale<<" tile="<<info.tile_w<<"x"<<info.tile_h<<" overlap="<<info.overlap<<"\n";
        int w=info.tile_w+33,h=info.tile_h+17,ow=w*info.scale,oh=h*info.scale;
        std::vector<uint8_t> input(size_t(w)*h*3),output(size_t(ow)*oh*3),again(output.size());
        for(int y=0;y<h;++y) for(int x=0;x<w;++x) for(int k=0;k<3;++k)
            input[(size_t(y)*w+x)*3+k]=uint8_t((x*3+y*5+k*47)%256);
        aji_img_buffer in{w,h,3,w*3,input.data()},out{ow,oh,3,ow*3,output.data()};
        int rc=aji_img_upscale(m,&in,&out,progress,nullptr);
        if(rc!=0) throw std::runtime_error(aji_img_last_error(c));
        memory(c,m,"after_upscale");
        out.data=again.data();
        rc=aji_img_upscale(m,&in,&out,nullptr,nullptr);
        if(rc!=0 || output!=again) throw std::runtime_error("repeat output mismatch");
        rc=aji_img_upscale(m,&in,&out,cancel,nullptr);
        if(rc!=AJI_IMG_CANCELLED) throw std::runtime_error("cancellation not propagated");
        std::ofstream file("aji-zluda-test.ppm",std::ios::binary);
        file<<"P6\n"<<ow<<" "<<oh<<"\n255\n";
        file.write(reinterpret_cast<const char*>(output.data()),output.size());file.close();
        if(!file) throw std::runtime_error("cannot save test PPM");
        aji_img_release(&m);memory(c,nullptr,"after_release");aji_img_destroy(&c);
        std::cout<<"output="<<ow<<"x"<<oh<<" repeat=identical cancel=ok\nstatus=aji_zluda_smoke_passed_check_profile\n";
        return 0;
    } catch(const std::exception& e) {
        aji_img_release(&m);aji_img_destroy(&c);
        std::cerr<<"status=failed error="<<e.what()<<"\n";return 1;
    }
}

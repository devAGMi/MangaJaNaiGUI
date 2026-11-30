// Direct ABI smoke test, no dispatcher or Python.
#include "aji_image.h"
#include <cstdio>
#include <vector>
#include <stdexcept>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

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
static void save(const char* path,const std::vector<uint8_t>& data,int w,int h) {
    std::ofstream f(path,std::ios::binary);
    f<<"P6\n"<<w<<" "<<h<<"\n255\n";
    f.write(reinterpret_cast<const char*>(data.data()),data.size());
    f.close();
    if(!f) throw std::runtime_error(std::string("cannot save ")+path);
}
static bool compare(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,int w,int run) {
    uint64_t changed=0, pixels=0, gt1=0, gt4=0, gt16=0, abs_sum=0, sq_sum=0;
    int maxdiff=0;
    size_t maxidx=0;
    bool pixel_changed=false;
    for(size_t i=0;i<a.size();++i) {
        int diff=std::abs(int(a[i])-int(b[i]));
        changed+=diff!=0;
        pixel_changed|=diff!=0;
        if(i%3==2) { pixels+=pixel_changed; pixel_changed=false; }
        gt1+=diff>1; gt4+=diff>4; gt16+=diff>16;
        abs_sum+=diff; sq_sum+=diff*diff;
        if(diff>maxdiff) {maxdiff=diff; maxidx=i;}
    }
    double mae=double(abs_sum)/a.size(), mse=double(sq_sum)/a.size();
    std::cout<<"repeat_run="<<run<<" changed_channels="<<changed<<"/"<<a.size()
        <<" changed_pixels="<<pixels<<"/"<<a.size()/3
        <<" gt1="<<gt1<<" gt4="<<gt4<<" gt16="<<gt16
        <<" max_abs="<<maxdiff<<" mae="<<mae<<" rmse="<<std::sqrt(mse)<<" psnr_db=";
    if(mse==0) std::cout<<"inf"; else std::cout<<10*std::log10(255.0*255.0/mse);
    if(changed) std::cout<<" max_xy="<<(maxidx/3)%w<<","<<(maxidx/3)/w
        <<" channel="<<maxidx%3<<" values="<<int(a[maxidx])<<","<<int(b[maxidx]);
    std::cout<<std::endl;
    return changed==0;
}
int main(int argc,char** argv) {
    aji_img_ctx* c=nullptr; aji_img_model* m=nullptr;
    try {
        if(argc<2 || argc>4) throw std::runtime_error("usage: aji_zluda_smoke MODEL [TILE] [single|multi]");
        int tile=argc>=3?std::stoi(argv[2]):64;
        std::string mode=argc==4?argv[3]:"multi";
        if(mode!="single" && mode!="multi") throw std::runtime_error("mode must be single or multi");
        std::cout<<std::unitbuf;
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
        int w=info.tile_w+(mode=="multi"?33:0),h=info.tile_h+(mode=="multi"?17:0),ow=w*info.scale,oh=h*info.scale;
        std::cout<<"test_mode="<<mode<<" input="<<w<<"x"<<h<<" output="<<ow<<"x"<<oh<<"\n";
        std::vector<uint8_t> input(size_t(w)*h*3),output(size_t(ow)*oh*3),again(output.size());
        for(int y=0;y<h;++y) for(int x=0;x<w;++x) for(int k=0;k<3;++k)
            input[(size_t(y)*w+x)*3+k]=uint8_t((x*3+y*5+k*47)%256);
        aji_img_buffer in{w,h,3,w*3,input.data()},out{ow,oh,3,ow*3,output.data()};
        int rc=aji_img_upscale(m,&in,&out,progress,nullptr);
        if(rc!=0) throw std::runtime_error("first inference rc="+std::to_string(rc)+": "+aji_img_last_error(c));
        memory(c,m,"after_upscale");
        save("aji-zluda-test.ppm",output,ow,oh);
        bool identical=true;
        out.data=again.data();
        for(int run=2;run<=3;++run) {
            std::fill(again.begin(),again.end(),0);
            rc=aji_img_upscale(m,&in,&out,nullptr,nullptr);
            if(rc!=0) throw std::runtime_error("repeat inference run="+std::to_string(run)+
                " rc="+std::to_string(rc)+": "+aji_img_last_error(c));
            bool same=compare(output,again,ow,run);
            identical &= same;
            std::string path="aji-zluda-repeat-"+std::to_string(run)+".ppm";
            save(path.c_str(),again,ow,oh);
        }
        if(mode=="multi") {
            rc=aji_img_upscale(m,&in,&out,cancel,nullptr);
            if(rc!=AJI_IMG_CANCELLED) throw std::runtime_error("cancellation not propagated rc="+std::to_string(rc));
        }
        aji_img_release(&m);memory(c,nullptr,"after_release");aji_img_destroy(&c);
        std::cout<<"output="<<ow<<"x"<<oh<<" repeat="<<(identical?"identical":"different")
                 <<" cancel="<<(mode=="multi"?"ok":"not_tested")<<"\n";
        if(!identical) { std::cout<<"status=repeat_output_mismatch\n"; return 2; }
        std::cout<<"status=aji_zluda_smoke_passed_check_profile\n";
        return 0;
    } catch(const std::exception& e) {
        aji_img_release(&m);aji_img_destroy(&c);
        std::cerr<<"status=failed error="<<e.what()<<"\n";return 1;
    }
}

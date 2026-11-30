// Experimental still-image ABI backend. Build against animejanai-inference v0.33.0.
// Serial diagnostic, embedded ONNX models. Not yet wired into the dispatcher.
#include "aji_image.h"
#include "onnx_rewrite.h"
#include "core/tiling.h"
#include "core/half.h"
#include <onnxruntime_cxx_api.h>
#include <dlfcn.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int ZLUDA_BACKEND = 5; // proposed, not yet in upstream enum
std::mutex serial; // serialize all calls in this prototype
template<class F> F driver(const char* name) {
    static void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw std::runtime_error("cannot load libcuda.so.1");
    auto f = reinterpret_cast<F>(dlsym(lib,name));
    if (!f) throw std::runtime_error(std::string("missing CUDA symbol: ")+name);
    return f;
}
void check(int rc, const char* name) {
    if (rc) throw std::runtime_error(std::string(name)+": CUDA status "+std::to_string(rc));
}
struct Device { int ordinal; aji_img_device info; };
std::vector<Device> devices() {
    check(driver<int(*)(unsigned)>("cuInit")(0),"cuInit");
    int count=0;
    check(driver<int(*)(int*)>("cuDeviceGetCount")(&count),"cuDeviceGetCount");
    std::vector<Device> list;
    for(int i=0;i<count;++i) {
        int dev=0;
        check(driver<int(*)(int*,int)>("cuDeviceGet")(&dev,i),"cuDeviceGet");
        Device d{}; d.ordinal=i;
        check(driver<int(*)(char*,int,int)>("cuDeviceGetName")(d.info.name,sizeof(d.info.name),dev),"cuDeviceGetName");
        if (!std::strstr(d.info.name,"ZLUDA")) continue; // never select native NVIDIA here
        size_t bytes=0;
        check(driver<int(*)(size_t*,int)>("cuDeviceTotalMem_v2")(&bytes,dev),"cuDeviceTotalMem");
        d.info.vram_bytes=bytes;
        char pci[32]{};
        check(driver<int(*)(char*,int,int)>("cuDeviceGetPCIBusId")(pci,sizeof(pci),dev),"cuDeviceGetPCIBusId");
        unsigned domain=0,bus=0,slot=0,fn=0;
        if (std::sscanf(pci,"%x:%x:%x.%x",&domain,&bus,&slot,&fn)!=4)
            throw std::runtime_error("invalid CUDA PCI address");
        d.info.id=(1ull<<63)|(uint64_t(domain)<<32)|(uint64_t(bus)<<8)|(slot&255u);
        // ZLUDA's emulated CUDA capability is not native AMD architecture.
        d.info.sm_major=0; d.info.sm_minor=0;
        list.push_back(d);
    }
    return list;
}
void copy_error(char* out,size_t n,const char* msg) {
    if(out && n) std::snprintf(out,n,"%s",msg);
}
}

struct aji_img_ctx {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR,"aji_zluda"};
    int ordinal=0;
    std::set<aji_img_model*> models;
    std::string error;
};

struct aji_img_model : ajicore::TileModel {
    aji_img_ctx* ctx;
    Ort::Session session{nullptr};
    std::string input_name,output_name;
    ONNXTensorElementDataType input_type{},output_type{};
    int overlap=128;
    bool profiling=false;
    explicit aji_img_model(aji_img_ctx* c):ctx(c){}
    ~aji_img_model() override {
        if(profiling && session) {
            try {
                Ort::AllocatorWithDefaultOptions alloc;
                auto path=session.EndProfilingAllocated(alloc);
                std::fprintf(stderr,"[AJI-ZLUDA] profile=%s\n",path.get());
            } catch (...) {}
        }
    }
    Ort::Value infer(const float* in) {
        std::array<int64_t,4> dims{1,in_ch,tile_h,tile_w};
        size_t n=size_t(in_ch)*tile_h*tile_w;
        auto mem=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        std::vector<uint16_t> half;
        Ort::Value v{nullptr};
        if(input_type==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            half.resize(n);
            for(size_t i=0;i<n;++i) half[i]=ajicore::f32_to_f16(in[i]);
            v=Ort::Value::CreateTensor(mem,half.data(),n*2,dims.data(),4,input_type);
        } else {
            v=Ort::Value::CreateTensor(mem,const_cast<float*>(in),n*4,dims.data(),4,input_type);
        }
        const char* names[]={input_name.c_str()};
        const char* outs[]={output_name.c_str()};
        auto result=session.Run(Ort::RunOptions{nullptr},names,&v,1,outs,1);
        return std::move(result.at(0));
    }
    void decode(Ort::Value& v,float* out) {
        auto info=v.GetTensorTypeAndShapeInfo();
        if(info.GetShape()!=std::vector<int64_t>{1,out_ch,int64_t(tile_h)*scale,int64_t(tile_w)*scale}
            || info.GetElementType()!=output_type) throw std::runtime_error("output shape/type changed");
        size_t n=info.GetElementCount();
        const uint16_t* h=output_type==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16?v.GetTensorData<uint16_t>():nullptr;
        const float* f=h?nullptr:v.GetTensorData<float>();
        for(size_t i=0;i<n;++i) {
            float x=h?ajicore::f16_to_f32(h[i]):f[i];
            if(!std::isfinite(x)) throw std::runtime_error("nonfinite output");
            if(out) out[i]=x;
        }
    }
    int run_tile(const float* in,float* out,std::string* err) override {
        try { auto v=infer(in); decode(v,out); return AJI_IMG_OK; }
        catch(const std::bad_alloc&) { *err="tile allocation failed"; return AJI_IMG_ERR_NO_MEM; }
        catch(const std::exception& e) { *err=std::string("image tile: ")+e.what(); return AJI_IMG_ERR; }
    }
};
extern "C" AJI_IMG_EXPORT int aji_img_enum_devices(int backend,aji_img_device* out,int max) {
    if(backend!=ZLUDA_BACKEND || max<0) return -1;
    try { std::lock_guard<std::mutex> l(serial); auto list=devices();
        for(int i=0;out && i<max && i<int(list.size());++i) out[i]=list[i].info;
        return int(list.size());
    } catch(const std::exception& e) { std::fprintf(stderr,"[AJI-ZLUDA] %s\n",e.what()); return -1; }
}
extern "C" AJI_IMG_EXPORT aji_img_ctx* aji_img_create(const aji_img_create_params* p,char* err,size_t n) {
    try {
        std::lock_guard<std::mutex> l(serial);
        if(!p || p->api_version!=AJI_IMAGE_API_VERSION || p->backend!=ZLUDA_BACKEND)
            throw std::runtime_error("invalid API version or backend (prototype uses 5)");
        for(const auto& dev:devices()) if(!p->device_id || p->device_id==dev.info.id) {
            auto c=std::make_unique<aji_img_ctx>(); c->ordinal=dev.ordinal; return c.release();
        }
        throw std::runtime_error("ZLUDA device not found");
    } catch(const std::exception& e) { copy_error(err,n,e.what()); return nullptr; }
}
extern "C" AJI_IMG_EXPORT aji_img_model* aji_img_load(aji_img_ctx* c,const aji_img_model_params* p) {
    if(!c) return nullptr;
    std::lock_guard<std::mutex> l(serial);
    try {
        if(!p || !p->onnx_path || p->flags || p->tile_w<0 || p->tile_h<0 || p->overlap<0)
            throw std::runtime_error("invalid params; only fixed-tile synchronous load supported");
        auto m=std::make_unique<aji_img_model>(c);
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
        OrtCUDAProviderOptions cuda{};
        cuda.device_id=c->ordinal;
        cuda.cudnn_conv_algo_search=OrtCudnnConvAlgoSearchHeuristic;
        cuda.gpu_mem_limit=std::numeric_limits<size_t>::max();
        cuda.do_copy_in_default_stream=1;
        opts.AppendExecutionProvider_CUDA(cuda);
        m->profiling=std::getenv("AJI_ZLUDA_PROFILE")!=nullptr;
        if(m->profiling) opts.EnableProfiling("aji-zluda-profile");
        int rewritten=0,pools=0,norms=0,deconvs=0,matmul_norms=0,fp32_pools=0,fp32_norms=0;
        auto model_bytes=rewrite_onnx(p->onnx_path,rewritten,pools,norms,deconvs,matmul_norms,fp32_pools,fp32_norms);
        std::fprintf(stderr,"[AJI-ZLUDA] conv_bias_rewritten=%d global_average_pool_rewritten=%d reduce_l2_rewritten=%d conv_transpose_rewritten=%d reduce_l2_matmul_rewritten=%d fp16_pool_promoted=%d fp16_l2_promoted=%d\n",rewritten,pools,norms,deconvs,matmul_norms,fp32_pools,fp32_norms);
        // Opt-in diagnostic: save the exact transformed graph before ORT loads it.
        // Exclusive creation protects existing files; normal inference writes nothing.
        if(const char* dump=std::getenv("AJI_ZLUDA_DUMP_ONNX")) {
            if(!*dump) throw std::runtime_error("empty AJI_ZLUDA_DUMP_ONNX path");
            auto* f=std::fopen(dump,"wbx");
            if(!f) throw std::runtime_error("cannot create diagnostic ONNX (must be a new file)");
            const auto written=std::fwrite(model_bytes.data(),1,model_bytes.size(),f);
            const int closed=std::fclose(f);
            if(written!=model_bytes.size() || closed!=0) {
                std::remove(dump);
                throw std::runtime_error("failed to write diagnostic ONNX");
            }
            std::fprintf(stderr,"[AJI-ZLUDA] diagnostic_onnx=%s\n",dump);
        }
        m->session=Ort::Session(c->env,model_bytes.data(),model_bytes.size(),opts);
        if(m->session.GetInputCount()!=1 || m->session.GetOutputCount()!=1)
            throw std::runtime_error("expected one input and output");
        Ort::AllocatorWithDefaultOptions alloc;
        m->input_name=m->session.GetInputNameAllocated(0,alloc).get();
        m->output_name=m->session.GetOutputNameAllocated(0,alloc).get();
        auto type=m->session.GetInputTypeInfo(0);
        auto info=type.GetTensorTypeAndShapeInfo();
        auto dims=info.GetShape();
        m->input_type=info.GetElementType();
        auto supported=[](ONNXTensorElementDataType t){return t==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || t==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;};
        if(dims.size()!=4 || (dims[0]>0 && dims[0]!=1) ||
           (dims[1]!=1 && dims[1]!=3) || !supported(m->input_type))
            throw std::runtime_error("expected FP16/FP32 NCHW input, batch 1, 1 or 3 channels");
        m->in_ch=int(dims[1]);
        auto tile=[](int64_t fixed,int requested){
            int64_t v=fixed>0?fixed:(requested>0?requested:ajicore::DEFAULT_TILE);
            if(v<1 || v>1024) throw std::runtime_error("tile outside prototype range 1..1024");
            return int(v);
        };
        m->tile_h=tile(dims[2],p->tile_h); m->tile_w=tile(dims[3],p->tile_w);
        m->overlap=std::min(p->overlap?p->overlap:ajicore::DEFAULT_OVERLAP,std::min(m->tile_h,m->tile_w)/2);
        std::vector<float> zeros(size_t(m->in_ch)*m->tile_w*m->tile_h,0.0f);
        auto v=m->infer(zeros.data());
        auto out=v.GetTensorTypeAndShapeInfo();
        auto sh=out.GetShape(); m->output_type=out.GetElementType();
        if(sh.size()!=4 || sh[0]!=1 || (sh[1]!=1 && sh[1]!=3) ||
           !supported(m->output_type) || sh[2]<=0 || sh[3]<=0 ||
           sh[2]%m->tile_h || sh[3]%m->tile_w || sh[2]/m->tile_h!=sh[3]/m->tile_w ||
           sh[2]/m->tile_h>8)
            throw std::runtime_error("unsupported output shape/type/scale");
        m->out_ch=int(sh[1]); m->scale=int(sh[2]/m->tile_h);
        try { m->decode(v,nullptr); }
        catch(const std::exception& e) { throw std::runtime_error(std::string("zero-input warmup: ")+e.what()); }
        c->models.insert(m.get()); c->error.clear(); return m.release();
    } catch(const std::exception& e) { c->error=e.what(); return nullptr; }
}
extern "C" AJI_IMG_EXPORT int aji_img_model_state(aji_img_model* m) {return m?AJI_IMG_STATE_READY:AJI_IMG_STATE_FAILED;}
extern "C" AJI_IMG_EXPORT int aji_img_model_info_get(aji_img_model* m,aji_img_model_info* out) {
    if(!m || !out) return AJI_IMG_ERR_ARGS;
    *out={m->scale,m->in_ch,m->out_ch,m->tile_w,m->tile_h,m->overlap}; return AJI_IMG_OK;
}
extern "C" AJI_IMG_EXPORT int aji_img_upscale(aji_img_model* m,const aji_img_buffer* in,const aji_img_buffer* out,aji_img_progress_fn cb,void* opaque) {
    if(!m || !in || !out || in->width<1 || in->height<1 ||
       in->width>100000 || in->height>100000) return AJI_IMG_ERR_ARGS;
    std::lock_guard<std::mutex> l(serial);
    try {
        m->ctx->error.clear();
        return ajicore::upscale_tiled(*m,m->overlap,in,out,cb,opaque,&m->ctx->error);
    } catch(const std::bad_alloc&) { m->ctx->error="allocation failed"; return AJI_IMG_ERR_NO_MEM; }
      catch(const std::exception& e) { m->ctx->error=e.what(); return AJI_IMG_ERR; }
}
extern "C" AJI_IMG_EXPORT const char* aji_img_last_error(aji_img_ctx* c) {return c?c->error.c_str():"no context";}
extern "C" AJI_IMG_EXPORT void aji_img_release(aji_img_model** p) {
    if(!p || !*p) return;
    std::lock_guard<std::mutex> l(serial);
    (*p)->ctx->models.erase(*p); delete *p; *p=nullptr;
}
extern "C" AJI_IMG_EXPORT void aji_img_destroy(aji_img_ctx** p) {
    if(!p || !*p) return;
    std::lock_guard<std::mutex> l(serial);
    for(auto m:(*p)->models) delete m;
    delete *p; *p=nullptr;
}
// Do not reset a CUDA context still owned by ORT.
extern "C" AJI_IMG_EXPORT int aji_img_release_device(int,uint64_t) {return AJI_IMG_ERR;}
extern "C" AJI_IMG_EXPORT int aji_img_memory_get(aji_img_ctx* c,aji_img_model* m,aji_img_memory* out) {
    if(!c || !out || (m && m->ctx!=c)) return AJI_IMG_ERR_ARGS;
    std::lock_guard<std::mutex> l(serial);
    *out={};
    try {
        int dev=0;
        auto get=driver<int(*)(int*,int)>("cuDeviceGet");
        auto retain=driver<int(*)(void**,int)>("cuDevicePrimaryCtxRetain");
        auto release=driver<int(*)(int)>("cuDevicePrimaryCtxRelease_v2");
        auto push=driver<int(*)(void*)>("cuCtxPushCurrent_v2");
        auto pop=driver<int(*)(void**)>("cuCtxPopCurrent_v2");
        auto mem=driver<int(*)(size_t*,size_t*)>("cuMemGetInfo_v2");
        check(get(&dev,c->ordinal),"cuDeviceGet");
        void* ctx=nullptr;
        check(retain(&ctx,dev),"cuDevicePrimaryCtxRetain");
        int push_rc=push(ctx);
        size_t free_bytes=0,total_bytes=0;
        int mem_rc=0,pop_rc=0;
        if(!push_rc) {
            mem_rc=mem(&free_bytes,&total_bytes);
            void* previous=nullptr;
            pop_rc=pop(&previous);
        }
        int release_rc=release(dev);
        check(push_rc,"cuCtxPushCurrent_v2");
        check(mem_rc,"cuMemGetInfo_v2");
        check(pop_rc,"cuCtxPopCurrent_v2");
        check(release_rc,"cuDevicePrimaryCtxRelease_v2");
        if(!total_bytes || free_bytes>total_bytes)
            throw std::runtime_error("invalid device memory values");
        out->device_free=free_bytes;
        out->device_total=total_bytes;
        // ORT owns allocations; per-model weights/activations/buffers remain
        // unmeasured (zero, not estimates). Not suitable for auto tile sizing.
        c->error.clear();
        return AJI_IMG_OK;
    } catch(const std::exception& e) {
        c->error=e.what(); return AJI_IMG_ERR;
    }
}
extern "C" AJI_IMG_EXPORT int aji_img_native_probe(aji_img_ctx*,const aji_img_model_params*,aji_img_memory*) {return AJI_IMG_ERR;}

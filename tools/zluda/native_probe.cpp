// Native ORT proof of concept, not the libaji backend.
// Expects an already bias-split FP16 RGB NCHW ONNX model.
#include <onnxruntime_cxx_api.h>
#include <chrono>
#include <cstdint>
#include <string>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <array>
#include <algorithm>

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: native_probe MODEL SIZE");
        int size = std::stoi(argv[2]);
        if (size < 1 || size > 1024) throw std::runtime_error("size must be 1..1024");
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "zluda-native");
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
        options.EnableProfiling("zluda-native-profile");
        OrtCUDAProviderOptions cuda{};
        cuda.device_id = 0;
        cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
        cuda.gpu_mem_limit = std::numeric_limits<size_t>::max();
        cuda.do_copy_in_default_stream = 1;
        options.AppendExecutionProvider_CUDA(cuda);
        Ort::Session session(env, argv[1], options);
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
            throw std::runtime_error("expected one input and output");
        auto in_type = session.GetInputTypeInfo(0);
        auto in_info = in_type.GetTensorTypeAndShapeInfo();
        auto dims = in_info.GetShape();
        std::array<int64_t,4> shape{1,3,size,size};
        if (in_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 || dims.size() != 4)
            throw std::runtime_error("expected FP16 NCHW input");
        for (size_t i=0;i<4;++i)
            if (dims[i]>0 && dims[i]!=shape[i]) throw std::runtime_error("incompatible fixed input shape");
        Ort::AllocatorWithDefaultOptions alloc;
        auto in_name = session.GetInputNameAllocated(0, alloc);
        auto out_name = session.GetOutputNameAllocated(0, alloc);
        const char* inputs[] = {in_name.get()};
        const char* outputs[] = {out_name.get()};
        // Deterministic FP16 samples in [0.5, 1).
        std::vector<uint16_t> data(size_t(3)*size*size);
        for (size_t i=0;i<data.size();++i) data[i] = uint16_t(0x3800 + i%1024);
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto input = Ort::Value::CreateTensor(memory, data.data(), data.size()*sizeof(uint16_t),
                                               shape.data(), shape.size(), ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
        std::vector<uint16_t> first;
        for(int run=1;run<=2;++run) {
            auto start = std::chrono::steady_clock::now();
            auto result = session.Run(Ort::RunOptions{nullptr},inputs,&input,1,outputs,1);
            auto info = result.at(0).GetTensorTypeAndShapeInfo();
            auto out = info.GetShape();
            if (out != std::vector<int64_t>{1,3,2LL*size,2LL*size} ||
                info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16)
                throw std::runtime_error("unexpected output (expected RGB FP16 2x)");
            auto n = info.GetElementCount();
            auto* bits = result[0].GetTensorData<uint16_t>();
            for(size_t i=0;i<n;++i)
                if ((bits[i]&0x7c00)==0x7c00) throw std::runtime_error("nonfinite FP16 output");
            if(run==1) first.assign(bits,bits+n);
            else if(!std::equal(first.begin(),first.end(),bits))
                throw std::runtime_error("repeated inference differs");
            std::cout << "run=" << run << " seconds=" << std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()
                      << " output=" << out[2] << "x" << out[3] << std::endl;
        }
        auto profile = session.EndProfilingAllocated(alloc);
        std::cout << "profile=" << profile.get() << "\nstatus=native_inference_completed_check_profile\n";
        return 0;
    } catch(const std::exception& e) { std::cerr << "status=failed error=" << e.what() << "\n"; return 1; }
}

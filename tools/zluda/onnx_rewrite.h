#pragma once
#include <string>
std::string rewrite_onnx(const char* path, int& rewritten, int& pools, int& norms, int& deconvs, int& matmul_norms, int& fp32_pools, int& fp32_norms);

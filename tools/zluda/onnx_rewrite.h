#pragma once
#include <string>
std::string rewrite_onnx(const char* path, int& rewritten, int& pools, int& norms, int& deconvs);

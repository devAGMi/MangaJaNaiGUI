#include "onnx_rewrite.h"
#include "onnx.pb.h"
#include <fstream>
#include <set>
#include <map>
#include <stdexcept>
#include <cstdint>
#include <utility>

namespace {
void require(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
void embedded(const onnx::TensorProto& t) {
    require(t.external_data_size()==0 && t.data_location()!=onnx::TensorProto::EXTERNAL,
            "external tensor data is not supported by the in-memory rewrite");
}
}
std::string rewrite_conv_bias(const char* path,int& rewritten) {
    rewritten=0;
    std::ifstream file(path,std::ios::binary);
    require(bool(file),"cannot open ONNX model");
    onnx::ModelProto model;
    require(model.ParseFromIstream(&file) && model.has_graph(),"invalid ONNX model protobuf");
    require(model.functions_size()==0 && model.training_info_size()==0,
            "local functions and training graphs not supported");
    bool modern=false;
    for(const auto& opset:model.opset_import())
        if(opset.domain().empty() || opset.domain()=="ai.onnx") modern=opset.version()>=7;
    require(modern,"ONNX opset 7 or later required for broadcast Add");
    auto* g=model.mutable_graph();
    require(g->sparse_initializer_size()==0,"sparse initializers not supported");
    std::set<std::string> used,inputs;
    std::map<std::string,int> init;
    for(const auto& x:g->input()) { used.insert(x.name()); inputs.insert(x.name()); }
    for(const auto& x:g->output()) used.insert(x.name());
    for(const auto& x:g->value_info()) used.insert(x.name());
    for(int i=0;i<g->initializer_size();++i) {
        const auto& x=g->initializer(i);
        embedded(x);
        require(init.emplace(x.name(),i).second,"duplicate initializer");
        used.insert(x.name());
    }
    for(const auto& n:g->node()) {
        for(const auto& x:n.input()) used.insert(x);
        for(const auto& x:n.output()) used.insert(x);
        used.insert(n.name());
        for(const auto& a:n.attribute()) {
            require(!a.has_g() && a.graphs_size()==0 && !a.has_sparse_tensor() &&
                    a.sparse_tensors_size()==0,"nested graphs or sparse tensor attributes not supported");
            if(a.has_t()) embedded(a.t());
            for(const auto& t:a.tensors()) embedded(t);
        }
    }
    auto fresh=[&](const std::string& base) {
        std::string name=base;
        for(int i=1;!used.insert(name).second;++i) name=base+"_"+std::to_string(i);
        return name;
    };
    google::protobuf::RepeatedPtrField<onnx::NodeProto> old;
    old.Swap(g->mutable_node());
    for(const auto& n:old) {
        if(n.op_type()!="Conv" || (!n.domain().empty() && n.domain()!="ai.onnx") ||
           n.input_size()<3 || n.input(2).empty()) {
            g->add_node()->CopyFrom(n);
            continue;
        }
        require(n.input_size()==3 && n.output_size()==1 && !n.output(0).empty(),
                "unsupported Conv arity");
        auto w=init.find(n.input(1)), b=init.find(n.input(2));
        require(w!=init.end() && b!=init.end() && !inputs.count(n.input(2)),
                "Conv requires constant weight and non-overridable bias");
        const auto& weight=g->initializer(w->second);
        const auto& bias=g->initializer(b->second);
        require(weight.dims_size()==4 && bias.dims_size()==1 &&
                bias.dims(0)>0 && bias.dims(0)==weight.dims(0) &&
                bias.data_type()==weight.data_type() &&
                (bias.data_type()==onnx::TensorProto::FLOAT || bias.data_type()==onnx::TensorProto::FLOAT16)
                && !bias.has_segment(),"unsupported Conv weight/bias shape or dtype");
        std::string intermediate=fresh(n.output(0)+"_zluda_conv");
        std::string bias_name=fresh(n.input(2)+"_zluda_nchw");
        onnx::TensorProto broadcast=bias;
        const int64_t channels=bias.dims(0);
        broadcast.set_name(bias_name);
        broadcast.clear_dims();
        for(int64_t dim:{int64_t(1),channels,int64_t(1),int64_t(1)}) broadcast.add_dims(dim);
        g->add_initializer()->Swap(&broadcast);
        auto* conv=g->add_node(); conv->CopyFrom(n);
        conv->mutable_input()->RemoveLast(); conv->set_output(0,intermediate);
        auto* add=g->add_node();
        add->set_op_type("Add"); add->set_name(fresh(intermediate+"_add"));
        add->add_input(intermediate); add->add_input(bias_name); add->add_output(n.output(0));
        ++rewritten;
    }
    std::string data;
    require(model.SerializeToString(&data),"cannot serialize ONNX model");
    return data;
}

#include "onnx_rewrite.h"
#include "onnx.pb.h"
#include <fstream>
#include <set>
#include <map>
#include <stdexcept>
#include <cstdint>
#include <utility>
#include <functional>
#include <initializer_list>
#include <limits>
#include <vector>
#include <cstring>

namespace {
void require(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
void embedded(const onnx::TensorProto& t) {
    require(t.external_data_size()==0 && t.data_location()!=onnx::TensorProto::EXTERNAL,
            "external tensor data is not supported by the in-memory rewrite");
}
}
std::string rewrite_onnx(const char* path,int& rewritten,int& pools,int& norms,int& deconvs,int& matmul_norms,int& fp32_pools,int& fp32_norms) {
    rewritten=0;
    pools=0;
    norms=0;
    deconvs=0;
    matmul_norms=0;
    fp32_pools=0;
    fp32_norms=0;
    std::ifstream file(path,std::ios::binary);
    require(bool(file),"cannot open ONNX model");
    onnx::ModelProto model;
    require(model.ParseFromIstream(&file) && model.has_graph(),"invalid ONNX model protobuf");
    require(model.functions_size()==0 && model.training_info_size()==0,
            "local functions and training graphs not supported");
    int64_t opset_version=0;
    for(const auto& opset:model.opset_import())
        if(opset.domain().empty() || opset.domain()=="ai.onnx") opset_version=opset.version();
    require(opset_version>=7,"ONNX opset 7 or later required for broadcast Add");
    auto* g=model.mutable_graph();
    require(g->sparse_initializer_size()==0,"sparse initializers not supported");
    std::set<std::string> used,inputs;
    std::map<std::string,int> init, ranks, producers, types;
    bool fp32_only=true, has_fp32_weights=false;
    auto observe_dtype=[&](int type) {
        // Reject non-FP32 floating types, including FLOAT8/BFLOAT16.
        // Non-float shape/index/bool types may coexist with FP32 activations.
        switch(type) {
        case onnx::TensorProto::FLOAT:
        case onnx::TensorProto::INT8: case onnx::TensorProto::UINT8:
        case onnx::TensorProto::INT16: case onnx::TensorProto::UINT16:
        case onnx::TensorProto::INT32: case onnx::TensorProto::UINT32:
        case onnx::TensorProto::INT64: case onnx::TensorProto::UINT64:
        case onnx::TensorProto::BOOL: case onnx::TensorProto::STRING:
            break;
        default: fp32_only=false; break;
        }
    };
    auto record_rank=[&](const onnx::ValueInfoProto& x) {
        used.insert(x.name());
        if(x.has_type() && x.type().has_tensor_type()) {
            int type=x.type().tensor_type().elem_type();
            if(type!=onnx::TensorProto::UNDEFINED) {
                types[x.name()]=type;
                observe_dtype(type);
            }
        }
        if(x.has_type() && x.type().has_tensor_type() && x.type().tensor_type().has_shape()) {
            int rank=x.type().tensor_type().shape().dim_size();
            auto v=ranks.emplace(x.name(),rank);
            require(v.second || v.first->second==rank,"conflicting ONNX ranks");
        }
    };
    for(const auto& x:g->input()) { record_rank(x); inputs.insert(x.name()); }
    for(const auto& x:g->output()) record_rank(x);
    for(const auto& x:g->value_info()) record_rank(x);
    for(int i=0;i<g->initializer_size();++i) {
        const auto& x=g->initializer(i);
        embedded(x);
        observe_dtype(x.data_type());
        has_fp32_weights |= x.data_type()==onnx::TensorProto::FLOAT;
        types[x.name()]=x.data_type();
        require(init.emplace(x.name(),i).second,"duplicate initializer");
        used.insert(x.name());
        auto r=ranks.emplace(x.name(),x.dims_size());
        require(r.second || r.first->second==x.dims_size(),"conflicting initializer rank");
    }
    for(int i=0;i<g->node_size();++i) {
        const auto& n=g->node(i);
        for(const auto& x:n.input()) used.insert(x);
        for(const auto& x:n.output()) {
            used.insert(x);
            if(!x.empty()) require(producers.emplace(x,i).second,"duplicate node output");
        }
        used.insert(n.name());
        for(const auto& a:n.attribute()) {
            require(!a.has_g() && a.graphs_size()==0 && !a.has_sparse_tensor() &&
                    a.sparse_tensors_size()==0,"nested graphs or sparse tensor attributes not supported");
            if(a.has_t()) { embedded(a.t()); observe_dtype(a.t().data_type()); }
            for(const auto& t:a.tensors()) { embedded(t); observe_dtype(t.data_type()); }
            if((n.op_type()=="Cast" && a.name()=="to") || a.name()=="dtype")
                if(a.type()==onnx::AttributeProto::INT) observe_dtype(static_cast<int>(a.i()));
        }
    }
    auto fresh=[&](const std::string& base) {
        std::string name=base;
        for(int i=1;!used.insert(name).second;++i) name=base+"_"+std::to_string(i);
        return name;
    };
    google::protobuf::RepeatedPtrField<onnx::NodeProto> old;
    old.Swap(g->mutable_node());
    // Resolve ranks only from explicit metadata, initializer dimensions or
    // operations with known rank semantics. Never assume an unknown tensor is NCHW.
    const std::set<std::string> unary={"Identity","Cast","Relu","LeakyRelu","Sigmoid",
        "Tanh","Gelu","Erf","Exp","Log","Sqrt","Abs","Neg","Clip","Softmax","Transpose",
        "BatchNormalization","InstanceNormalization","GlobalAveragePool"};
    std::function<int(const std::string&,int)> rank_of;
    rank_of=[&](const std::string& name,int depth)->int {
        auto known=ranks.find(name);
        if(known!=ranks.end()) return known->second;
        auto pr=producers.find(name);
        if(depth>64 || pr==producers.end()) return -1;
        const auto& n=old.Get(pr->second);
        if(!n.domain().empty() && n.domain()!="ai.onnx") return -1;
        int rank=-1;
        if(n.op_type()=="Conv" && n.input_size()>=2 && init.count(n.input(1)))
            rank=g->initializer(init.at(n.input(1))).dims_size();
        else if(n.op_type()=="Transpose" && n.input_size()==1) {
            for(const auto& a:n.attribute())
                if(a.name()=="perm" && a.type()==onnx::AttributeProto::INTS) rank=a.ints_size();
            if(rank<0) rank=rank_of(n.input(0),depth+1);
        } else if(unary.count(n.op_type()) && n.input_size()>=1)
            rank=rank_of(n.input(0),depth+1);
        else if((n.op_type()=="Add" || n.op_type()=="Mul" || n.op_type()=="Sub" || n.op_type()=="Div") && n.input_size()==2) {
            int x=rank_of(n.input(0),depth+1), y=rank_of(n.input(1),depth+1);
            if(x>=0 && y>=0) rank=x>y?x:y;
        }
        if(rank>=0) ranks.emplace(name,rank);
        return rank;
    };
    // Resolve element types through standard ONNX operators whose data
    // output has the same type as the first data input. Never infer FP16
    // merely from the model name or input dtype in a mixed graph.
    const std::set<std::string> same_dtype={
        "Identity","Reshape","Transpose","Flatten","Squeeze","Unsqueeze",
        "Slice","Split","Gather","GatherElements","GatherND","Expand","Tile",
        "Pad","Concat","Add","Sub","Mul","Div","MatMul","Gemm","Conv",
        "ConvTranspose","Relu","LeakyRelu","Sigmoid","Tanh","Gelu","Erf",
        "Exp","Log","Sqrt","Abs","Neg","Clip","Softmax","ReduceMean",
        "ReduceSum","ReduceL2","GlobalAveragePool","DepthToSpace","SpaceToDepth"};
    std::function<int(const std::string&,int)> dtype_of;
    dtype_of=[&](const std::string& name,int depth)->int {
        auto known=types.find(name);
        if(known!=types.end()) return known->second;
        if(depth>=128) return 0;
        auto pr=producers.find(name);
        if(pr==producers.end()) return 0;
        const auto& n=old.Get(pr->second);
        if(!n.domain().empty() && n.domain()!="ai.onnx") return 0;
        int t=0;
        if(n.op_type()=="Cast") {
            for(const auto& a:n.attribute())
                if(a.name()=="to" && a.type()==onnx::AttributeProto::INT)
                    t=static_cast<int>(a.i());
        } else if(n.op_type()=="Constant") {
            for(const auto& a:n.attribute())
                if(a.name()=="value" && a.has_t()) t=a.t().data_type();
        } else if(n.input_size()>=1 && (same_dtype.count(n.op_type()) ||
                  (n.op_type()=="LayerNormalization" && n.output_size()>=1 && name==n.output(0)))) {
            t=dtype_of(n.input(0),depth+1);
            // These operands have the same type under the standard schema.
            // Also resolve from weights/other operand when the first is unknown.
            if(!t && n.input_size()>=2 &&
                (n.op_type()=="Conv" || n.op_type()=="ConvTranspose" ||
                 n.op_type()=="MatMul" || n.op_type()=="Gemm" ||
                 n.op_type()=="Add" || n.op_type()=="Sub" ||
                 n.op_type()=="Mul" || n.op_type()=="Div"))
                t=dtype_of(n.input(1),depth+1);
        }
        if(t) types.emplace(name,t);
        return t;
    };
    // Read one explicitly constant INT64 axis without guessing its encoding.
    auto single_axis=[&](const std::string& name,int64_t& value) {
        if(name.empty() || inputs.count(name)) return false;
        const onnx::TensorProto* t=nullptr;
        auto it=init.find(name);
        if(it!=init.end()) t=&g->initializer(it->second);
        else {
            auto pr=producers.find(name);
            if(pr!=producers.end()) {
                const auto& n=old.Get(pr->second);
                if(n.op_type()=="Constant" && (n.domain().empty() || n.domain()=="ai.onnx"))
                    for(const auto& a:n.attribute()) {
                        if(a.name()=="value" && a.has_t()) t=&a.t();
                        if(a.name()=="value_ints" && a.ints_size()==1) { value=a.ints(0); return true; }
                    }
            }
        }
        if(!t || t->data_type()!=onnx::TensorProto::INT64 || t->dims_size()!=1 ||
           t->dims(0)!=1 || t->has_segment()) return false;
        if(t->has_raw_data()) {
            if(t->raw_data().size()!=8) return false;
            uint64_t bits=0;
            for(int i=0;i<8;++i) bits|=static_cast<uint64_t>(static_cast<unsigned char>(t->raw_data()[i]))<<(8*i);
            std::memcpy(&value,&bits,8);
            return true;
        }
        if(t->int64_data_size()!=1) return false;
        value=t->int64_data(0);
        return true;
    };
    for(const auto& n:old) {
        if(n.op_type()=="ConvTranspose" && (n.domain().empty() || n.domain()=="ai.onnx")) {
            require(opset_version>=11 && n.input_size()>=2 && n.input_size()<=3 &&
                    n.output_size()==1 && !n.output(0).empty(),
                    "unsupported ConvTranspose arity/opset");
            require(init.count(n.input(1)) && !inputs.count(n.input(1)),
                    "ConvTranspose requires constant non-overridable weights");
            // Copy before adding initializers; protobuf repeated storage may move.
            const auto w=g->initializer(init.at(n.input(1)));
            require(w.dims_size()==4 && !w.has_segment() &&
                    (w.data_type()==onnx::TensorProto::FLOAT16 || w.data_type()==onnx::TensorProto::FLOAT),
                    "unsupported ConvTranspose weights");
            int64_t ci=w.dims(0),co=w.dims(1),k=w.dims(2);
            require(ci>0 && co>0 && ci<=4096 && co<=4096 && k>=2 && k<=8 && w.dims(3)==k,
                    "unsupported ConvTranspose dimensions");
            std::vector<int64_t> stride{1,1},pad{0,0,0,0},dil{1,1},outpad{0,0},kernel{k,k};
            int64_t group=1;
            std::string auto_pad="NOTSET";
            for(const auto& at:n.attribute()) {
                const auto& key=at.name();
                if(key=="group" && at.type()==onnx::AttributeProto::INT) group=at.i();
                else if(key=="auto_pad" && at.type()==onnx::AttributeProto::STRING) auto_pad=at.s();
                else if(at.type()==onnx::AttributeProto::INTS) {
                    std::vector<int64_t> v(at.ints().begin(),at.ints().end());
                    if(key=="strides") stride=v;
                    else if(key=="pads") pad=v;
                    else if(key=="dilations") dil=v;
                    else if(key=="output_padding") outpad=v;
                    else if(key=="kernel_shape") kernel=v;
                    else throw std::runtime_error("unsupported ConvTranspose attribute: "+key);
                } else throw std::runtime_error("unsupported ConvTranspose attribute: "+key);
            }
            require(group==1 && dil==std::vector<int64_t>{1,1} &&
                    outpad==std::vector<int64_t>{0,0} && kernel==std::vector<int64_t>{k,k},
                    "unsupported ConvTranspose group/dilation/output shape");
            bool overlap=k==4 && stride==std::vector<int64_t>{2,2} &&
                    pad==std::vector<int64_t>{1,1,1,1} && auto_pad=="NOTSET";
            bool nonoverlap=stride==std::vector<int64_t>{k,k} &&
                    pad==std::vector<int64_t>{0,0,0,0} && (auto_pad=="NOTSET" || auto_pad=="VALID");
            require(overlap || nonoverlap,"unsupported ConvTranspose overlap/padding");
            const int64_t block=overlap?2:k, q=overlap?3:1;
            const size_t elem=w.data_type()==onnx::TensorProto::FLOAT16?2:4;
            const size_t count=static_cast<size_t>(ci*co*k*k);
            const size_t dst_count=static_cast<size_t>(ci*co*block*block*q*q);
            require(dst_count<=134217728,"ConvTranspose expanded weights exceed limit");
            std::string raw;
            if(w.has_raw_data()) {
                require(w.raw_data().size()==count*elem,"invalid ConvTranspose raw weights");
                raw=w.raw_data();
            } else {
                raw.resize(count*elem);
                if(elem==2) {
                    require(static_cast<size_t>(w.int32_data_size())==count,"invalid FP16 typed weights");
                    for(size_t i=0;i<count;++i) {
                        uint32_t v=static_cast<uint32_t>(w.int32_data(static_cast<int>(i)));
                        require(v<=65535,"invalid FP16 weight bits");
                        raw[2*i]=static_cast<char>(v&255); raw[2*i+1]=static_cast<char>((v>>8)&255);
                    }
                } else {
                    require(static_cast<size_t>(w.float_data_size())==count,"invalid FP32 typed weights");
                    for(size_t i=0;i<count;++i) {
                        float f=w.float_data(static_cast<int>(i)); uint32_t v=0;
                        std::memcpy(&v,&f,4);
                        for(int j=0;j<4;++j) raw[4*i+j]=static_cast<char>((v>>(8*j))&255);
                    }
                }
            }
            std::string dst(dst_count*elem,'\0');
            for(int64_t o=0;o<co;++o) for(int64_t r=0;r<block;++r)
                for(int64_t s=0;s<block;++s) for(int64_t i=0;i<ci;++i)
                    for(int64_t j=0;j<q;++j) for(int64_t l=0;l<q;++l) {
                        int64_t u=overlap?r+1-2*(j-1):r, v=overlap?s+1-2*(l-1):s;
                        if(u<0 || u>=k || v<0 || v>=k) continue;
                        size_t src=static_cast<size_t>(((i*co+o)*k+u)*k+v);
                        size_t di=static_cast<size_t>(((((o*block+r)*block+s)*ci+i)*q+j)*q+l);
                        std::memcpy(&dst[di*elem],raw.data()+src*elem,elem);
                    }
            const auto base=n.output(0)+"_zluda_subpixel";
            const auto wn=fresh(base+"_weight"), expanded=fresh(base+"_expanded");
            auto* wt=g->add_initializer();
            wt->set_name(wn); wt->set_data_type(w.data_type());
            for(int64_t z:{co*block*block,ci,q,q}) wt->add_dims(z);
            wt->set_raw_data(std::move(dst));
            auto node=[&](const char* op,std::initializer_list<std::string> ins,const std::string& out) {
                auto* x=g->add_node(); x->set_op_type(op); x->set_name(fresh(out+"_node"));
                for(const auto& z:ins) x->add_input(z);
                x->add_output(out); return x;
            };
            auto ints=[](onnx::NodeProto* x,const char* name,std::initializer_list<int64_t> v) {
                auto* at=x->add_attribute(); at->set_name(name); at->set_type(onnx::AttributeProto::INTS);
                for(auto z:v) at->add_ints(z);
            };
            auto* conv=node("Conv",{n.input(0),wn},expanded);
            ints(conv,"kernel_shape",{q,q});
            if(overlap) ints(conv,"pads",{1,1,1,1});
            bool has_bias=n.input_size()==3 && !n.input(2).empty();
            const auto shuffled=has_bias?fresh(base+"_shuffled"):n.output(0);
            auto* shuffle=node("DepthToSpace",{expanded},shuffled);
            auto* bs=shuffle->add_attribute(); bs->set_name("blocksize"); bs->set_type(onnx::AttributeProto::INT); bs->set_i(block);
            auto* mode=shuffle->add_attribute(); mode->set_name("mode"); mode->set_type(onnx::AttributeProto::STRING); mode->set_s("CRD");
            if(has_bias) {
                require(init.count(n.input(2)) && !inputs.count(n.input(2)),"ConvTranspose bias must be constant");
                auto bias=g->initializer(init.at(n.input(2)));
                require(bias.dims_size()==1 && bias.dims(0)==co && bias.data_type()==w.data_type() &&
                        !bias.has_segment(),"unsupported ConvTranspose bias");
                auto bn=fresh(base+"_bias"); bias.set_name(bn); bias.clear_dims();
                for(int64_t z:{int64_t(1),co,int64_t(1),int64_t(1)}) bias.add_dims(z);
                g->add_initializer()->Swap(&bias);
                node("Add",{shuffled,bn},n.output(0));
            }
            ++deconvs;
            continue;
        }
        if(n.op_type()=="ReduceL2" && (n.domain().empty() || n.domain()=="ai.onnx")) {
            // Match the ONNX mathematical definition. Keep original axes and
            // keepdims/noop semantics; ReduceSum switched to input axes at 13,
            // whereas ReduceL2 switched at 18.
            require(n.input_size()>=1 && n.input_size()<=(opset_version>=18?2:1)
                    && n.output_size()==1 && !n.input(0).empty() && !n.output(0).empty(),
                    "unsupported ReduceL2 arity");
            const onnx::AttributeProto* axes=nullptr;
            for(const auto& attr:n.attribute()) {
                if(attr.name()=="axes" && opset_version<18) {
                    require(!axes && attr.type()==onnx::AttributeProto::INTS,"invalid ReduceL2 axes");
                    axes=&attr;
                } else {
                    require((attr.name()=="keepdims" ||
                            (opset_version>=18 && attr.name()=="noop_with_empty_axes"))
                            && attr.type()==onnx::AttributeProto::INT,
                            "unsupported ReduceL2 attribute");
                }
            }
            // FP16 ReduceSum showed nonfinite and varying results even for
            // identical finite inputs. Promote the entire norm calculation,
            // not just its accumulator; cast back only after sqrt.
            int dtype=dtype_of(n.input(0),0), odtype=dtype_of(n.output(0),0);
            require(!dtype || !odtype || dtype==odtype,"conflicting ReduceL2 element types");
            if(!dtype) dtype=odtype;
            const bool promote=dtype==onnx::TensorProto::FLOAT16;
            const bool fp32_norm=dtype==onnx::TensorProto::FLOAT ||
                (!dtype && fp32_only && has_fp32_weights);
            int64_t axis=0,keep=1;
            for(const auto& a:n.attribute()) if(a.name()=="keepdims") keep=a.i();
            require(keep==0 || keep==1,"invalid ReduceL2 keepdims");
            bool explicit_axis=false;
            if(opset_version>=18 && n.input_size()==2) explicit_axis=single_axis(n.input(1),axis);
            else if(axes && axes->ints_size()==1) { axis=axes->ints(0); explicit_axis=true; }
            if(!dtype && !fp32_only)
                throw std::runtime_error("cannot establish ReduceL2 dtype: "+n.name());
            if(promote && (opset_version<11 || !explicit_axis))
                throw std::runtime_error("FP16 ReduceL2 requires opset >=11 and one explicit axis: "+n.name());
            if(opset_version>=11 && ((fp32_only && fp32_norm) || promote) && explicit_axis) {
                int rank=rank_of(n.input(0),0);
                auto orank=ranks.find(n.output(0));
                if(rank<0 && orank!=ranks.end()) rank=orank->second+static_cast<int>(1-keep);
                require(rank<0 || (rank>0 && axis>=-rank && axis<rank),"invalid ReduceL2 axis");
                std::vector<int64_t> perm,inv;
                const bool dynamic_rank=rank<0 && axis!=-1;
                if(!dynamic_rank && axis!=-1 && axis!=rank-1) {
                    int64_t ax=axis<0?axis+rank:axis;
                    if(ax!=rank-1) {
                        for(int i=0;i<rank;++i) if(i!=ax) perm.push_back(i);
                        perm.push_back(ax);
                        inv.resize(rank);
                        for(int i=0;i<rank;++i) inv[perm[i]]=i;
                    }
                }
                const auto base=n.output(0)+"_zluda_matmul_l2";
                auto constant=[&](const std::string& suffix,std::initializer_list<int64_t> vals) {
                    auto name=fresh(base+suffix);
                    auto* t=g->add_initializer(); t->set_name(name); t->set_data_type(onnx::TensorProto::INT64);
                    t->add_dims(static_cast<int64_t>(vals.size()));
                    for(auto v:vals) t->add_int64_data(v);
                    return name;
                };
                auto node=[&](const char* op,std::initializer_list<std::string> ins,const std::string& out) {
                    auto* x=g->add_node(); x->set_op_type(op); x->set_name(fresh(out+"_node"));
                    for(const auto& z:ins) x->add_input(z);
                    x->add_output(out); return x;
                };
                auto attr_int=[](onnx::NodeProto* x,const char* key,int64_t v) {
                    auto* a=x->add_attribute(); a->set_name(key); a->set_type(onnx::AttributeProto::INT); a->set_i(v);
                };
                auto attr_ints=[](onnx::NodeProto* x,const char* key,const std::vector<int64_t>& vals) {
                    auto* a=x->add_attribute(); a->set_name(key); a->set_type(onnx::AttributeProto::INTS);
                    for(auto v:vals) a->add_ints(v);
                };
                auto norm_input=n.input(0), norm_output=n.output(0);
                if(promote) {
                    norm_input=fresh(base+"_fp32_in");
                    norm_output=fresh(base+"_fp32_out");
                    attr_int(node("Cast",{n.input(0)},norm_input),"to",onnx::TensorProto::FLOAT);
                }
                auto finish_norm=[&]() {
                    if(promote) {
                        attr_int(node("Cast",{norm_output},n.output(0)),"to",onnx::TensorProto::FLOAT16);
                        ++fp32_norms;
                    }
                    ++norms;
                    ++matmul_norms;
                };
                if(dynamic_rank) {
                    // Rank-independent reduction of one explicit axis:
                    // [prefix..., K, suffix...] -> [P,K,S] -> [P,S,K].
                    // MatMul with [K,1] sums over K; reshape restores the
                    // original dimension order, including keepdims semantics.
                    // Products operate only on small INT64 shape vectors.
                    const auto shape=fresh(base+"_shape"),count=fresh(base+"_count");
                    const auto index=constant("_index",{axis}),zero=constant("_zero",{0}),
                        one_dim=constant("_one_dim",{1}),
                        end=constant("_end",{std::numeric_limits<int64_t>::max()});
                    node("Shape",{norm_input},shape);
                    // Gather with the original index also validates its range.
                    attr_int(node("Gather",{shape,index},count),"axis",0);
                    auto ax=index;
                    if(axis<0) {
                        const auto rank_shape=fresh(base+"_rank");
                        ax=fresh(base+"_axis");
                        node("Shape",{shape},rank_shape);
                        node("Add",{rank_shape,index},ax);
                    }
                    const auto next=fresh(base+"_axis_next"),
                        prefix=fresh(base+"_prefix"),suffix=fresh(base+"_suffix");
                    node("Add",{ax,one_dim},next);
                    node("Slice",{shape,zero,ax,zero},prefix);
                    node("Slice",{shape,next,end,zero},suffix);
                    auto product=[&](const std::string& part,const char* label) {
                        const auto padded=fresh(base+label+"_padded"),out=fresh(base+label);
                        // Append one so an empty prefix/suffix has product 1.
                        attr_int(node("Concat",{part,one_dim},padded),"axis",0);
                        attr_int(node("ReduceProd",{padded},out),"keepdims",1);
                        return out;
                    };
                    const auto p=product(prefix,"_p"),s=product(suffix,"_s");
                    const auto packed_shape=fresh(base+"_packed_shape"),
                        packed=fresh(base+"_packed"),z=fresh(base+"_transposed"),
                        sq=fresh(base+"_square"),dims=fresh(base+"_dims"),
                        ones=fresh(base+"_ones"),total=fresh(base+"_sum"),
                        root=fresh(base+"_root"),target=fresh(base+"_target");
                    attr_int(node("Concat",{p,count,s},packed_shape),"axis",0);
                    node("Reshape",{norm_input,packed_shape},packed);
                    attr_ints(node("Transpose",{packed},z),"perm",{0,2,1});
                    node("Mul",{z,z},sq);
                    attr_int(node("Concat",{count,one_dim},dims),"axis",0);
                    auto* cos=node("ConstantOfShape",{dims},ones);
                    auto* val=cos->add_attribute();
                    val->set_name("value"); val->set_type(onnx::AttributeProto::TENSOR);
                    auto* one=val->mutable_t(); one->set_data_type(onnx::TensorProto::FLOAT);
                    one->add_dims(1); one->add_float_data(1.0f);
                    node("MatMul",{sq,ones},total);
                    node("Sqrt",{total},root);
                    if(keep) attr_int(node("Concat",{prefix,one_dim,suffix},target),"axis",0);
                    else attr_int(node("Concat",{prefix,suffix},target),"axis",0);
                    node("Reshape",{root,target},norm_output);
                    finish_norm();
                    continue;
                }
                auto z=norm_input;
                if(!perm.empty()) {
                    z=fresh(base+"_transposed");
                    attr_ints(node("Transpose",{norm_input},z),"perm",perm);
                }
                const auto sq=fresh(base+"_square"),shape=fresh(base+"_shape"),
                    count=fresh(base+"_count"),dims=fresh(base+"_dims"),
                    ones=fresh(base+"_ones"),total=fresh(base+"_sum");
                const auto idx=constant("_index",{-1}),one_dim=constant("_one_dim",{1});
                node("Mul",{z,z},sq);
                node("Shape",{z},shape);
                attr_int(node("Gather",{shape,idx},count),"axis",0);
                attr_int(node("Concat",{count,one_dim},dims),"axis",0);
                auto* cos=node("ConstantOfShape",{dims},ones);
                auto* val=cos->add_attribute(); val->set_name("value"); val->set_type(onnx::AttributeProto::TENSOR);
                auto* one=val->mutable_t(); one->set_data_type(onnx::TensorProto::FLOAT);
                one->add_dims(1); one->add_float_data(1.0f);
                node("MatMul",{sq,ones},total);
                const auto root=(!keep || !perm.empty())?fresh(base+"_root"):norm_output;
                node("Sqrt",{total},root);
                if(!keep) {
                    if(opset_version>=13) node("Squeeze",{root,constant("_squeeze_axes",{-1})},norm_output);
                    else attr_ints(node("Squeeze",{root},norm_output),"axes",{-1});
                } else if(!perm.empty()) attr_ints(node("Transpose",{root},norm_output),"perm",inv);
                finish_norm();
                continue;
            }
            const auto square=fresh(n.output(0)+"_zluda_square");
            const auto summed=fresh(n.output(0)+"_zluda_sum");
            auto* mul=g->add_node();
            mul->set_op_type("Mul"); mul->set_name(fresh(square+"_node"));
            mul->add_input(n.input(0)); mul->add_input(n.input(0)); mul->add_output(square);
            auto* sum=g->add_node();
            sum->CopyFrom(n); sum->set_op_type("ReduceSum");
            sum->set_name(fresh(summed+"_node")); sum->set_input(0,square); sum->set_output(0,summed);
            if(opset_version>=13 && opset_version<18 && axes) {
                sum->clear_attribute();
                for(const auto& attr:n.attribute())
                    if(attr.name()!="axes") sum->add_attribute()->CopyFrom(attr);
                if(axes->ints_size()>0) {
                    auto axes_name=fresh(n.output(0)+"_zluda_l2_axes");
                    auto* t=g->add_initializer();
                    t->set_name(axes_name); t->set_data_type(onnx::TensorProto::INT64);
                    t->add_dims(axes->ints_size());
                    for(auto v:axes->ints()) t->add_int64_data(v);
                    sum->add_input(axes_name);
                }
            }
            auto* root=g->add_node();
            root->set_op_type("Sqrt"); root->set_name(fresh(n.output(0)+"_zluda_sqrt"));
            root->add_input(summed); root->add_output(n.output(0));
            ++norms;
            continue;
        }
        if(n.op_type()=="GlobalAveragePool" && (n.domain().empty() || n.domain()=="ai.onnx")) {
            require(n.input_size()==1 && n.output_size()==1 && n.attribute_size()==0,
                    "unsupported GlobalAveragePool schema");
            // Pooling preserves the element type. Use explicit metadata or
            // a same-type adjacent Conv (whose weight dtype is known), not
            // a guess based on the model filename or the graph input type.
            int dtype=0;
            auto merge_dtype=[&](int t) {
                if(!t) return;
                require(!dtype || dtype==t,"conflicting GlobalAveragePool element types");
                dtype=t;
            };
            auto known_type=[&](const std::string& name) {
                auto t=types.find(name);
                return t==types.end()?0:t->second;
            };
            merge_dtype(known_type(n.input(0)));
            merge_dtype(known_type(n.output(0)));
            // Follow only operations which preserve their data input dtype.
            std::string src=n.input(0);
            for(int depth=0; !dtype && depth<64; ++depth) {
                merge_dtype(known_type(src));
                if(dtype) break;
                auto pr=producers.find(src);
                if(pr==producers.end()) break;
                const auto& prev=old.Get(pr->second);
                if(!prev.domain().empty() && prev.domain()!="ai.onnx") break;
                const auto& op=prev.op_type();
                if(op=="Conv" && prev.input_size()>=2) {
                    merge_dtype(known_type(prev.input(1)));
                    break;
                }
                if(op=="Cast") {
                    for(const auto& at:prev.attribute())
                        if(at.name()=="to" && at.type()==onnx::AttributeProto::INT)
                            merge_dtype(static_cast<int>(at.i()));
                    break;
                }
                if((op=="Reshape" || op=="Flatten" || op=="Transpose" ||
                    op=="Identity" || op=="Squeeze" || op=="Unsqueeze" ||
                    op=="Slice" || op=="Relu" || op=="Sigmoid") && prev.input_size()>=1)
                    src=prev.input(0);
                else break;
            }
            for(const auto& next:old) {
                if(next.input_size()>=2 && next.input(0)==n.output(0) &&
                   next.op_type()=="Conv" && (next.domain().empty() || next.domain()=="ai.onnx"))
                    merge_dtype(known_type(next.input(1)));
            }
            if(!dtype && !fp32_only)
                throw std::runtime_error("cannot establish GlobalAveragePool dtype: "+n.name());
            const bool promote=dtype==onnx::TensorProto::FLOAT16;
            auto pool_input=n.input(0),pool_output=n.output(0);
            auto cast=[&](const std::string& in,const std::string& out,int to) {
                auto* x=g->add_node(); x->set_op_type("Cast"); x->set_name(fresh(out+"_pool_cast"));
                x->add_input(in); x->add_output(out);
                auto* at=x->add_attribute(); at->set_name("to");
                at->set_type(onnx::AttributeProto::INT); at->set_i(to);
            };
            if(promote) {
                pool_input=fresh(n.output(0)+"_pool_fp32_in");
                pool_output=fresh(n.output(0)+"_pool_fp32_out");
                cast(n.input(0),pool_input,onnx::TensorProto::FLOAT);
            }
            auto finish_pool=[&]() {
                if(promote) {
                    cast(pool_output,n.output(0),onnx::TensorProto::FLOAT16);
                    ++fp32_pools;
                }
                ++pools;
            };
            int rank=rank_of(n.input(0),0);
            auto out_rank=ranks.find(n.output(0));
            if(out_rank!=ranks.end()) {
                require(rank<0 || rank==out_rank->second,"conflicting GlobalAveragePool ranks");
                rank=out_rank->second;
            }
            if(rank<0 && opset_version>=10) {
                // Rank-independent lowering for valid GlobalAveragePool inputs:
                // [N,C,spatial...] -> [N*C,product(spatial)] -> mean over axis 1
                // -> [N,C,1,...,1]. Only shape vectors are manipulated here.
                const auto base=n.output(0)+"_zluda_pool";
                auto constant=[&](const std::string& suffix,std::initializer_list<int64_t> values) {
                    auto name=fresh(base+suffix);
                    auto* t=g->add_initializer();
                    t->set_name(name); t->set_data_type(onnx::TensorProto::INT64);
                    t->add_dims(static_cast<int64_t>(values.size()));
                    for(auto v:values) t->add_int64_data(v);
                    return name;
                };
                auto node=[&](const char* op,std::initializer_list<std::string> in,const std::string& out) {
                    auto* x=g->add_node();
                    x->set_name(fresh(out+"_node")); x->set_op_type(op);
                    for(const auto& v:in) x->add_input(v);
                    x->add_output(out);
                    return x;
                };
                auto attr_int=[](onnx::NodeProto* x,const char* name,int64_t value) {
                    auto* a=x->add_attribute();
                    a->set_name(name); a->set_type(onnx::AttributeProto::INT); a->set_i(value);
                };
                const auto indices=constant("_nc_indices",{0,1});
                const auto starts=constant("_starts",{2});
                const auto ends=constant("_ends",{std::numeric_limits<int64_t>::max()});
                const auto axis0=constant("_axis0",{0});
                const auto one=constant("_one",{1});
                const auto shape=fresh(base+"_shape");
                const auto nc=fresh(base+"_nc");
                const auto spatial=fresh(base+"_spatial");
                const auto zero=fresh(base+"_zero");
                const auto ones=fresh(base+"_ones");
                const auto target=fresh(base+"_target");
                const auto flat=fresh(base+"_flat");
                const auto reduced=fresh(base+"_mean");
                node("Shape",{n.input(0)},shape);
                attr_int(node("Gather",{shape,indices},nc),"axis",0);
                node("Slice",{shape,starts,ends,axis0},spatial);
                node("Sub",{spatial,spatial},zero);
                node("Add",{zero,one},ones);
                attr_int(node("Concat",{nc,ones},target),"axis",0);
                attr_int(node("Flatten",{pool_input},flat),"axis",2);
                if(opset_version>=18) {
                    const auto axis1=constant("_axis1",{1});
                    attr_int(node("ReduceMean",{flat,axis1},reduced),"keepdims",1);
                } else {
                    auto* mean=node("ReduceMean",{flat},reduced);
                    attr_int(mean,"keepdims",1);
                    auto* axes=mean->add_attribute();
                    axes->set_name("axes"); axes->set_type(onnx::AttributeProto::INTS);
                    axes->add_ints(1);
                }
                node("Reshape",{reduced,target},pool_output);
                finish_pool();
                continue;
            }
            if(rank<3 || rank>32)
                throw std::runtime_error("cannot establish spatial rank of GlobalAveragePool: "+n.name());
            auto* mean=g->add_node();
            mean->CopyFrom(n);
            mean->set_op_type("ReduceMean");
            mean->set_input(0,pool_input);
            mean->set_output(0,pool_output);
            auto* keep=mean->add_attribute();
            keep->set_name("keepdims"); keep->set_type(onnx::AttributeProto::INT); keep->set_i(1);
            if(opset_version>=18) {
                auto axes_name=fresh(n.output(0)+"_zluda_pool_axes");
                auto* axes=g->add_initializer();
                axes->set_name(axes_name); axes->set_data_type(onnx::TensorProto::INT64);
                axes->add_dims(rank-2);
                for(int i=2;i<rank;++i) axes->add_int64_data(i);
                mean->add_input(axes_name);
            } else {
                auto* axes=mean->add_attribute();
                axes->set_name("axes"); axes->set_type(onnx::AttributeProto::INTS);
                for(int i=2;i<rank;++i) axes->add_ints(i);
            }
            ranks[n.output(0)]=rank;
            finish_pool();
            continue;
        }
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

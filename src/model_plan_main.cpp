#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sstream>

namespace {
struct Config {
    std::uint64_t layers=12, width=768, heads=12, context=2048, vocab=32000;
    std::uint64_t batch=1, microbatch=1, memory_gib=8;
    std::string precision="fp32", train_precision="fp32", kv_precision="fp16", optimizer="adamw";
    bool activation_checkpointing=false;
};
std::uint64_t parse(const char* s, const char* name) {
    if (!s || !*s || *s=='-') throw std::runtime_error(std::string("Invalid ")+name);
    char* end=nullptr; const auto v=std::strtoull(s,&end,10);
    if (!end || *end) throw std::runtime_error(std::string("Invalid ")+name);
    return v;
}
long double bytes_per_weight(const std::string& p) {
    if(p=="fp32") return 4.0L;
    if(p=="fp16"||p=="bf16") return 2.0L;
    if(p=="int8") return 1.0L;
    if(p=="int4") return 0.5L;
    throw std::runtime_error("precision must be fp32, fp16, bf16, int8, or int4");
}
std::string human(long double n) {
    static const char* u[]={"B","KiB","MiB","GiB","TiB","PiB"};
    unsigned i=0; while(n>=1024.0L&&i<5){n/=1024.0L;++i;}
    std::ostringstream o; o<<std::fixed<<std::setprecision(2)<<double(n)<<' '<<u[i]; return o.str();
}
void usage(){
 std::cout<<"NativeAI Native Model Planner 1.9\n"
 <<"Usage: nativeai-model-plan [--layers N] [--width N] [--heads N] [--context N] [--vocab N]\n"
 <<"       [--batch N] [--microbatch N] [--precision fp32|fp16|bf16|int8|int4]\n"
 <<"       [--train-precision fp32|fp16|bf16] [--kv-precision fp32|fp16|bf16]\n"
 <<"       [--optimizer adamw|adafactor|sgd]\n"
 <<"       [--activation-checkpointing] [--memory-gib N] [--write FILE]\n"
 <<"Plans NativeAI-owned decoder-only Transformer models trained from scratch.\n";
}
long double adafactor_state_bytes(const Config& c, long double d, long double ffn) {
    // Factored second moments for each 2-D weight matrix; vector parameters keep one state per value.
    const long double V=c.vocab, L=c.layers;
    const long double matrix_rows_cols = (V+d) + L*(4.0L*(d+d) + 3.0L*(d+ffn));
    const long double vector_params = d + L*(2.0L*d);
    return 4.0L*(matrix_rows_cols+vector_params);
}
}
int main(int argc,char**argv){
 try {
  Config c; std::string output;
  for(int i=1;i<argc;++i){
   std::string a=argv[i];
   if(a=="--help"||a=="-h"){usage();return 0;}
   if(a=="--activation-checkpointing"){c.activation_checkpointing=true;continue;}
   if(i+1>=argc)throw std::runtime_error("Missing value for "+a);
   const char*v=argv[++i];
   if(a=="--layers")c.layers=parse(v,"layers"); else if(a=="--width")c.width=parse(v,"width");
   else if(a=="--heads")c.heads=parse(v,"heads"); else if(a=="--context")c.context=parse(v,"context");
   else if(a=="--vocab")c.vocab=parse(v,"vocab"); else if(a=="--batch")c.batch=parse(v,"batch");
   else if(a=="--microbatch")c.microbatch=parse(v,"microbatch"); else if(a=="--precision")c.precision=v; else if(a=="--train-precision")c.train_precision=v;
   else if(a=="--kv-precision")c.kv_precision=v; else if(a=="--optimizer")c.optimizer=v;
   else if(a=="--memory-gib")c.memory_gib=parse(v,"memory budget"); else if(a=="--write")output=v;
   else throw std::runtime_error("Unknown option: "+a);
  }
  if(c.layers<1||c.layers>512||c.width<64||c.width>65536||c.heads<1||c.heads>1024||c.width%c.heads||
     c.context<16||c.context>1048576||c.vocab<256||c.vocab>1000000||c.batch<1||c.batch>65536||
     c.microbatch<1||c.microbatch>c.batch||c.memory_gib<1||c.memory_gib>1048576)
      throw std::runtime_error("Configuration outside safe bounds; width must divide heads and microbatch must not exceed batch.");
  if(c.optimizer!="adamw"&&c.optimizer!="adafactor"&&c.optimizer!="sgd")throw std::runtime_error("optimizer must be adamw, adafactor, or sgd");
  if(c.train_precision!="fp32"&&c.train_precision!="fp16"&&c.train_precision!="bf16")throw std::runtime_error("train-precision must be fp32, fp16, or bf16; quantized training is not estimated");
  const long double d=c.width,L=c.layers,V=c.vocab;
  const long double ffn=std::ceil((8.0L*d/3.0L)/256.0L)*256.0L;
  // Tied embeddings; per layer: Q/K/V/O + SwiGLU gate/up/down + two RMSNorm vectors.
  const long double embedding=V*d;
  const long double per_layer=4.0L*d*d + 3.0L*d*ffn + 2.0L*d;
  const long double params=embedding+L*per_layer+d;
  const long double weight_bytes=params*bytes_per_weight(c.precision);
  const long double kv_bytes=2.0L*L*c.context*c.batch*d*bytes_per_weight(c.kv_precision);
  const long double sequence_tokens=c.microbatch*c.context;
  const long double activation_elements=L*sequence_tokens*(8.0L*d+3.0L*ffn);
  const long double checkpoint_elements=c.activation_checkpointing
      ? L*sequence_tokens*d + std::sqrt(L)*sequence_tokens*(4.0L*d+3.0L*ffn)
      : activation_elements;
  const long double activation_bytes=4.0L*checkpoint_elements;
  long double train_param_bytes=0, optimizer_bytes=0;
  // FP32: parameter + gradient = 8 B/parameter. Mixed precision: low-precision
  // model weights + FP32 master weights + FP32 gradients = 10 B/parameter.
  train_param_bytes=params*(c.train_precision=="fp32"?8.0L:10.0L);
  if(c.optimizer=="adamw") optimizer_bytes=params*8.0L;
  else if(c.optimizer=="adafactor") optimizer_bytes=adafactor_state_bytes(c,d,ffn);
  else optimizer_bytes=0;
  const long double train_bytes=train_param_bytes+optimizer_bytes+activation_bytes;
  const long double budget=static_cast<long double>(c.memory_gib)*1024*1024*1024;
  const long double b=params/1.0e9L;
  const long double accumulation=std::ceil(static_cast<long double>(c.batch)/c.microbatch);
  std::cout<<"NativeAI Native Model Plan 1.9\nArchitecture: decoder-only Transformer / RMSNorm / RoPE / SwiGLU (planned dimensions)\n"
   <<"Parameters (estimated): "<<std::fixed<<std::setprecision(3)<<double(b)<<" B ("<<std::setprecision(0)<<double(params)<<")\n"
   <<"Layers: "<<c.layers<<" | width: "<<c.width<<" | heads: "<<c.heads<<" | context: "<<c.context<<" | vocab: "<<c.vocab<<"\n"
   <<"Effective batch: "<<c.batch<<" | microbatch: "<<c.microbatch<<" | gradient accumulation steps: "<<std::setprecision(0)<<double(accumulation)<<"\n"
   <<"Inference weight precision: "<<c.precision<<" | training precision: "<<c.train_precision<<" | KV precision: "<<c.kv_precision<<" | optimizer: "<<c.optimizer<<"\n"
   <<"Activation checkpointing: "<<(c.activation_checkpointing?"enabled":"disabled")<<"\n"
   <<"Inference weight storage: "<<human(weight_bytes)<<"\n"
   <<"KV cache: "<<human(kv_bytes)<<"\n"
   <<"Estimated inference working set (weights + KV + one microbatch activations): "<<human(weight_bytes+kv_bytes+activation_bytes)<<"\n"
   <<"Training parameters + gradients: "<<human(train_param_bytes)<<"\n"
   <<"Optimizer state: "<<human(optimizer_bytes)<<"\n"
   <<"Estimated training activations: "<<human(activation_bytes)<<"\n"
   <<"Estimated training memory: "<<human(train_bytes)<<"\n"
   <<"Configured RAM budget: "<<human(budget)<<"\n"
   <<"Inference fit estimate: "<<(weight_bytes+kv_bytes+activation_bytes<=budget?"LIKELY FITS":"EXCEEDS BUDGET")<<"\n"
   <<"Training fit estimate: "<<(train_bytes<=budget?"LIKELY FITS":"EXCEEDS BUDGET")<<"\n"
   <<"Note: analytical estimate, not a measured runtime allocation. Excludes OS/runtime overhead, allocator fragmentation, dataloader buffers and distributed communication.\n";
  if(!output.empty()){
   std::ofstream f(output);if(!f)throw std::runtime_error("Cannot write config file");
   f<<"{\n  \"format\": \"NAI-OWN-TRANSFORMER-2\",\n  \"architecture\": \"decoder_transformer_swiglu\",\n"
    <<"  \"layers\": "<<c.layers<<",\n  \"width\": "<<c.width<<",\n  \"heads\": "<<c.heads<<",\n"
    <<"  \"context\": "<<c.context<<",\n  \"vocab\": "<<c.vocab<<",\n  \"batch\": "<<c.batch<<",\n"
    <<"  \"microbatch\": "<<c.microbatch<<",\n  \"precision\": \""<<c.precision<<"\",\n  \"train_precision\": \""<<c.train_precision<<"\",\n"
    <<"  \"kv_precision\": \""<<c.kv_precision<<"\",\n  \"optimizer\": \""<<c.optimizer<<"\",\n"
    <<"  \"activation_checkpointing\": "<<(c.activation_checkpointing?"true":"false")<<",\n"
    <<"  \"estimated_parameters\": "<<std::fixed<<std::setprecision(0)<<double(params)<<"\n}\n";
   if(!f)throw std::runtime_error("Failed writing config");
   std::cout<<"Config written: "<<output<<"\n";
  }
  return 0;
 } catch(const std::exception&e){std::cerr<<"Error: "<<e.what()<<"\n";usage();return 2;}
}

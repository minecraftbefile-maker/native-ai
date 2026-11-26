#include "gpt.hpp"
#include <cstdlib>
#include <iostream>
int main(int argc,char**argv){
    if(argc<5){std::cout<<"Usage: nativeai-gpt-plan <layers> <width> <heads> <context> [grad_accum=1] [quant_bits=0|4|2]\n";return 2;}
    auto n=[](const char*s){return std::size_t(std::strtoull(s,nullptr,10));};
    nai::gpt::Config c;c.layers=n(argv[1]);c.width=n(argv[2]);c.heads=n(argv[3]);c.context=n(argv[4]);c.grad_accum=argc>5?n(argv[5]):1;c.quant_bits=argc>6?unsigned(n(argv[6])):0;
    if(!c.layers||!c.width||!c.heads||!c.context||c.width%c.heads||(c.quant_bits!=0&&c.quant_bits!=2&&c.quant_bits!=4)){std::cerr<<"Invalid dimensions or quantization; width must be divisible by heads and quant_bits must be 0, 4, or 2.\n";return 2;}
    const std::size_t p=nai::gpt::estimate_parameters(c),weights=nai::gpt::estimate_quantized_weight_bytes(c,c.quant_bits),total=nai::gpt::estimate_training_bytes(c,c.context,c.grad_accum,c.adafactor);
    const std::size_t norm_params=c.quant_bits?c.width*(1+2*c.layers):0;
    const std::size_t residual=c.quant_bits?(p>norm_params?p-norm_params:0)*2:0;
    std::cout<<"NativeAI 2.5 model plan (analytical estimate; not an allocation or speed test)\n"
             <<"Architecture: decoder Transformer / byte vocabulary 256 / RMSNorm / multi-head causal attention / SwiGLU\n"
             <<"Parameters: "<<p<<" ("<<(p/1.0e9)<<" billion)\n"
             <<"Stored weight format: "<<(c.quant_bits?"Q"+std::to_string(c.quant_bits):"FP32")<<"\n"
             <<"Stored weights + row scales: "<<(weights/1073741824.0)<<" GiB\n"
             <<"FP32 gradients: "<<(p*4/1073741824.0)<<" GiB\n"
             <<"FP16 error-feedback residual: "<<(residual/1073741824.0)<<" GiB\n"
             <<"Adafactor factored state: compact FP32 row/column statistics\n"
             <<"Activation checkpointing: enabled (recompute blocks during backward)\n"
             <<"Estimated total training peak: "<<(total/1073741824.0)<<" GiB (includes dequantization workspace)\n"
             <<"Gradient accumulation: "<<c.grad_accum<<" (micro-sequences are processed serially)\n"
             <<"Note: Q4/Q2 reduce persistent weight storage, but gradients remain FP32; Q2 is highly lossy.\n";
    return 0;
}

#include "gpt.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
int main(){
    nai::gpt::Config c;c.layers=15;c.width=2048;c.heads=16;c.context=128;c.quant_bits=4;
    const auto params=nai::gpt::estimate_parameters(c);
    const auto full=nai::gpt::estimate_training_bytes(c,c.context,c.grad_accum,c.adafactor);
    if(params!=1008007168ULL||full==0||full==static_cast<std::size_t>(-1)){std::cerr<<"Unexpected 1B model estimate.\n";return 1;}
    c.shard_count=10;std::size_t maximum=0,minimum=static_cast<std::size_t>(-1);
    for(std::size_t i=0;i<c.shard_count;++i){c.shard_index=i;const auto n=nai::gpt::estimate_training_bytes(c,c.context,c.grad_accum,c.adafactor);if(!n||n>=full){std::cerr<<"Parameter shard did not reduce the training-memory estimate.\n";return 2;}maximum=std::max(maximum,n);minimum=std::min(minimum,n);}
    if(maximum*3>=full){std::cerr<<"Ten-way shard memory estimate is not sufficiently reduced.\n";return 3;}
    std::cout<<"1B Q4 full estimate="<<double(full)/1073741824.0<<" GiB; 10-way shard range="<<double(minimum)/1073741824.0<<"–"<<double(maximum)/1073741824.0<<" GiB: PASS\n";
    return 0;
}

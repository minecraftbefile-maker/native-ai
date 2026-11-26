#include "gpt.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
int main(){
    const auto path=(std::filesystem::temp_directory_path()/"nativeai26_integrity.naigpt").string();
    nai::gpt::Config c;c.layers=1;c.width=32;c.heads=4;c.context=16;
    nai::gpt::Model model;std::string error;
    if(!model.initialize(c,91,error)||!model.save(path,error)){std::cerr<<error<<'\n';return 1;}
    // NAIGPT25 header (40 bytes), first tensor descriptor (40 bytes), then FP32 weights.
    {std::fstream f(path,std::ios::binary|std::ios::in|std::ios::out);if(!f){return 2;}f.seekp(80);const float nan=std::numeric_limits<float>::quiet_NaN();f.write(reinterpret_cast<const char*>(&nan),sizeof(nan));if(!f)return 3;}
    nai::gpt::Model loaded;
    if(loaded.load(path,error)){std::cerr<<"Checkpoint loader accepted NaN weights.\n";return 4;}
    if(error.find("non-finite")==std::string::npos){std::cerr<<"Unexpected rejection: "<<error<<'\n';return 5;}
    std::filesystem::remove(path);
    std::cout<<"Non-finite checkpoint rejection PASS\n";
    return 0;
}

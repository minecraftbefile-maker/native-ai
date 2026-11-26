#include "gpt.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
int main(){
    const auto base=std::filesystem::temp_directory_path();
    const auto corpus=(base/"nativeai25_quant_corpus.txt").string();
    {std::ofstream o(corpus);o<<"The Earth orbits the Sun. Water is H2O. The Earth orbits the Sun. Water is H2O.\n";
     o<<"الأرض تدور حول الشمس. الماء يتكون من الهيدروجين والأكسجين.\n";}
    nai::gpt::Config fp;fp.layers=1;fp.width=32;fp.heads=4;fp.context=24;fp.grad_accum=1;
    auto q4=fp;q4.quant_bits=4;auto q2=fp;q2.quant_bits=2;
    const auto p=nai::gpt::estimate_parameters(fp);
    if(!(nai::gpt::estimate_quantized_weight_bytes(q4,4)<p*4&&nai::gpt::estimate_quantized_weight_bytes(q2,2)<nai::gpt::estimate_quantized_weight_bytes(q4,4))){std::cerr<<"Quantized weight estimator failed.\n";return 1;}
    double q4_final=0,q2_final=0;std::uintmax_t q4_size=0,q2_size=0;
    for(const auto& c:{q4,q2}){
        nai::gpt::Model model;std::string error;
        if(!model.initialize(c,1234,error)){std::cerr<<error<<'\n';return 2;}
        nai::gpt::Stats stats;
        const auto state=(base/(c.quant_bits==4?"nativeai25_q4.trainstate":"nativeai25_q2.trainstate")).string();
        const auto ckpt=(base/(c.quant_bits==4?"nativeai25_q4.naigpt":"nativeai25_q2.naigpt")).string();
        if(!model.train_text_file(corpus,2,stats,error,state,0,0x12345678ULL)){std::cerr<<error<<'\n';return 3;}
        if(!std::isfinite(stats.initial_loss)||!std::isfinite(stats.final_loss)||stats.tokens==0||stats.steps==0){std::cerr<<"Non-finite quantized training metrics.\n";return 4;}
        double validation_loss=0;if(!model.evaluate_text_file(corpus,validation_loss,error)||!std::isfinite(validation_loss)){std::cerr<<error<<'\n';return 18;}
        if(!model.save(ckpt,error)){std::cerr<<error<<'\n';return 5;}
        if(c.quant_bits==4){q4_final=stats.final_loss;q4_size=std::filesystem::file_size(ckpt);}else{q2_final=stats.final_loss;q2_size=std::filesystem::file_size(ckpt);}
        nai::gpt::Model loaded;
        if(!loaded.load(ckpt,error)){std::cerr<<error<<'\n';return 6;}
        const auto generated=loaded.generate("The Earth",8,0.7f,7);
        if(generated.size()!=8){std::cerr<<"Quantized checkpoint generation failed.\n";return 7;}
        std::size_t completed=0;std::uint64_t fingerprint=0;
        if(!model.save_training_state(state,1,0x12345678ULL,error)){std::cerr<<error<<'\n';return 8;}
        nai::gpt::Model resumed;
        if(!resumed.load_training_state(state,completed,fingerprint,error)||completed!=1||fingerprint!=0x12345678ULL){std::cerr<<error<<'\n';return 9;}
        nai::gpt::Model uninterrupted,interrupted;
        if(!uninterrupted.initialize(c,77,error)||!interrupted.initialize(c,77,error)){std::cerr<<error<<'\n';return 10;}
        nai::gpt::Stats full_stats,part_stats,resume_stats;
        const auto full=(base/(c.quant_bits==4?"nativeai25_q4_full.naigpt":"nativeai25_q2_full.naigpt")).string();
        const auto split=(base/(c.quant_bits==4?"nativeai25_q4_split.naigpt":"nativeai25_q2_split.naigpt")).string();
        const auto split_state=split+".trainstate";
        if(!uninterrupted.train_text_file(corpus,2,full_stats,error)||!uninterrupted.save(full,error)){std::cerr<<error<<'\n';return 11;}
        if(!interrupted.train_text_file(corpus,1,part_stats,error,split_state,0,0xabcdefULL)){std::cerr<<error<<'\n';return 12;}
        std::size_t done=0;std::uint64_t fp=0;
        nai::gpt::Model resumed_training;
        if(!resumed_training.load_training_state(split_state,done,fp,error)||done!=1||fp!=0xabcdefULL){std::cerr<<error<<'\n';return 13;}
        if(!resumed_training.train_text_file(corpus,2,resume_stats,error,split_state,done,fp)||!resumed_training.save(split,error)){std::cerr<<error<<'\n';return 14;}
        std::ifstream fa(full,std::ios::binary),fb(split,std::ios::binary);
        const std::string a((std::istreambuf_iterator<char>(fa)),{}),b((std::istreambuf_iterator<char>(fb)),{});
        if(a!=b){std::cerr<<"Quantized interrupted/resumed training differs from uninterrupted training.\n";return 15;}
        std::filesystem::remove(state);std::filesystem::remove(ckpt);
        std::filesystem::remove(full);std::filesystem::remove(split);std::filesystem::remove(split_state);
        std::cout<<"Q"<<c.quant_bits<<" initial_loss="<<stats.initial_loss<<" final_loss="<<stats.final_loss<<" tokens="<<stats.tokens<<"\n";
    }
    nai::gpt::Model fp_model;std::string fp_error;const auto fp_path=(base/"nativeai25_fp32.naigpt").string();
    if(!fp_model.initialize(fp,1234,fp_error)||!fp_model.save(fp_path,fp_error)){std::cerr<<fp_error<<'\n';return 16;}
    const auto fp_size=std::filesystem::file_size(fp_path);std::filesystem::remove(fp_path);
    if(!(q4_size<fp_size&&q2_size<q4_size&&q4_final<q2_final)){std::cerr<<"Q4/Q2 compression or relative convergence regression.\n";return 17;}
    std::filesystem::remove(corpus);
    return 0;
}

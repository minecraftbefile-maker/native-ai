#include "engine.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

int main(){
    const auto path=std::filesystem::temp_directory_path()/"nativeai-engine-quality-test.jsonl";
    {
        std::ofstream out(path);
        out << R"({"id":"photosynthesis","question":"What is photosynthesis?","answer":"Photosynthesis is the process by which plants use light energy to convert water and carbon dioxide into sugars. Oxygen is released."})" << '\n';
        out << R"({"id":"tectonics","question":"What is plate tectonics?","answer":"Plate tectonics describes the movement of large lithospheric plates. Their interactions help explain earthquakes, volcanoes and mountain building."})" << '\n';
        out << R"({"id":"ai-ar","question":"ما هو الذكاء الاصطناعي؟","answer":"الذكاء الاصطناعي مجال يطوّر أنظمة تتعلم وتتعرف على الأنماط وتنفذ مهاماً معرفية."})" << '\n';
    }
    nai::Engine engine;std::size_t accepted=0,rejected=0;std::string error;
    if(!engine.ingest_jsonl(path.string(),accepted,rejected,error)||accepted!=3||rejected!=0){
        std::cerr<<"ingest failed: "<<error<<" accepted="<<accepted<<" rejected="<<rejected<<'\n';return 1;
    }
    const auto relevant=engine.answer("Explain photosynthesis");
    if(relevant.find("light energy")==std::string::npos){std::cerr<<"relevant question did not retrieve its answer: "<<relevant<<'\n';return 2;}
    const auto paraphrase=engine.answer("Tell me about plate tectonics");
    if(paraphrase.find("lithospheric plates")==std::string::npos){std::cerr<<"paraphrased question did not retrieve its answer: "<<paraphrase<<'\n';return 3;}
    const auto unrelated=engine.answer("Explain quantum physics");
    if(unrelated.find("لا أملك معلومات كافية")==std::string::npos){std::cerr<<"weak lexical overlap was not rejected: "<<unrelated<<'\n';return 4;}
    const auto arabic=engine.answer("ما هو الذكاء الاصطناعي؟");
    if(arabic.find("الذكاء الاصطناعي")==std::string::npos){std::cerr<<"Arabic exact question failed: "<<arabic<<'\n';return 5;}
    std::error_code ec;std::filesystem::remove(path,ec);
    std::cout<<"engine answer quality: relevant retrieval, weak-overlap abstention, Arabic exact match PASS\n";
    return 0;
}

#include "text.hpp"
#include <algorithm>
#include <cctype>
#include <unordered_set>

namespace nai {
static bool continuation(unsigned char c){return (c&0xC0)==0x80;}
static std::vector<unsigned> decode(const std::string& s){
    std::vector<unsigned> out;
    for(std::size_t i=0;i<s.size();){
        unsigned char c=s[i++];unsigned cp=c;
        if(c<0x80){}
        else if((c&0xE0)==0xC0&&i<s.size()){cp=(c&31)<<6;cp|=(unsigned char)s[i++]&63;}
        else if((c&0xF0)==0xE0&&i+1<s.size()){cp=(c&15)<<12;cp|=((unsigned char)s[i++]&63)<<6;cp|=(unsigned char)s[i++]&63;}
        else if((c&0xF8)==0xF0&&i+2<s.size()){cp=(c&7)<<18;cp|=((unsigned char)s[i++]&63)<<12;cp|=((unsigned char)s[i++]&63)<<6;cp|=(unsigned char)s[i++]&63;}
        else cp=0xfffd;
        out.push_back(cp);
    }
    return out;
}
static void encode(std::string& o,unsigned c){
    if(c<128)o+=char(c);
    else if(c<2048){o+=char(0xc0|(c>>6));o+=char(0x80|(c&63));}
    else if(c<65536){o+=char(0xe0|(c>>12));o+=char(0x80|((c>>6)&63));o+=char(0x80|(c&63));}
    else{o+=char(0xf0|(c>>18));o+=char(0x80|((c>>12)&63));o+=char(0x80|((c>>6)&63));o+=char(0x80|(c&63));}
}
std::string normalize_text(const std::string& in){
    std::string out;bool space=true;
    for(unsigned c:decode(in)){
        if(c>=0x064b&&c<=0x065f)continue;
        if(c==0x0640)continue;
        if(c==0x0622||c==0x0623||c==0x0625||c==0x0671)c=0x0627;
        if(c==0x0649)c=0x064a;
        if(c==0x0629)c=0x0647;
        if(c<128){
            if(std::isalnum((unsigned char)c)){out+=char(std::tolower((unsigned char)c));space=false;}
            else if(std::isspace((unsigned char)c)||c=='-'||c=='_'||c=='/'||c=='.'||c==','||c=='?'||c=='!'||c==':'||c==';'){
                if(!space&&!out.empty())out+=' ';
                space=true;
            }
        }else if(c==0x061F||c==0x060C||c==0x061B){
            if(!space&&!out.empty())out+=' ';
            space=true;
        }else{encode(out,c);space=false;}
    }
    while(!out.empty()&&out.back()==' ')out.pop_back();
    return out;
}
static bool stopword(const std::string& w){
    static const std::unordered_set<std::string> words={
        // English function words
        "a","an","the","is","are","was","were","be","been","being","do","does","did",
        "what","which","who","whom","whose","when","where","why","how","of","to","in","on",
        "at","for","from","with","and","or","but","as","it","this","that","these","those",
        "i","you","he","she","we","they","me","my","your","our","their","please",
        "tell","explain","describe","define","about","briefly","give",
        // Common Arabic question particles and function words
        "ما","ماذا","من","هو","هي","هل","كيف","لماذا","متى","اين","أين","هذا","هذه",
        "ذلك","تلك","في","من","على","عن","الى","إلى","و","او","أو","مع","كان","تكون",
        "لي","لك","انا","أنا","انت","أنت","كم","اي","أي"
    };
    return words.find(w)!=words.end();
}
std::vector<std::string> tokenize(const std::string& input){
    std::string n=normalize_text(input);std::vector<std::string> t;std::string cur;
    auto push=[&](){if(!cur.empty()){if(!stopword(cur))t.push_back(cur);cur.clear();}};
    for(unsigned char c:n){
        if(c<128&&(std::isalnum(c)||c=='\''))cur+=char(c);
        else if(continuation(c)||c>=128)cur+=char(c);
        else push();
    }
    push();return t;
}
std::vector<std::string> split_sentences(const std::string& s){
    std::vector<std::string> out;std::size_t start=0;
    for(std::size_t i=0;i<s.size();++i)if(s[i]=='.'||s[i]=='!'||s[i]=='?'||s[i]=='\n'){
        if(i>start){auto x=s.substr(start,i-start);if(x.find_first_not_of(" \t\r")!=std::string::npos)out.push_back(x);}
        start=i+1;
    }
    if(start<s.size()&&s.find_first_not_of(" \t\r",start)!=std::string::npos)out.push_back(s.substr(start));
    return out;
}
}

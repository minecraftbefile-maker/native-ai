#include "json.hpp"
#include <cctype>
#include <cstdlib>

namespace nai {
const Json* Json::get(const std::string& key) const {
    auto it = object.find(key);
    return it == object.end() ? nullptr : &it->second;
}
std::string Json::as_string() const {
    if (type == Type::String) return string;
    if (type == Type::Number) return std::to_string(number);
    if (type == Type::Bool) return boolean ? "true" : "false";
    return {};
}
class Parser {
    const std::string& s; std::size_t p = 0; std::string& err;
    void ws() { while (p < s.size() && std::isspace((unsigned char)s[p])) ++p; }
    bool fail(const std::string& m) { err = m + " at byte " + std::to_string(p); return false; }
    bool hex4(unsigned& v) {
        if (p + 4 > s.size()) return false;
        v = 0;
        for (int i=0;i<4;i++) { char c=s[p++]; v <<= 4;
            if(c>='0'&&c<='9') v|=c-'0'; else if(c>='a'&&c<='f') v|=c-'a'+10;
            else if(c>='A'&&c<='F') v|=c-'A'+10; else return false; }
        return true;
    }
    static void utf8(std::string& o, unsigned c) {
        if(c<=0x7f)o+=char(c); else if(c<=0x7ff){o+=char(0xc0|(c>>6));o+=char(0x80|(c&63));}
        else if(c<=0xffff){o+=char(0xe0|(c>>12));o+=char(0x80|((c>>6)&63));o+=char(0x80|(c&63));}
        else{o+=char(0xf0|(c>>18));o+=char(0x80|((c>>12)&63));o+=char(0x80|((c>>6)&63));o+=char(0x80|(c&63));}
    }
    bool str(std::string& out) {
        if(s[p++]!='"') return false;
        while(p<s.size()) { unsigned char c=s[p++];
            if(c=='"') return true;
            if(c<0x20) return fail("control character in string");
            if(c!='\\'){out+=char(c);continue;}
            if(p>=s.size()) return fail("unfinished escape");
            char e=s[p++];
            switch(e){case '"':out+='"';break;case '\\':out+='\\';break;case '/':out+='/';break;
            case 'b':out+='\b';break;case 'f':out+='\f';break;case 'n':out+='\n';break;case 'r':out+='\r';break;case 't':out+='\t';break;
            case 'u': {unsigned cp;if(!hex4(cp))return fail("invalid unicode escape");
                if(cp>=0xd800&&cp<=0xdbff && p+6<=s.size() && s[p]=='\\'&&s[p+1]=='u'){
                    p+=2; unsigned lo;if(!hex4(lo)||lo<0xdc00||lo>0xdfff)return fail("invalid surrogate");
                    cp=0x10000+((cp-0xd800)<<10)+(lo-0xdc00);
                } utf8(out,cp);break;}
            default:return fail("invalid escape");}
        } return fail("unterminated string");
    }
    bool value(Json& v) {
        ws(); if(p>=s.size())return fail("expected value");
        if(s[p]=='"'){v.type=Json::Type::String;return str(v.string);}
        if(s[p]=='{'){++p;v.type=Json::Type::Object;ws();if(p<s.size()&&s[p]=='}'){++p;return true;}
            while(p<s.size()){ws();if(p>=s.size()||s[p]!='"')return fail("expected object key");
                std::string k;if(!str(k))return false;ws();if(p>=s.size()||s[p++]!=':')return fail("expected colon");
                Json x;if(!value(x))return false;v.object.emplace(std::move(k),std::move(x));ws();
                if(p<s.size()&&s[p]=='}'){++p;return true;}if(p>=s.size()||s[p++]!=',')return fail("expected comma");}
            return fail("unterminated object");}
        if(s[p]=='['){++p;v.type=Json::Type::Array;ws();if(p<s.size()&&s[p]==']'){++p;return true;}
            while(p<s.size()){Json x;if(!value(x))return false;v.array.push_back(std::move(x));ws();
                if(p<s.size()&&s[p]==']'){++p;return true;}if(p>=s.size()||s[p++]!=',')return fail("expected comma");}
            return fail("unterminated array");}
        if(s.compare(p,4,"true")==0){p+=4;v.type=Json::Type::Bool;v.boolean=true;return true;}
        if(s.compare(p,5,"false")==0){p+=5;v.type=Json::Type::Bool;return true;}
        if(s.compare(p,4,"null")==0){p+=4;return true;}
        char* end=nullptr; const char* start=s.c_str()+p; double n=std::strtod(start,&end);
        if(end==start)return fail("invalid value");
        p+=std::size_t(end-start);v.type=Json::Type::Number;v.number=n;return true;
    }
public:
    Parser(const std::string& in,std::string& e):s(in),err(e){}
    bool run(Json& out){if(!value(out))return false;ws();if(p!=s.size())return fail("trailing data");return true;}
};
bool parse_json(const std::string& input, Json& out, std::string& error) {
    error.clear(); Parser p(input,error); return p.run(out);
}
}

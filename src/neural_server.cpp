#include "neural.hpp"
#include "json.hpp"
#include "scheduler.hpp"
#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include "platform_socket.hpp"

namespace {
constexpr int kSendFlags = 0;
std::string esc(const std::string& s) {
    std::string o="\"";
    for (unsigned char c:s) {
        if(c=='"') o+="\\\""; else if(c=='\\') o+="\\\\";
        else if(c=='\n') o+="\\n"; else if(c=='\r') o+="\\r"; else if(c=='\t') o+="\\t";
        else if(c<32){char b[8];std::snprintf(b,sizeof b,"\\u%04x",c);o+=b;} else o+=char(c);
    }
    return o+'"';
}
void sendall(nai::net::Socket fd,const std::string& s){std::size_t n=0;while(n<s.size()){auto r=nai::net::send_data(fd,s.data()+n,static_cast<int>(std::min<std::size_t>(s.size()-n,0x7fffffff)),kSendFlags);if(r<=0)return;n+=std::size_t(r);}}
std::string reply(int code,const std::string& body,const char* status,const char* extra=""){
    return "HTTP/1.1 "+std::to_string(code)+" "+status+"\r\nContent-Type: application/json; charset=utf-8\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n"+extra+"Content-Length: "+std::to_string(body.size())+"\r\n\r\n"+body;
}
bool readreq(nai::net::Socket fd,std::string& req){
    char b[8192];std::size_t end=std::string::npos,len=0;
    while(req.size()<2*1024*1024){auto n=nai::net::receive_data(fd,b,static_cast<int>(sizeof b),0);if(n<=0)return false;req.append(b,std::size_t(n));
        if(end==std::string::npos){end=req.find("\r\n\r\n");if(end!=std::string::npos){std::istringstream h(req.substr(0,end));std::string l;std::getline(h,l);while(std::getline(h,l)){auto p=l.find(':');if(p!=std::string::npos){std::string k=l.substr(0,p);std::transform(k.begin(),k.end(),k.begin(),[](unsigned char c){return char(std::tolower(c));});if(k=="content-length")try{len=std::stoull(l.substr(p+1));}catch(...){return false;}}}if(len>2*1024*1024-end-4)return false;}}
        if(end!=std::string::npos&&req.size()>=end+4+len)return true;
    }return false;
}
std::string handle(const nai::NeuralLM& model,const std::string& req,const nai::RequestScheduler& scheduler){
    auto sep=req.find("\r\n\r\n");if(sep==std::string::npos)return reply(400,"{\"error\":\"malformed request\"}","Bad Request");
    std::istringstream hs(req.substr(0,sep));std::string method,path;hs>>method>>path;
    if(method=="GET"&&path=="/health")return reply(200,"{\"status\":\"ok\",\"engine\":\"NativeAI-Neural\",\"architecture\":\"single-head-causal-self-attention-plus-residual-ffn\",\"model_loaded_once\":true,\"model_storage\":\"read-only-demand-paged-mmap\",\"mapped_bytes\":"+std::to_string(model.mapped_bytes())+",\"tensor_heap_copy_bytes\":"+std::to_string(model.weight_heap_bytes())+"}","OK");
    if(method=="GET"&&path=="/v1/models")return reply(200,"{\"object\":\"list\",\"data\":[{\"id\":\"nativeai-neural\",\"object\":\"model\",\"owned_by\":\"nativeai\"}]}","OK");
    if(method=="GET"&&path=="/metrics"){auto st=scheduler.stats();return reply(200,"{\"active_requests\":"+std::to_string(st.active)+",\"peak_concurrent_requests\":"+std::to_string(st.peak)+",\"completed_requests\":"+std::to_string(st.completed)+",\"rejected_requests\":"+std::to_string(st.rejected)+",\"worker_threads\":"+std::to_string(st.workers)+",\"queued_requests\":0}","OK");}
    if(method!="POST"||(path!="/v1/completions"&&path!="/v1/chat/completions"))return reply(404,"{\"error\":\"not found\"}","Not Found");
    nai::Json j;std::string err;if(!nai::parse_json(req.substr(sep+4),j,err))return reply(400,"{\"error\":\"invalid json\"}","Bad Request");
    std::string prompt;
    if(path=="/v1/completions"){auto p=j.get("prompt");if(p)prompt=p->as_string();}
    else {auto m=j.get("messages");if(m&&m->type==nai::Json::Type::Array){for(const auto&msg:m->array){auto r=msg.get("role"),c=msg.get("content");if(!r||!c)continue;std::string role=r->as_string(),content=c->as_string();if(content.empty())continue;if(role=="system")prompt+="### System\n"+content+"\n";else if(role=="user")prompt+="### User\n"+content+"\n";else if(role=="assistant")prompt+="### Assistant\n"+content+"\n";}if(!prompt.empty())prompt+="### Assistant\n";}}
    if(prompt.empty())return reply(400,"{\"error\":\"prompt required\"}","Bad Request");
    std::size_t max=128;double temp=.8;
    if(auto p=j.get("max_tokens");p&&p->type==nai::Json::Type::Number)max=std::clamp<std::size_t>(std::size_t(std::max(0.0,p->number)),1,1024);
    if(auto p=j.get("temperature");p&&p->type==nai::Json::Type::Number)temp=std::clamp(p->number,.05,2.0);
    std::string text=model.generate(prompt,max,temp,32);std::size_t pt=prompt.size(),ct=text.size();
    std::string usage="\"usage\":{\"prompt_tokens\":"+std::to_string(pt)+",\"completion_tokens\":"+std::to_string(ct)+",\"total_tokens\":"+std::to_string(pt+ct)+"}";
    if(path=="/v1/completions")return reply(200,"{\"id\":\"nativeai-neural\",\"object\":\"text_completion\",\"model\":\"nativeai-neural\",\"choices\":[{\"text\":"+esc(text)+",\"index\":0,\"finish_reason\":\"length\"}],"+usage+"}","OK");
    return reply(200,"{\"id\":\"nativeai-neural\",\"object\":\"chat.completion\",\"model\":\"nativeai-neural\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"+esc(text)+"},\"finish_reason\":\"length\"}],"+usage+"}","OK");
}
}
int run_neural_server(const nai::NeuralLM& model,int port,std::size_t workers){
    nai::RequestScheduler scheduler(workers);std::string socket_error;if(!nai::net::initialize(socket_error)){std::cerr<<socket_error<<"\n";return 1;}nai::net::Socket s=socket(AF_INET,SOCK_STREAM,0);if(s==nai::net::invalid_socket){std::cerr<<"socket creation failed: "<<nai::net::last_error()<<"\n";nai::net::cleanup();return 1;}nai::net::set_reuse_address(s);
    sockaddr_in a{};a.sin_family=AF_INET;a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);a.sin_port=htons(std::uint16_t(port));
    if(bind(s,reinterpret_cast<sockaddr*>(&a),sizeof a)<0||listen(s,128)<0){std::cerr<<"bind/listen failed: "<<nai::net::last_error()<<"\n";nai::net::close(s);nai::net::cleanup();return 1;}
    std::cout<<"NativeAI Neural API on http://127.0.0.1:"<<port<<" | workers="<<workers<<" | model loaded once | no application queue\n";
    for(;;){nai::net::Socket fd=accept(s,nullptr,nullptr);if(fd==nai::net::invalid_socket){if(nai::net::interrupted())continue;std::cerr<<"accept failed: "<<nai::net::last_error()<<"\n";break;}
nai::net::set_no_sigpipe(fd);
        bool ok=scheduler.try_submit([fd,&model,&scheduler]{std::string req;if(readreq(fd,req))sendall(fd,handle(model,req,scheduler));else sendall(fd,reply(400,"{\"error\":\"bad request\"}","Bad Request"));nai::net::close(fd);});
        if(!ok){sendall(fd,reply(503,"{\"error\":{\"message\":\"server busy\",\"type\":\"server_busy\"}}","Service Unavailable","Retry-After: 1\r\n"));nai::net::close(fd);}
    }nai::net::close(s);nai::net::cleanup();return 0;
}

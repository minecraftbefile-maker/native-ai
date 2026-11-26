#include "engine.hpp"
#include "json.hpp"
#include "scheduler.hpp"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "platform_socket.hpp"

namespace {
constexpr int kSendFlags = 0;
static std::string esc(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 32) { char b[7]; std::snprintf(b, sizeof b, "\\u%04x", c); out += b; }
                else out += static_cast<char>(c);
        }
    }
    return out + '"';
}

static std::string response(int code, const std::string& body, const char* status,
                            const char* extra = "") {
    std::ostringstream out;
    out << "HTTP/1.1 " << code << ' ' << status
        << "\r\nContent-Type: application/json; charset=utf-8"
        << "\r\nAccess-Control-Allow-Origin: *"
        << "\r\nAccess-Control-Allow-Headers: Content-Type, Authorization"
        << "\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS"
        << "\r\nConnection: close\r\n" << extra
        << "Content-Length: " << body.size() << "\r\n\r\n" << body;
    return out.str();
}

static void send_all(nai::net::Socket fd, const std::string& data) {
    std::size_t sent = 0;
    while (sent < data.size()) {
        const auto n = nai::net::send_data(fd, data.data() + sent, static_cast<int>(std::min<std::size_t>(data.size() - sent, 0x7fffffff)), kSendFlags);
        if (n <= 0) break;
        sent += static_cast<std::size_t>(n);
    }
}

static std::size_t number(const nai::Json& j, const char* key, std::size_t fallback) {
    auto value = j.get(key);
    if (!value || value->type != nai::Json::Type::Number || value->number < 0) return fallback;
    return std::min<std::size_t>(static_cast<std::size_t>(value->number), 1'000'000);
}
static std::string lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

static bool read_request(nai::net::Socket fd, std::string& req) {
    constexpr std::size_t max_request = 4 * 1024 * 1024;
    char buf[8192];
    std::size_t header_end = std::string::npos, content_length = 0;
    while (req.size() <= max_request) {
        const auto n = nai::net::receive_data(fd, buf, static_cast<int>(sizeof buf), 0);
        if (n <= 0) return false;
        req.append(buf, static_cast<std::size_t>(n));
        if (header_end == std::string::npos) {
            header_end = req.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::istringstream headers(req.substr(0, header_end));
                std::string line; std::getline(headers, line);
                while (std::getline(headers, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    const auto colon = line.find(':');
                    if (colon == std::string::npos) continue;
                    if (lower(line.substr(0, colon)) == "content-length") {
                        try { content_length = std::stoull(line.substr(colon + 1)); }
                        catch (...) { return false; }
                    }
                }
                if (content_length > max_request - header_end - 4) return false;
            }
        }
        if (header_end != std::string::npos && req.size() >= header_end + 4 + content_length) return true;
    }
    return false;
}

static std::string handle(const nai::Engine& engine, const std::string& req,
                          const nai::RequestScheduler& scheduler) {
    const auto separator = req.find("\r\n\r\n");
    if (separator == std::string::npos)
        return response(400, "{\"error\":{\"message\":\"Malformed HTTP request\"}}", "Bad Request");
    const std::string head = req.substr(0, separator);
    const std::string body = req.substr(separator + 4);
    std::istringstream headers(head);
    std::string method, path; headers >> method >> path;
    if (method == "OPTIONS") return response(200, "{}", "OK");

    if (method == "GET" && path == "/health") {
        return response(200,
            "{\"status\":\"ok\",\"engine\":\"NativeAI\",\"model_loaded_once\":true,\"model_records\":" +
            std::to_string(engine.size()) + ",\"tokenizer\":\"byte-bpe\",\"vocab_size\":" +
            std::to_string(engine.tokenizer_vocab_size()) + ",\"scheduler\":\"fixed-worker-no-queue\",\"workers\":" +
            std::to_string(scheduler.worker_count()) + "}", "OK");
    }
    if (method == "GET" && path == "/metrics") {
        const auto s = scheduler.stats();
        return response(200,
            "{\"active_requests\":" + std::to_string(s.active) +
            ",\"peak_concurrent_requests\":" + std::to_string(s.peak) +
            ",\"completed_requests\":" + std::to_string(s.completed) +
            ",\"rejected_requests\":" + std::to_string(s.rejected) +
            ",\"worker_threads\":" + std::to_string(s.workers) +
            ",\"queued_requests\":0}", "OK");
    }
    if (method != "POST" || (path != "/v1/completions" && path != "/v1/chat/completions" && path != "/v1/tokenize"))
        return response(404, "{\"error\":{\"message\":\"Unknown endpoint\",\"type\":\"not_found\"}}", "Not Found");

    nai::Json json; std::string error;
    if (!nai::parse_json(body, json, error))
        return response(400, "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", "Bad Request");

    if (path == "/v1/tokenize") {
        auto value = json.get("text");
        if (!value || value->as_string().empty())
            return response(400, "{\"error\":{\"message\":\"text is required\"}}", "Bad Request");
        const auto ids = engine.encode_tokens(value->as_string());
        std::string list = "[";
        for (std::size_t i = 0; i < ids.size(); ++i) { if (i) list += ','; list += std::to_string(ids[i]); }
        list += ']';
        return response(200, "{\"object\":\"tokenization\",\"count\":" + std::to_string(ids.size()) +
            ",\"tokens\":" + list + ",\"decoded\":" + esc(engine.decode_tokens(ids)) + "}", "OK");
    }

    std::string prompt;
    if (path == "/v1/completions") {
        auto value = json.get("prompt"); if (value) prompt = value->as_string();
    } else {
        auto messages = json.get("messages");
        if (messages && messages->type == nai::Json::Type::Array) {
            for (auto it = messages->array.rbegin(); it != messages->array.rend(); ++it) {
                auto role = it->get("role"), content = it->get("content");
                if (role && role->as_string() == "user" && content) { prompt = content->as_string(); break; }
            }
        }
    }
    if (prompt.empty())
        return response(400, "{\"error\":{\"message\":\"prompt or user message is required\",\"type\":\"invalid_request_error\"}}", "Bad Request");

    const auto prompt_tokens = engine.token_count(prompt);
    std::string answer = engine.answer(prompt);
    answer = engine.truncate_tokens(answer, number(json, "max_tokens", 4096));
    const auto completion_tokens = engine.token_count(answer);
    const std::string id = "cmpl-nativeai-" + std::to_string(std::hash<std::string>{}(prompt + answer));
    const std::string usage = "\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
        ",\"total_tokens\":" + std::to_string(prompt_tokens + completion_tokens) + "}";
    if (path == "/v1/completions")
        return response(200, "{\"id\":" + esc(id) + ",\"object\":\"text_completion\",\"created\":0,\"model\":\"nativeai-local\",\"choices\":[{\"text\":" + esc(answer) + ",\"index\":0,\"logprobs\":null,\"finish_reason\":\"stop\"}]," + usage + "}", "OK");
    return response(200, "{\"id\":" + esc(id) + ",\"object\":\"chat.completion\",\"created\":0,\"model\":\"nativeai-local\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" + esc(answer) + "},\"finish_reason\":\"stop\"}]," + usage + "}", "OK");
}
} // namespace

int run_server(const nai::Engine& engine, int port, unsigned long long memory,
               unsigned long long max_concurrent) {
    (void)memory;
    if (port < 1 || port > 65535 || max_concurrent < 1 || max_concurrent > 256) {
        std::cerr << "Invalid port or concurrency limit (1..256)\n"; return 2;
    }
    nai::RequestScheduler scheduler(static_cast<std::size_t>(max_concurrent));
    std::string socket_error;
    if (!nai::net::initialize(socket_error)) { std::cerr << socket_error << "\n"; return 1; }
    const nai::net::Socket server = socket(AF_INET, SOCK_STREAM, 0);
    if (server == nai::net::invalid_socket) { std::cerr << "socket creation failed: " << nai::net::last_error() << "\n"; nai::net::cleanup(); return 1; }
    nai::net::set_reuse_address(server);
    sockaddr_in address{}; address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(static_cast<std::uint16_t>(port));
    if (bind(server, reinterpret_cast<sockaddr*>(&address), sizeof address) < 0 || listen(server, 256) < 0) {
        std::cerr << "bind/listen failed: " << nai::net::last_error() << "\n"; nai::net::close(server); nai::net::cleanup(); return 1;
    }
    std::cout << "NativeAI model loaded once and shared read-only.\n"
              << "Fixed worker threads: " << scheduler.worker_count() << "\n"
              << "Application request queue: disabled (0).\n"
              << "Busy policy: immediate HTTP 503.\n"
              << "API: http://127.0.0.1:" << port
              << "\nGET /health | GET /metrics | POST /v1/completions | POST /v1/chat/completions | POST /v1/tokenize\n"
              << std::flush;

    for (;;) {
        const nai::net::Socket client = accept(server, nullptr, nullptr);
        if (client == nai::net::invalid_socket) { if (nai::net::interrupted()) continue; std::cerr << "accept failed: " << nai::net::last_error() << "\n"; continue; }
nai::net::set_no_sigpipe(client);
        nai::net::set_timeout(client, SO_RCVTIMEO, 15);
        nai::net::set_timeout(client, SO_SNDTIMEO, 15);
        const bool accepted = scheduler.try_submit([client, &engine, &scheduler] {
            std::string request, output;
            if (read_request(client, request)) output = handle(engine, request, scheduler);
            else output = response(400, "{\"error\":{\"message\":\"Incomplete or oversized HTTP request\"}}", "Bad Request");
            send_all(client, output);
            nai::net::shutdown(client);
            nai::net::close(client);
        });
        if (!accepted) {
            const auto busy = response(503,
                "{\"error\":{\"message\":\"Server is at max_concurrent_requests; retry shortly\",\"type\":\"server_busy\"}}",
                "Service Unavailable", "Retry-After: 1\r\n");
            send_all(client, busy); nai::net::close(client);
        }
    }
    nai::net::close(server);
    nai::net::cleanup();
    return 0;
}

#pragma once
// POSIX socket primitives. NativeAI 3.2.0 is intentionally Linux-only.
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#include <string>

namespace nai::net {
using Socket = int;
inline constexpr Socket invalid_socket = -1;
inline bool initialize(std::string&) { return true; }
inline void cleanup() {}
inline void close(Socket socket) { if (socket != invalid_socket) ::close(socket); }
inline void shutdown(Socket socket) { if (socket != invalid_socket) ::shutdown(socket, SHUT_RDWR); }
inline bool interrupted() { return errno == EINTR; }
inline void set_reuse_address(Socket socket) {
    const int yes = 1;
    setsockopt(socket, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
}
inline void set_no_sigpipe(Socket socket) {
    (void)socket; // Linux send paths use MSG_NOSIGNAL.
}
inline void set_timeout(Socket socket, int option, int seconds) {
    timeval timeout{seconds, 0};
    setsockopt(socket, SOL_SOCKET, option, &timeout, sizeof(timeout));
}
inline ssize_t send_data(Socket socket, const char* data, std::size_t size, int flags = 0) {
    return ::send(socket, data, size, flags | MSG_NOSIGNAL);
}
inline ssize_t receive_data(Socket socket, char* data, std::size_t size, int flags = 0) {
    return ::recv(socket, data, size, flags);
}
inline int last_error() { return errno; }
}

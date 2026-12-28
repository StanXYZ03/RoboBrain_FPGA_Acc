#pragma once

#include "shard_link_pipeline.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <stdexcept>

namespace shard_link {

using Clock = std::chrono::steady_clock;
using shard_wire::Bytes;
constexpr size_t request_limit = 8 + shard_wire::max_batch_rows * shard_wire::row_request_bytes;
constexpr size_t reply_limit = shard_wire::max_batch_rows * shard_wire::row_reply_bytes;

class Socket {
public:
    explicit Socket(int fd) : fd_(fd) {
        if (fd_ < 0) throw std::runtime_error("socket creation or accept failed");
    }
    Socket(Socket &&other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    Socket(const Socket &) = delete;
    Socket &operator=(const Socket &) = delete;
    ~Socket() { if (fd_ >= 0) close(fd_); }
    int fd() const noexcept { return fd_; }
private:
    int fd_;
};

inline sockaddr_in ipv4(const char *address, uint16_t port) {
    sockaddr_in endpoint{};
    endpoint.sin_family = AF_INET;
    endpoint.sin_port = htons(port);
    if (!port || inet_pton(AF_INET, address, &endpoint.sin_addr) != 1 || endpoint.sin_addr.s_addr == INADDR_ANY) {
        throw std::invalid_argument("expected a specific board IPv4 address and port");
    }
    return endpoint;
}

inline void ready(int fd, short event, Clock::time_point deadline) {
    while (true) {
        const auto now = Clock::now();
        if (now >= deadline) throw std::runtime_error("board link deadline");
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        pollfd item{fd, event, 0};
        const int result = poll(&item, 1, int(std::min<int64_t>(remaining + 1, INT_MAX)));
        if (result < 0 && errno == EINTR) continue;
        if (result < 0 || (item.revents & POLLNVAL)) throw std::runtime_error("board link poll failed");
        if (result > 0) return;
    }
}

inline void set_low_latency(int fd) {
    const int enabled = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &enabled, sizeof(enabled))) {
        throw std::runtime_error("could not configure low-latency TCP for the board link");
    }
}

inline Socket connect_to(const sockaddr_in &remote, Clock::duration timeout) {
    Socket peer(socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
    if (connect(peer.fd(), reinterpret_cast<const sockaddr *>(&remote), sizeof(remote))) {
        if (errno != EINPROGRESS) throw std::runtime_error("could not connect to board endpoint");
        ready(peer.fd(), POLLOUT, Clock::now() + timeout);
        int error = 0;
        socklen_t length = sizeof(error);
        if (getsockopt(peer.fd(), SOL_SOCKET, SO_ERROR, &error, &length) || error) {
            throw std::runtime_error("board endpoint refused the connection");
        }
    }
    set_low_latency(peer.fd());
    return peer;
}

inline Socket accept_on(const sockaddr_in &local, Clock::duration timeout) {
    Socket listener(socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
    const int reuse = 1;
    if (setsockopt(listener.fd(), SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)) ||
        bind(listener.fd(), reinterpret_cast<const sockaddr *>(&local), sizeof(local)) || listen(listener.fd(), 1)) {
        throw std::runtime_error("could not listen on the requested board interface");
    }
    const auto deadline = Clock::now() + timeout;
    while (true) {
        ready(listener.fd(), POLLIN, deadline);
        const int accepted = accept4(listener.fd(), nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
        if (accepted >= 0) {
            Socket peer(accepted);
            set_low_latency(peer.fd());
            return peer;
        }
        if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) throw std::runtime_error("board link accept failed");
    }
}

inline bool receive_exact(int fd, uint8_t *data, size_t count, Clock::time_point deadline) {
    size_t offset = 0;
    while (offset < count) {
        ready(fd, POLLIN, deadline);
        const auto bytes = ::recv(fd, data + offset, count - offset, MSG_DONTWAIT);
        if (bytes > 0) offset += size_t(bytes);
        else if (bytes == 0 && offset == 0) return false;
        else if (bytes == 0 || (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)) {
            throw std::runtime_error("board link response truncated or disconnected");
        }
    }
    return true;
}

inline bool receive(int fd, Bytes &data, size_t limit, Clock::time_point deadline) {
    uint8_t length[4];
    if (!receive_exact(fd, length, sizeof(length), deadline)) return false;
    const size_t bytes = shard_wire::read32(length);
    if (!bytes || bytes > limit) throw std::runtime_error("board link frame exceeds the agreed maximum");
    data.resize(bytes);
    if (!receive_exact(fd, data.data(), bytes, deadline)) throw std::runtime_error("board link frame has no payload");
    return true;
}

inline void send(int fd, const Bytes &data, size_t limit, Clock::time_point deadline) {
    if (data.empty() || data.size() > limit) throw std::invalid_argument("invalid outbound frame size");
    uint8_t length[4];
    shard_wire::write32(length, uint32_t(data.size()));
    iovec spans[2] = {{length, sizeof(length)}, {const_cast<uint8_t *>(data.data()), data.size()}};
    msghdr message{};
    message.msg_iov = spans;
    message.msg_iovlen = 2;
    while (message.msg_iovlen) {
        ready(fd, POLLOUT, deadline);
        auto written = sendmsg(fd, &message, MSG_DONTWAIT | MSG_NOSIGNAL);
        if (written < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (written <= 0) throw std::runtime_error("board link request write failed");
        while (message.msg_iovlen && size_t(written) >= message.msg_iov->iov_len) {
            written -= message.msg_iov->iov_len;
            ++message.msg_iov;
            --message.msg_iovlen;
        }
        if (message.msg_iovlen) {
            message.msg_iov->iov_base = static_cast<uint8_t *>(message.msg_iov->iov_base) + written;
            message.msg_iov->iov_len -= size_t(written);
        }
    }
}

inline Bytes roundtrip(int fd, const Bytes &batch, Clock::duration timeout) {
    const auto deadline = Clock::now() + timeout;
    send(fd, batch, request_limit, deadline);
    Bytes result;
    if (!receive(fd, result, reply_limit, deadline)) throw std::runtime_error("board endpoint closed the connection");
    return result;
}

inline Bytes pipelined_roundtrip(int fd, const Bytes &batch, size_t chunk_rows, Clock::duration timeout) {
    const auto deadline = Clock::now() + timeout;
    const auto request = [&](const Bytes &data) { send(fd, data, request_limit, deadline); };
    const auto response = [&]() {
        Bytes result;
        if (!receive(fd, result, reply_limit, deadline)) throw std::runtime_error("board closed the link pipeline");
        return result;
    };
    return shard_pipeline::roundtrip(batch, chunk_rows, request, response);
}

} // namespace shard_link

#pragma once

#include "shard_link_pipeline.hpp"

#include <condition_variable>
#include <mutex>
#include <thread>

namespace shard_board_pipeline {

using namespace shard_wire;

// A batch has one reader and one writer. Their outstanding operations must finish
// before the request's socket callbacks and deadline go out of scope, including on error.
template<class Result>
class Worker {
public:
    Worker() = default;
    Worker(const Worker &) = delete;
    Worker &operator=(const Worker &) = delete;

    ~Worker() {
        {
            std::lock_guard<std::mutex> held(lock_);
            stopping_ = true;
        }
        ready_.notify_one();
        if (thread_.joinable()) thread_.join();
    }

    template<class Operation>
    std::future<Result> submit(Operation &&operation) {
        std::packaged_task<Result()> task(std::forward<Operation>(operation));
        auto result = task.get_future();
        {
            std::lock_guard<std::mutex> held(lock_);
            if (pending_.valid()) throw std::logic_error("worker already has a queued operation");
            if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
            pending_ = std::move(task);
        }
        ready_.notify_one();
        return result;
    }

private:
    void run() {
        std::unique_lock<std::mutex> held(lock_);
        for (;;) {
            ready_.wait(held, [this] { return pending_.valid() || stopping_; });
            if (!pending_.valid()) return;
            auto task = std::move(pending_);
            held.unlock();
            task();
            held.lock();
        }
    }

    std::mutex lock_;
    std::condition_variable ready_;
    bool stopping_ = false;
    std::packaged_task<Result()> pending_;
    std::thread thread_;
};

template<class Receive, class Compute, class Send>
void serve(const Bytes &envelope, Receive &&receive, Compute &&compute, Send &&send) {
    if (envelope.size() != shard_pipeline::envelope_bytes ||
        read32(envelope.data()) != shard_pipeline::pipeline_magic) {
        throw std::runtime_error("invalid link pipeline envelope");
    }
    const size_t total_rows = read32(envelope.data() + 4);
    const size_t chunk_rows = read32(envelope.data() + 8);
    if (!total_rows || total_rows > max_batch_rows || !chunk_rows || chunk_rows > max_batch_rows) {
        throw std::runtime_error("invalid link pipeline geometry");
    }
    auto request = receive();
    uint32_t first_tag = 0;
    Worker<Bytes> receive_worker;
    Worker<void> send_worker;
    std::future<void> previous_send;
    for (size_t start = 0; start < total_rows; start += chunk_rows) {
        const size_t rows = std::min(chunk_rows, total_rows - start);
        if (validate_batch(request) != rows) throw std::runtime_error("wrong link chunk request extent");
        const uint32_t tag = read32(request.data() + 16);
        if (start == 0) first_tag = tag;
        else if (tag != first_tag + uint32_t(start)) {
            throw std::runtime_error("out-of-order link request chunk");
        }

        std::future<Bytes> next_request;
        if (start + rows < total_rows) next_request = receive_worker.submit([&] { return receive(); });
        auto reply = compute(request);
        if (previous_send.valid()) previous_send.get();
        if (!next_request.valid()) {
            send(reply);
            return;
        }
        previous_send = send_worker.submit([&, reply = std::move(reply)] { send(reply); });
        request = next_request.get();
    }
}

} // namespace shard_board_pipeline

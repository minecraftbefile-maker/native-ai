#include "scheduler.hpp"

#include <condition_variable>
#include <mutex>
#include <utility>

namespace nai {

struct RequestScheduler::Worker {
    std::mutex mutex;
    std::condition_variable ready;
    std::function<void()> job;
    bool busy = false;
    bool stopping = false;
    std::thread thread;
};

RequestScheduler::RequestScheduler(std::size_t worker_count) {
    if (worker_count == 0) worker_count = 1;
    workers_.reserve(worker_count);
    for (std::size_t i = 0; i < worker_count; ++i) {
        auto worker = std::make_unique<Worker>();
        Worker* raw = worker.get();
        raw->thread = std::thread([this, raw] {
            for (;;) {
                std::function<void()> job;
                {
                    std::unique_lock lock(raw->mutex);
                    raw->ready.wait(lock, [&] { return raw->stopping || static_cast<bool>(raw->job); });
                    if (raw->stopping && !raw->job) return;
                    job = std::move(raw->job);
                }
                try { job(); } catch (...) { /* A request must not kill a worker. */ }
                {
                    std::lock_guard lock(raw->mutex);
                    completed_.fetch_add(1, std::memory_order_relaxed);
                    active_.fetch_sub(1, std::memory_order_release);
                    raw->busy = false;
                }
            }
        });
        workers_.push_back(std::move(worker));
    }
}

RequestScheduler::~RequestScheduler() {
    for (auto& worker : workers_) {
        {
            std::lock_guard lock(worker->mutex);
            worker->stopping = true;
        }
        worker->ready.notify_one();
    }
    for (auto& worker : workers_) {
        if (worker->thread.joinable()) worker->thread.join();
    }
}

bool RequestScheduler::try_submit(std::function<void()> job) {
    if (!job) {
        rejected_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    for (auto& worker : workers_) {
        std::unique_lock lock(worker->mutex);
        if (worker->busy || worker->stopping) continue;
        worker->busy = true;
        worker->job = std::move(job);
        const auto now = active_.fetch_add(1, std::memory_order_acq_rel) + 1;
        auto peak = peak_.load(std::memory_order_relaxed);
        while (now > peak && !peak_.compare_exchange_weak(peak, now,
                    std::memory_order_relaxed, std::memory_order_relaxed)) {}
        lock.unlock();
        worker->ready.notify_one();
        return true;
    }
    rejected_.fetch_add(1, std::memory_order_relaxed);
    return false;
}

SchedulerStats RequestScheduler::stats() const noexcept {
    return {active_.load(std::memory_order_acquire),
            peak_.load(std::memory_order_relaxed),
            completed_.load(std::memory_order_relaxed),
            rejected_.load(std::memory_order_relaxed),
            workers_.size()};
}

std::size_t RequestScheduler::worker_count() const noexcept { return workers_.size(); }

} // namespace nai

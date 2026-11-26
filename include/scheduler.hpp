#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

namespace nai {

struct SchedulerStats {
    std::size_t active = 0;
    std::size_t peak = 0;
    std::size_t completed = 0;
    std::size_t rejected = 0;
    std::size_t workers = 0;
};

// Fixed-size executor with no pending-job queue. A job is accepted only when
// an idle worker exists; otherwise try_submit() returns false immediately.
class RequestScheduler {
public:
    explicit RequestScheduler(std::size_t worker_count);
    ~RequestScheduler();

    RequestScheduler(const RequestScheduler&) = delete;
    RequestScheduler& operator=(const RequestScheduler&) = delete;

    bool try_submit(std::function<void()> job);
    SchedulerStats stats() const noexcept;
    std::size_t worker_count() const noexcept;

private:
    struct Worker;
    std::vector<std::unique_ptr<Worker>> workers_;
    std::atomic<std::size_t> active_{0};
    std::atomic<std::size_t> peak_{0};
    std::atomic<std::size_t> completed_{0};
    std::atomic<std::size_t> rejected_{0};
};

} // namespace nai

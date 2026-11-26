#include "scheduler.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <thread>

int main() {
    constexpr std::size_t slots = 10;
    nai::RequestScheduler scheduler(slots);
    std::mutex mutex;
    std::condition_variable cv;
    bool release = false;
    std::atomic<std::size_t> started{0};

    for (std::size_t i = 0; i < slots; ++i) {
        if (!scheduler.try_submit([&] {
            started.fetch_add(1, std::memory_order_relaxed);
            cv.notify_all();
            std::unique_lock lock(mutex);
            cv.wait(lock, [&] { return release; });
        })) {
            std::cerr << "FAIL: scheduler rejected one of its first ten jobs\n";
            return 1;
        }
    }

    {
        std::unique_lock lock(mutex);
        if (!cv.wait_for(lock, std::chrono::seconds(3), [&] { return started.load() == slots; })) {
            std::cerr << "FAIL: ten workers did not start concurrently\n";
            return 1;
        }
    }

    const bool eleventh_accepted = scheduler.try_submit([] {});
    auto during = scheduler.stats();
    if (eleventh_accepted || during.active != slots || during.peak != slots || during.rejected != 1) {
        std::cerr << "FAIL: saturation policy/stats mismatch\n";
        return 1;
    }

    {
        std::lock_guard lock(mutex);
        release = true;
    }
    cv.notify_all();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (scheduler.stats().completed != slots && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));

    auto after = scheduler.stats();
    if (after.active != 0 || after.completed != slots) {
        std::cerr << "FAIL: workers did not complete and become reusable\n";
        return 1;
    }
    if (!scheduler.try_submit([] {}) ) {
        std::cerr << "FAIL: idle worker slot was not reused\n";
        return 1;
    }
    const auto reuse_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (scheduler.stats().completed != slots + 1 && std::chrono::steady_clock::now() < reuse_deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));

    auto final = scheduler.stats();
    if (final.completed != slots + 1 || final.workers != slots) {
        std::cerr << "FAIL: worker pool reuse check failed\n";
        return 1;
    }

    std::cout << "PASS | fixed workers=" << final.workers
              << " | simultaneous_jobs=" << started.load()
              << " | peak_active=" << final.peak
              << " | rejected_without_queue=" << final.rejected
              << " | completed=" << final.completed << "\n";
    return 0;
}

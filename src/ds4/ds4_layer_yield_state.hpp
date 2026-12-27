// src/ds4/ds4_layer_yield_state.hpp - Pure C++ barrier and cooperative host-wait state machine
// for multi-GPU inter-layer prefill yield (MAYA_DS4_LAYER_YIELD).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace maya::ds4 {

struct LayerYieldBarrier {
    std::atomic<bool> req{false};
    std::mutex mu;
    std::condition_variable cv;
    std::vector<uint8_t> parked;

    void reset(size_t n_devs) {
        std::lock_guard<std::mutex> lk(mu);
        req.store(false, std::memory_order_release);
        parked.assign(n_devs, 0);
    }

    // Called by a device worker thread after syncing its GPU streams and Engram reader.
    // Returns false if aborted while waiting for release.
    template <typename AbortFn>
    bool park(int di, AbortFn&& is_aborted) {
        std::unique_lock<std::mutex> lk(mu);
        if (di < 0 || (size_t) di >= parked.size()) return !is_aborted();
        parked[(size_t) di] = 1;
        cv.notify_all();
        cv.wait(lk, [&] { return !req.load(std::memory_order_acquire) || is_aborted(); });
        parked[(size_t) di] = 0;
        cv.notify_all();
        return !is_aborted();
    }

    // Called by the coordinator thread when a round wants to run between layers.
    // Waits until every device is either parked at a layer boundary/wait or already idle.
    // Returns true if at least one device is parked (and not aborted).
    template <typename IdleFn, typename AbortFn>
    bool request_and_wait(IdleFn&& is_idle, AbortFn&& is_aborted) {
        req.store(true, std::memory_order_release);
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            if (is_aborted()) return false;
            bool ready = true;
            bool any_parked = false;
            for (size_t di = 0; di < parked.size(); ++di) {
                const bool p = parked[di] != 0;
                if (p) any_parked = true;
                if (!p && !is_idle(di)) ready = false;
            }
            if (ready) return any_parked;
            cv.wait_for(lk, std::chrono::milliseconds(2));
        }
    }

    // Releases all parked devices and waits until every device has left park()
    // so the coordinator cannot immediately re-request while a device is still waking.
    void release_and_wait() {
        std::unique_lock<std::mutex> lk(mu);
        req.store(false, std::memory_order_release);
        cv.notify_all();
        cv.wait(lk, [&] {
            for (uint8_t p : parked)
                if (p != 0) return false;
            return true;
        });
    }

    // Wakes any parked devices (e.g. on abort/error).
    void notify_all() {
        std::lock_guard<std::mutex> lk(mu);
        cv.notify_all();
    }
};

// Cooperative host-side flag wait for cross-GPU signals during a layer-yield run.
// Pauses cleanly via park_fn if req becomes true, and excludes parked duration from timeout_ms.
template <typename LoadFn, typename ParkFn, typename AbortFn, typename RelaxFn>
bool ly_cooperative_wait(LoadFn&& load_flag, int n, int stride, unsigned seq,
                         const std::atomic<bool>& req, int64_t timeout_ms,
                         ParkFn&& park_fn, AbortFn&& is_aborted, RelaxFn&& relax_fn,
                         bool& timed_out) {
    timed_out = false;
    if (n <= 0) return !is_aborted();
    for (int i = 0; i < n; ++i) {
        int spins = 0;
        int64_t waited_ms = 0;
        bool have_clock = false;
        std::chrono::steady_clock::time_point last_tp{};
        while ((int) (load_flag(i * stride) - seq) < 0) {
            if (is_aborted()) return false;
            if (req.load(std::memory_order_acquire)) {
                if (!park_fn()) return false;
                spins = 0;
                have_clock = false;
                continue;
            }
            if (++spins > 200) {
                if (timeout_ms > 0) {
                    const auto now = std::chrono::steady_clock::now();
                    if (!have_clock) {
                        last_tp = now;
                        have_clock = true;
                    } else {
                        waited_ms += std::chrono::duration_cast<std::chrono::milliseconds>(now - last_tp).count();
                        last_tp = now;
                        if (waited_ms >= timeout_ms) {
                            if ((int) (load_flag(i * stride) - seq) >= 0) break;
                            timed_out = true;
                            return false;
                        }
                    }
                }
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            } else {
                relax_fn();
            }
        }
    }
    return !is_aborted();
}

}  // namespace maya::ds4

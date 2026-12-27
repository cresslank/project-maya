// tests/ds4_layer_yield_test.cpp - Unit tests for multi-GPU layer-yield barrier and cooperative flag wait.
#include "ds4_layer_yield_state.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <thread>

using maya::ds4::LayerYieldBarrier;
using maya::ds4::ly_cooperative_wait;

static void test_one_idle_one_parked() {
    LayerYieldBarrier b;
    b.reset(2);
    std::atomic<bool> idle0{false}, idle1{false}, aborted{false};
    std::atomic<bool> d1_resumed{false};
    std::atomic<int> rounds{0};

    // Device 0 finishes early (exits before pausing).
    std::thread t0([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        idle0.store(true, std::memory_order_release);
    });
    // Device 1 parks after 15 ms.
    std::thread t1([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
        const bool ok = b.park(1, [&] { return aborted.load(std::memory_order_acquire); });
        assert(ok);
        d1_resumed.store(true, std::memory_order_release);
        idle1.store(true, std::memory_order_release);
    });

    const bool any = b.request_and_wait(
        [&](size_t di) { return (di == 0 ? idle0 : idle1).load(std::memory_order_acquire); },
        [&] { return aborted.load(std::memory_order_acquire); });
    assert(any);
    assert(!d1_resumed.load(std::memory_order_acquire));
    rounds.fetch_add(1);
    b.release_and_wait();

    t0.join();
    t1.join();
    assert(d1_resumed.load(std::memory_order_acquire));
    assert(rounds.load() == 1);
}

static void test_both_idle_no_park() {
    LayerYieldBarrier b;
    b.reset(2);
    std::atomic<bool> aborted{false};
    const bool any = b.request_and_wait([&](size_t) { return true; },
                                        [&] { return aborted.load(std::memory_order_acquire); });
    assert(!any);
    b.release_and_wait();
}

static void test_cooperative_wait_parks_without_deadlock() {
    LayerYieldBarrier b;
    b.reset(2);
    std::atomic<unsigned> flag{0};
    std::atomic<bool> aborted{false}, idle0{false}, idle1{false};
    std::atomic<int> park_count{0};
    std::atomic<bool> wait_done{false}, wait_ok{false};

    // Device 0 parks inside its own layer loop, then sets the flag after resume.
    std::thread t0([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const bool ok = b.park(0, [&] { return aborted.load(std::memory_order_acquire); });
        assert(ok);
        flag.store(7u, std::memory_order_release);
        idle0.store(true, std::memory_order_release);
    });
    // Device 1 is cooperatively waiting for flag >= 7; must park instead of deadlocking.
    std::thread t1([&] {
        bool to = false;
        const bool ok = ly_cooperative_wait(
            [&](int off) { return (off == 0 ? flag.load(std::memory_order_acquire) : 0u); },
            1, 32, 7u, b.req, 5000,
            [&] {
                park_count.fetch_add(1, std::memory_order_relaxed);
                return b.park(1, [&] { return aborted.load(std::memory_order_acquire); });
            },
            [&] { return aborted.load(std::memory_order_acquire); },
            [] { std::this_thread::yield(); },
            to);
        assert(!to);
        wait_ok.store(ok, std::memory_order_release);
        wait_done.store(true, std::memory_order_release);
        idle1.store(true, std::memory_order_release);
    });

    const bool any = b.request_and_wait(
        [&](size_t di) { return (di == 0 ? idle0 : idle1).load(std::memory_order_acquire); },
        [&] { return aborted.load(std::memory_order_acquire); });
    assert(any);
    assert(!wait_done.load(std::memory_order_acquire));
    b.release_and_wait();

    t0.join();
    t1.join();
    assert(wait_ok.load(std::memory_order_acquire));
    assert(park_count.load() >= 1);
}

static void test_abort_wakes_parked() {
    LayerYieldBarrier b;
    b.reset(2);
    std::atomic<bool> aborted{false};
    std::atomic<bool> park_res{true};

    b.req.store(true, std::memory_order_release);
    std::thread t0([&] {
        park_res.store(b.park(0, [&] { return aborted.load(std::memory_order_acquire); }), std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    aborted.store(true, std::memory_order_release);
    b.notify_all();
    t0.join();
    assert(!park_res.load(std::memory_order_acquire));
}

int main() {
    test_one_idle_one_parked();
    test_both_idle_no_park();
    test_cooperative_wait_parks_without_deadlock();
    test_abort_wakes_parked();
    std::printf("ds4_layer_yield_test: ok\n");
    return 0;
}

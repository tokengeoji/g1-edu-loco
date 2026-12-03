// Author: Codex (IIC)
// HG SDK2 topics for the Unitree RL Lab controller in the isolated MuJoCo world.
#include <unitree/dds_wrapper/common/crc.h>
#include <unitree/dds_wrapper/common/unitree_joystick.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace {
using LowCmd = unitree_hg::msg::dds_::LowCmd_;
using LowState = unitree_hg::msg::dds_::LowState_;
using Clock = std::chrono::steady_clock;
using namespace unitree::robot;
constexpr size_t motors = 29;

template <typename Message>
uint32_t crc(const Message& message) {
    // Match the host-word layout checked by the G1 SDK and avoid aliasing the IDL object.
    static_assert(sizeof(Message) % sizeof(uint32_t) == 0);
    std::array<uint32_t, sizeof(Message) / sizeof(uint32_t) - 1> words;
    std::memcpy(words.data(), &message, sizeof(words));
    return crc32_core(words.data(), words.size());
}

class Bridge {
 public:
    Bridge() {
        publisher.InitChannel();
        subscriber.InitChannel([this](const void* raw) {
            const auto& cmd = *static_cast<const LowCmd*>(raw);
            if (cmd.mode_machine() != 5 || cmd.crc() != crc(cmd)) return;
            std::array<float, 5 * motors> next;
            for (size_t i = 0; i < motors; ++i) {
                const auto& motor = cmd.motor_cmd()[i];
                next[i] = motor.q();
                next[motors+i] = motor.dq();
                next[2*motors+i] = motor.kp();
                next[3*motors+i] = motor.kd();
                next[4*motors+i] = motor.tau();
            }
            if (!std::all_of(next.begin(), next.end(), [](float x){ return std::isfinite(x); })) return;
            std::lock_guard<std::mutex> lock(mutex);
            targets = next;
            received = Clock::now();
        });
    }

    void publish(double time, const double* measured, uint16_t buttons, float vx, float vy, float wz) {
        LowState low{};
        low.mode_machine(5);
        low.tick(static_cast<uint32_t>(std::llround(time * 1000)));
        for (size_t i = 0; i < motors; ++i) {
            auto& motor = low.motor_state()[i];
            motor.q(measured[i]);
            motor.dq(measured[motors+i]);
            motor.tau_est(measured[2*motors+i]);
        }
        const double* rot = measured + 3*motors;
        auto& imu = low.imu_state();
        std::copy_n(rot, 4, imu.quaternion().begin());
        std::copy_n(rot + 4, 3, imu.gyroscope().begin());
        std::copy_n(rot + 7, 3, imu.accelerometer().begin());
        const auto [w, x, y, z] = imu.quaternion();
        imu.rpy({std::atan2(2*(w*x+y*z), 1-2*(x*x+y*y)), std::asin(std::clamp(2*(w*y-z*x), -1.f, 1.f)),
                 std::atan2(2*(w*z+x*y), 1-2*(y*y+z*z))});

        unitree::common::REMOTE_DATA_RX remote{};
        remote.RF_RX.head[0] = 0xfe;
        remote.RF_RX.head[1] = 0xef;
        remote.RF_RX.btn.value = buttons;
        // velocity_commands uses (ly, -lx, -rx), including the SDK's normal joystick filtering.
        remote.RF_RX.ly = vx;
        remote.RF_RX.lx = -vy;
        remote.RF_RX.rx = -wz;
        std::memcpy(low.wireless_remote().data(), &remote, sizeof(remote));
        low.crc(crc(low));
        publisher.Write(low);
    }

    bool read(float* result) {
        std::lock_guard<std::mutex> lock(mutex);
        if (received == Clock::time_point{} || Clock::now() - received > std::chrono::milliseconds(250))
            return false;
        std::copy(targets.begin(), targets.end(), result);
        return true;
    }

 private:
    std::mutex mutex;
    std::array<float, 5 * motors> targets{};
    Clock::time_point received{};
    ChannelPublisher<LowState> publisher{"rt/lowstate"};
    ChannelSubscriber<LowCmd> subscriber{"rt/lowcmd"};
};
} // namespace

extern "C" {
void* g1_public_open(char* error, size_t size) {
    try {
        ChannelFactory::Instance()->Init(0, "lo");
        return new Bridge;
    } catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
        return nullptr;
    }
}
int g1_public_publish(Bridge* bridge, double time, const double* measured, uint16_t buttons,
                      float vx, float vy, float wz, char* error, size_t size) {
    try {
        bridge->publish(time, measured, buttons, vx, vy, wz);
        return 1;
    } catch (const std::exception& e) {
        std::snprintf(error, size, "%s", e.what());
        return 0;
    }
}
int g1_public_read(Bridge* bridge, float* output) { return bridge->read(output); }
void g1_public_close(Bridge* bridge) { delete bridge; }
}

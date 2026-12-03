// Author: Codex (IIC)
// Unitree SDK2 endpoints for the isolated G1 EDU MuJoCo world.
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/b2/robot_state/robot_state_api.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/g1/loco/g1_loco_api.hpp>
#include <unitree/robot/internal/internal_error.hpp>
#include <unitree/robot/server/server.hpp>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace {
namespace json = unitree::common;
namespace rpc = unitree::robot;
namespace loco = unitree::robot::g1;
namespace state = unitree::robot::b2;
using namespace std::chrono;
using LowState = unitree_hg::msg::dds_::LowState_;
using Odom = unitree_go::msg::dds_::SportModeState_;

struct Socket {
    int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    ~Socket() { if (fd >= 0) close(fd); }
};

class Rejected : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

class World {
 public:
    World() {
        const auto* setting = std::getenv("G1_EDU_SIM_SOCKET");
        const std::string name = setting ? setting : "g1-edu-29-" + std::to_string(getuid());
        if (name.empty() || name.size() >= sizeof(address_.sun_path))
            throw std::invalid_argument("Invalid G1_EDU_SIM_SOCKET name");
        address_.sun_family = AF_UNIX;
        std::memcpy(address_.sun_path + 1, name.data(), name.size());
        length_ = offsetof(sockaddr_un, sun_path) + 1 + name.size();
    }

    json::Any request(const json::JsonMap& command) const {
        Socket socket;
        sockaddr local{};  // Linux autobinds a unique abstract datagram return address.
        local.sa_family = AF_UNIX;
        timeval timeout{0, 350000};  // PC2's native client times out at 500 ms.
        if (socket.fd < 0 || setsockopt(socket.fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
            setsockopt(socket.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
            bind(socket.fd, &local, sizeof(sa_family_t)) ||
            connect(socket.fd, reinterpret_cast<const sockaddr*>(&address_), length_))
            throw std::system_error(errno, std::generic_category(), "MuJoCo connection");
        const auto packet = json::ToJsonString(json::Any(command));
        if (send(socket.fd, packet.data(), packet.size(), MSG_NOSIGNAL) < 0)
            throw std::system_error(errno, std::generic_category(), "MuJoCo request");
        char buf[65536];
        const auto size = recv(socket.fd, buf, sizeof(buf), 0);
        if (size < 0) throw std::system_error(errno, std::generic_category(), "MuJoCo reply");
        const auto reply = json::AnyCast<json::JsonMap>(json::FromJsonString(std::string(buf, size)));
        const auto error = reply.find("error");
        if (error != reply.end()) throw Rejected(json::AnyCast<std::string>(error->second));
        return reply.at("result");
    }

 private:
    sockaddr_un address_{};
    socklen_t length_{};
};

bool uses_public_controller() {
    const auto* flag = std::getenv("G1_SIM_PUBLIC_DDS");
    return flag && std::string(flag) == "1";
}

class SimSport final : public rpc::Server {
 public:
    explicit SimSport(const World& world) : Server(loco::LOCO_SERVICE_NAME), world_(world) {}
    void Init() override {
        SetApiVersion(loco::LOCO_API_VERSION);
        for (auto id : {loco::ROBOT_API_ID_LOCO_GET_FSM_ID, loco::ROBOT_API_ID_LOCO_GET_FSM_MODE,
                        loco::ROBOT_API_ID_LOCO_GET_BALANCE_MODE, loco::ROBOT_API_ID_LOCO_SET_FSM_ID,
                        loco::ROBOT_API_ID_LOCO_SET_BALANCE_MODE, loco::ROBOT_API_ID_LOCO_SET_VELOCITY}) {
            if (uses_public_controller() && (id == loco::ROBOT_API_ID_LOCO_GET_BALANCE_MODE ||
                                             id == loco::ROBOT_API_ID_LOCO_SET_BALANCE_MODE)) continue;
            RegistHandler(id, [this, id](const std::string& input, std::string& output) {
                return handle(id, input, output);
            });
        }
    }
 private:
    const World& world_;
    int handle(int id, const std::string& input, std::string& output) {
        const bool read = id == loco::ROBOT_API_ID_LOCO_GET_FSM_ID || id == loco::ROBOT_API_ID_LOCO_GET_FSM_MODE ||
                          id == loco::ROBOT_API_ID_LOCO_GET_BALANCE_MODE;
        json::JsonMap cmd{{"action", "status"}};
        if (!read) {
            try {
                const auto args = json::AnyCast<json::JsonMap>(json::FromJsonString(input));
                if (id == loco::ROBOT_API_ID_LOCO_SET_VELOCITY)
                    cmd = {{"action", "move"}, {"velocity", args.at("velocity")}, {"duration", args.at("duration")}};
                else if (id == loco::ROBOT_API_ID_LOCO_SET_FSM_ID)
                    cmd = {{"action", "set_fsm"}, {"fsm_id", args.at("data")}};
                else
                    cmd = {{"action", "set_balance"}, {"balance_mode", args.at("data")}};
                const auto deadline = steady_clock::now() + milliseconds(350);
                cmd["expires_monotonic_ns"] = duration_cast<nanoseconds>(deadline.time_since_epoch()).count();
            } catch (const std::exception&) {
                return rpc::UT_ROBOT_ERR_SERVER_API_PARAMETER;
            }
        }
        try {
            const auto result = world_.request(cmd);
            if (read) {
                const auto& status = json::AnyCast<json::JsonMap>(result);
                const auto* field = id == loco::ROBOT_API_ID_LOCO_GET_FSM_ID ? "fsm_id" :
                                    id == loco::ROBOT_API_ID_LOCO_GET_FSM_MODE ? "fsm_mode" : "balance_mode";
                output = json::ToJsonString(json::Any(json::JsonMap{{"data", status.at(field)}}));
            }
            return rpc::UT_ROBOT_OK;
        } catch (const Rejected& e) {
            std::cerr << "MuJoCo rejected SDK API " << id << ": " << e.what() << '\n';
            return rpc::UT_ROBOT_ERR_SERVER_API_PARAMETER;
        } catch (const std::exception& e) {
            std::cerr << "MuJoCo SDK API " << id << ": " << e.what() << '\n';
            return rpc::UT_ROBOT_ERR_SERVER_INTERNAL;
        }
    }
};

class SimRobotState final : public rpc::Server {
 public:
    SimRobotState() : Server(state::ROBOT_STATE_SERVICE_NAME) {}
    void Init() override {
        SetApiVersion(state::ROBOT_STATE_API_VERSION);
        RegistHandler(state::ROBOT_STATE_API_ID_SERVICE_LIST, [](const std::string&, std::string& output) {
            output = R"([{"name":"ai_sport","status":1,"protect":0}])";
            return rpc::UT_ROBOT_OK;
        });
        RegistHandler(state::ROBOT_STATE_API_ID_GET_PKG_VERSION, [](const std::string&, std::string& output) {
            output = R"({"packageVersion":"MuJoCo simulation","moduleVersionMap":{"ai_sport":"simulated"}})";
            return rpc::UT_ROBOT_OK;
        });
    }
};

template <typename T>
T number(const json::JsonMap& sample, const char* key) {
    T value{};
    json::FromJson(sample.at(key), value);
    return value;
}

template <size_t N>
std::array<float, N> floats(const json::JsonMap& sample, const char* key) {
    const auto& elements = json::AnyCast<json::JsonArray>(sample.at(key));
    if (elements.size() != N) throw std::runtime_error(std::string("Invalid sample field ") + key);
    std::array<float, N> values;
    for (size_t i = 0; i < N; ++i) json::FromJson(elements[i], values[i]);
    return values;
}

uint32_t lowstate_crc(const LowState& low) {
    // Unitree SDK2 example/g1/low_level/g1_ankle_swing_example.cpp checks host-order words.
    static_assert(sizeof(low) % 4 == 0);
    uint32_t crc = 0xffffffffu;
    const auto* bytes = reinterpret_cast<const unsigned char*>(&low);
    for (size_t offset = 0; offset < sizeof(low) - 4; offset += 4) {
        uint32_t word;
        std::memcpy(&word, bytes + offset, sizeof(word));
        crc ^= word;
        for (int i = 0; i < 32; ++i)
            crc = (crc << 1) ^ ((crc >> 31) ? 0x04c11db7u : 0u);
    }
    return crc;
}

class Telemetry {
 public:
    Telemetry() {
        public_controller_ = uses_public_controller();
        if (!public_controller_) low_pub_.InitChannel();
        odom_pub_.InitChannel();
    }
    void publish(const json::JsonMap& sample) {
        const auto stamp = number<int64_t>(sample, "stamp_ns");
        if (stamp == last_stamp_) return;
        LowState low{};
        Odom odom{};
        low.mode_machine(5);  // G1 EDU 29 DoF, three waist motors (Unitree's G1 model table).
        low.tick(static_cast<uint32_t>(std::llround(number<double>(sample, "time_s") * 1000)));
        const auto q = floats<29>(sample, "q");
        const auto dq = floats<29>(sample, "dq");
        const auto tau = floats<29>(sample, "tau");
        for (size_t i = 0; i < q.size(); ++i) {
            auto& motor = low.motor_state()[i];
            motor.q(q[i]);
            motor.dq(dq[i]);
            motor.tau_est(tau[i]);
        }
        auto& imu = low.imu_state();
        imu.quaternion(floats<4>(sample, "quaternion"));
        imu.gyroscope(floats<3>(sample, "gyroscope"));
        imu.accelerometer(floats<3>(sample, "accelerometer"));
        const auto [w, x, y, z] = imu.quaternion();
        imu.rpy({std::atan2(2*(w*x+y*z), 1-2*(x*x+y*y)), std::asin(std::clamp(2*(w*y-z*x), -1.f, 1.f)),
                 std::atan2(2*(w*z+x*y), 1-2*(y*y+z*z))});
        if (!public_controller_) low.crc(lowstate_crc(low));
        odom.stamp().sec(stamp / 1000000000);
        odom.stamp().nanosec(stamp % 1000000000);
        odom.imu_state().quaternion(imu.quaternion());
        odom.imu_state().gyroscope(imu.gyroscope());
        odom.imu_state().accelerometer(imu.accelerometer());
        odom.imu_state().rpy(imu.rpy());
        odom.position(floats<3>(sample, "pelvis_xyz_m"));
        odom.velocity(floats<3>(sample, "velocity_world_m_s"));
        odom.yaw_speed(number<float>(sample, "yaw_speed_rad_s"));
        if (!public_controller_) low_pub_.Write(low);
        odom_pub_.Write(odom);
        last_stamp_ = stamp;
    }
 private:
    bool public_controller_ = false;
    rpc::ChannelPublisher<LowState> low_pub_{"rt/lowstate"};
    rpc::ChannelPublisher<Odom> odom_pub_{"rt/odommodestate"};
    int64_t last_stamp_ = -1;
};
}  // namespace

int main() {
    try {
        rpc::ChannelFactory::Instance()->Init(0, "lo");
        World world;
        SimSport sport(world);
        SimRobotState robot_state;
        sport.Init();
        sport.Start();
        robot_state.Init();
        robot_state.Start();
        Telemetry telemetry;
        std::cout << "G1 MuJoCo SDK2 sport, robot_state, LowState and odometry (lo, domain 0)" << std::endl;
        bool failed = false;
        for (;;) {
            const auto next = steady_clock::now() + milliseconds(20);
            try {
                auto sample = world.request({{"action", "lowstate"}});
                telemetry.publish(json::AnyCast<json::JsonMap>(sample));
                failed = false;
            } catch (const std::exception& e) {
                if (!failed) std::cerr << "MuJoCo telemetry: " << e.what() << '\n';
                failed = true;
                std::this_thread::sleep_for(milliseconds(100));
            }
            std::this_thread::sleep_until(next);
        }
    } catch (const std::exception& e) {
        std::cerr << "MuJoCo SDK2 server: " << e.what() << '\n';
        return 1;
    }
}

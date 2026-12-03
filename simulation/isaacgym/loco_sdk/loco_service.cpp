// Author: Codex (IIC)
// The isolated simulator is the SDK2 "sport" server. Only its world owns FSM and velocity.
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/g1/loco/g1_loco_api.hpp>
#include <unitree/robot/internal/internal_error.hpp>
#include <unitree/robot/server/server.hpp>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
namespace json = unitree::common;
namespace rpc = unitree::robot;
namespace loco = unitree::robot::g1;
using namespace std::chrono;

class WorldConnection {
 public:
    WorldConnection() : fd_(socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0)) {}
    ~WorldConnection() { if (fd_ >= 0) close(fd_); }
    WorldConnection(const WorldConnection&) = delete;
    WorldConnection& operator=(const WorldConnection&) = delete;

    json::JsonMap request(const std::string& path, const json::JsonMap& command) {
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if (path.size() >= sizeof(address.sun_path)) throw std::runtime_error("World socket path too long");
        std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
        timeval timeout{0, 400000};  // Inside the operator client's 500 ms RPC timeout.
        if (fd_ < 0 || setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
                setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
                connect(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address))) {
            throw std::runtime_error("World socket unavailable");
        }
        std::string packet = json::ToJsonString(json::Any(command)) + "\n";
        for (size_t offset = 0; offset < packet.size();) {
            auto size = send(fd_, packet.data() + offset, packet.size() - offset, MSG_NOSIGNAL);
            if (size <= 0) throw std::runtime_error("Could not send world command");
            offset += size;
        }
        std::string reply;
        char buf[4096];
        while (reply.size() < 65536) {
            auto size = recv(fd_, buf, sizeof(buf), 0);
            if (size <= 0) break;
            reply.append(buf, size);
            if (reply.back() == '\n') return json::AnyCast<json::JsonMap>(json::FromJsonString(reply));
        }
        throw std::runtime_error("Incomplete world response");
    }
 private:
    int fd_;
};

class SimSport final : public rpc::Server {
 public:
    explicit SimSport(std::string path) : Server(loco::LOCO_SERVICE_NAME), path_(std::move(path)) {}

    void Init() override {
        SetApiVersion(loco::LOCO_API_VERSION);
        for (auto id : {loco::ROBOT_API_ID_LOCO_GET_FSM_ID, loco::ROBOT_API_ID_LOCO_SET_FSM_ID,
                        loco::ROBOT_API_ID_LOCO_SET_BALANCE_MODE, loco::ROBOT_API_ID_LOCO_SET_VELOCITY}) {
            RegistHandler(id, [this, id](const std::string& parameter, std::string& data) {
                return handle(id, parameter, data);
            });
        }
    }
 private:
    int handle(int id, const std::string& parameter, std::string& data) {
        json::JsonMap command;
        const bool reading = id == loco::ROBOT_API_ID_LOCO_GET_FSM_ID;
        try {
            if (reading) {
                command["command"] = std::string("status");
            } else {
                auto args = json::AnyCast<json::JsonMap>(json::FromJsonString(parameter));
                if (id == loco::ROBOT_API_ID_LOCO_SET_VELOCITY) {
                    const auto velocity = json::AnyCast<json::JsonArray>(args.at("velocity"));
                    if (velocity.size() != 3) return rpc::UT_ROBOT_ERR_SERVER_API_PARAMETER;
                    command = {{"command", std::string("set_velocity")}, {"vx", velocity[0]}, {"vy", velocity[1]},
                               {"yaw", velocity[2]}, {"duration", args.at("duration")}};
                } else {
                    const bool fsm = id == loco::ROBOT_API_ID_LOCO_SET_FSM_ID;
                    command = {{"command", std::string(fsm ? "set_fsm_id" : "set_balance_mode")},
                               {fsm ? "fsm_id" : "balance_mode", args.at("data")}};
                }
                // A request queued during scene replacement must not move the new scene after a timeout.
                const auto deadline = steady_clock::now() + milliseconds(350);
                command["expires_monotonic_ns"] = duration_cast<nanoseconds>(deadline.time_since_epoch()).count();
            }
        } catch (const std::exception&) {
            return rpc::UT_ROBOT_ERR_SERVER_API_PARAMETER;
        }
        try {
            auto reply = WorldConnection().request(path_, command);
            if (!json::AnyCast<bool>(reply.at("ok"))) {
                std::cerr << "Isaac Gym rejected SDK request " << id << ": "
                          << json::AnyCast<std::string>(reply.at("error")) << '\n';
                return rpc::UT_ROBOT_ERR_SERVER_API_PARAMETER;
            }
            if (reading) {
                const auto status = json::AnyCast<json::JsonMap>(reply.at("result"));
                const auto& fsm = status.at("fsm_id");
                if (!json::IsInteger(fsm)) throw std::runtime_error("Missing world FSM");
                data = json::ToJsonString(json::Any(json::JsonMap{{"data", fsm}}));
            }
            return rpc::UT_ROBOT_OK;
        } catch (const std::exception& error) {
            std::cerr << "Isaac Gym RPC " << id << ": " << error.what() << '\n';
            return rpc::UT_ROBOT_ERR_SERVER_INTERNAL;
        }
    }
    const std::string path_;
};
}  // namespace

int main() {
    const char* path = std::getenv("G1_SIM_SOCKET");
    if (!path || !*path) {
        std::cerr << "Set G1_SIM_SOCKET to the Isaac Gym control socket\n";
        return 1;
    }
    try {
        rpc::ChannelFactory::Instance()->Init(0, "eth0");  // Compose's internal-only simulation network.
        SimSport service(path);
        service.Init();
        service.Start();
        std::cout << "Isaac Gym SDK2 sport service ready (eth0, domain 0)" << std::endl;
        for (;;) pause();
    } catch (const std::exception& error) {
        std::cerr << "Isaac Gym SDK2 sport service: " << error.what() << '\n';
        return 1;
    }
}

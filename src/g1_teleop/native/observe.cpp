// Author: Codex (IIC)
// Shared G1 state reader. DDS callbacks never enter the Python interpreter.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>

#include <unitree/dds_wrapper/common/crc.h>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace {
using unitree_hg::msg::dds_::IMUState_;
using unitree_hg::msg::dds_::LowState_;
using unitree::robot::ChannelSubscriber;
#ifdef G1_USERCTRL
constexpr char capsule_name[] = "_g1_userctrl.Subscription";
#else
constexpr char capsule_name[] = "_g1_observe.Subscription";
#endif
constexpr size_t joints = 29;
static_assert(sizeof(float) == 4 && std::is_trivially_copyable_v<LowState_>);
static_assert(sizeof(LowState_) % sizeof(uint32_t) == 0);

unsigned long long monotonic_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

struct Samples {
    std::mutex lock;
    unsigned long long low_ns = 0, imu_ns = 0;
    LowState_ low;
    IMUState_ imu;
};

struct Subscription {
    // A callback in flight owns its sample store independently of the capsule.
    std::shared_ptr<Samples> latest = std::make_shared<Samples>();
    ChannelSubscriber<LowState_> low{"rt/lowstate"};
    ChannelSubscriber<IMUState_> imu{"rt/secondary_imu"};

    Subscription() {
        low.InitChannel([s = latest](const void* message) {
            const auto now = monotonic_ns();
            std::lock_guard<std::mutex> guard(s->lock);
            std::memcpy(&s->low, message, sizeof(s->low));
            s->low_ns = now;
        });
        imu.InitChannel([s = latest](const void* message) {
            const auto now = monotonic_ns();
            std::lock_guard<std::mutex> guard(s->lock);
            s->imu = *static_cast<const IMUState_*>(message);
            s->imu_ns = now;
        });
    }

    ~Subscription() {
        imu.CloseChannel();
        low.CloseChannel();
    }
};

void destroy(PyObject* capsule) {
    delete static_cast<Subscription*>(PyCapsule_GetPointer(capsule, capsule_name));
}

PyObject* subscribe(PyObject*, PyObject* args) {
    int domain;
    const char* interface;
    if (!PyArg_ParseTuple(args, "is:subscribe", &domain, &interface)) return nullptr;
    try {
        unitree::robot::ChannelFactory::Instance()->Init(domain, interface);
        auto sub = std::make_unique<Subscription>();
        PyObject* capsule = PyCapsule_New(sub.get(), capsule_name, destroy);
        if (capsule) sub.release();
        return capsule;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "G1 DDS subscription failed");
    }
    return nullptr;
}

PyObject* snapshot(PyObject*, PyObject* capsule) {
    auto* sub = static_cast<Subscription*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!sub) return nullptr;
    try {
        unsigned long long low_ns, imu_ns;
        LowState_ low;
        IMUState_ imu;
        {
            auto& s = *sub->latest;
            std::lock_guard<std::mutex> guard(s.lock);
            if (!s.low_ns || !s.imu_ns) Py_RETURN_NONE;
            low_ns = s.low_ns;
            imu_ns = s.imu_ns;
            std::memcpy(&low, &s.low, sizeof(low));
            imu = s.imu;
        }
        // Match the SDK's G1 example, excluding the final CRC word.
        std::array<uint32_t, sizeof(low) / sizeof(uint32_t)> words;
        std::memcpy(words.data(), &low, sizeof(low));
        if (crc32_core(words.data(), words.size() - 1) != low.crc())
            throw std::runtime_error("LowState CRC 불일치");
        if (low.mode_pr() != 0 || low.mode_machine() != 5)
            throw std::runtime_error("G1 29축 PR 모드 미확인");
        std::array<float, 3*joints + 7> values;
        for (size_t i = 0; i < joints; ++i) {
            const auto& m = low.motor_state()[i];
            if (m.temperature()[0] >= 80 || m.temperature()[1] >= 80)
                throw std::runtime_error("랩 모터 온도 경보");
            values[i] = m.q();
            values[joints+i] = m.dq();
            values[2*joints+i] = m.tau_est();
        }
        auto end = std::copy(imu.quaternion().begin(), imu.quaternion().end(), values.begin() + 3*joints);
        std::copy(imu.gyroscope().begin(), imu.gyroscope().end(), end);
        for (float v : values)
            if (!std::isfinite(v)) throw std::runtime_error("관절 또는 몸통 IMU 수신 오류");
#ifdef G1_USERCTRL
        std::array<uint8_t, joints> modes;
        std::array<uint32_t, joints> statuses;
        for (size_t i = 0; i < joints; ++i) {
            modes[i] = low.motor_state()[i].mode();
            statuses[i] = low.motor_state()[i].motorstate();
        }
        return Py_BuildValue("(KKIIy#iiy#y#)", low_ns, imu_ns, low.tick(), low.crc(),
                             reinterpret_cast<const char*>(values.data()), Py_ssize_t(sizeof(values)),
                             low.mode_pr(), low.mode_machine(),
                             reinterpret_cast<const char*>(modes.data()), Py_ssize_t(modes.size()),
                             reinterpret_cast<const char*>(statuses.data()), Py_ssize_t(sizeof(statuses)));
#else
        return Py_BuildValue("(KKIIy#)", low_ns, imu_ns, low.tick(), low.crc(),
                             reinterpret_cast<const char*>(values.data()), Py_ssize_t(sizeof(values)));
#endif
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "G1 DDS snapshot failed");
    }
    return nullptr;
}

PyMethodDef methods[] = {
    {"subscribe", subscribe, METH_VARARGS, "Subscribe to HG LowState and torso IMU."},
    {"snapshot", snapshot, METH_O, "Return the latest validated sample pair or None."},
    {nullptr, nullptr, 0, nullptr}
};
}  // namespace

#ifdef G1_USERCTRL
// Build both halves into the same DSO so the static SDK has one ChannelFactory.
extern PyMethodDef output_methods[];
PyMODINIT_FUNC PyInit__g1_userctrl() {
    static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_g1_userctrl", nullptr, -1, methods};
    PyObject* m = PyModule_Create(&module);
    if (m && PyModule_AddFunctions(m, output_methods) < 0) {
        Py_DECREF(m);
        return nullptr;
    }
    return m;
}
#else
PyMODINIT_FUNC PyInit__g1_observe() {
    static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_g1_observe", nullptr, -1, methods};
    return PyModule_Create(&module);
}
#endif

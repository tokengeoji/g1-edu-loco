// Author: Codex (IIC)
// SDK2 HG UserCtrl for the 29-axis WalkRun handoff. Only write() publishes.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>

#include <unitree/dds_wrapper/common/crc.h>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>

namespace {
using unitree_hg::msg::dds_::LowCmd_;
using unitree::robot::ChannelFactory;

constexpr char capsule[] = "_g1_userctrl.Output";
constexpr size_t joints = 29;
static_assert(std::is_trivially_copyable_v<LowCmd_> && sizeof(LowCmd_) % 4 == 0);
static_assert(sizeof(float) == 4);

struct Output {
    unitree::robot::ChannelPtr<LowCmd_> channel;
    LowCmd_ msg{};
    bool prepared = false;

    bool matched() const {
        if (!channel) return false;
        auto writer = channel->GetWriter()->GetNative();
        return writer.publication_matched_status().current_count() > 0;
    }
};

Output* get(PyObject* h) {
    return static_cast<Output*>(PyCapsule_GetPointer(h, capsule));
}

PyObject* allocate(PyObject*, PyObject*) {
    auto out = std::unique_ptr<Output>(new (std::nothrow) Output());
    if (!out) return PyErr_NoMemory();
    // HG CRC covers padding too. Keep the reserved fields and six unused slots zero.
    auto* bytes = reinterpret_cast<unsigned char*>(&out->msg);
    std::fill_n(bytes, sizeof(out->msg), 0);
    PyObject* h = PyCapsule_New(out.get(), capsule, [](PyObject* p) { delete get(p); });
    if (h) out.release();
    return h;
}

PyObject* open_output(PyObject*, PyObject* h) {
    auto* out = get(h);
    if (!out) return nullptr;
    try {
        if (out->channel) throw std::runtime_error("UserCtrl already connected");
        out->prepared = false;
        // subscribe() initialized this SDK ChannelFactory on the chosen domain/NIC.
        out->channel = ChannelFactory::Instance()->CreateSendChannel<LowCmd_>("rt/user_lowcmd");
        Py_RETURN_NONE;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "rt/user_lowcmd 초기화 실패");
        return nullptr;
    }
}

PyObject* matched(PyObject*, PyObject* h) {
    auto* out = get(h);
    if (!out) return nullptr;
    try {
        return PyBool_FromLong(out->matched());
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "rt/user_lowcmd 구독자 조회 실패");
        return nullptr;
    }
}

PyObject* prepare(PyObject*, PyObject* args) {
    PyObject* h;
    int pr, machine;
    const char* data;
    Py_ssize_t size;
    if (!PyArg_ParseTuple(args, "Oiiy#", &h, &pr, &machine, &data, &size)) return nullptr;
    auto* out = get(h);
    if (!out) return nullptr;
    out->prepared = false;
    std::array<float, 5 * joints> fields;
    if (pr != 0 || machine != 5 || size != sizeof(fields)) {
        PyErr_SetString(PyExc_ValueError, "G1 29축 PR 명령 형식 오류");
        return nullptr;
    }
    std::memcpy(fields.data(), data, sizeof(fields));
    auto& msg = out->msg;
    msg.mode_pr(pr);
    msg.mode_machine(machine);
    for (size_t i = 0; i < joints; ++i) {
        auto& m = msg.motor_cmd()[i];
        // Unitree g1_mimic_demo config.yaml and State_Passive.h, revision 7b3edef.
        m.mode(1);
        m.q(fields[i]);
        m.dq(fields[joints+i]);
        m.kp(fields[2*joints+i]);
        m.kd(fields[3*joints+i]);
        m.tau(fields[4*joints+i]);
        if (!std::isfinite(m.q()) || !std::isfinite(m.dq()) || !std::isfinite(m.tau()) ||
            !std::isfinite(m.kp()) || !std::isfinite(m.kd()) || m.kp() <= 0 || m.kd() <= 0) {
            PyErr_SetString(PyExc_ValueError, "G1 UserCtrl 관절 명령 또는 PD 이득 오류");
            return nullptr;
        }
    }
    std::array<uint32_t, sizeof(msg)/4> words;
    std::memcpy(words.data(), &msg, sizeof(msg));
    msg.crc(crc32_core(words.data(), words.size()-1));
    out->prepared = true;
    Py_RETURN_NONE;
}

PyObject* packet(PyObject*, PyObject* h) {
    auto* out = get(h);
    if (!out) return nullptr;
    if (!out->prepared) Py_RETURN_NONE;
    return PyBytes_FromStringAndSize(reinterpret_cast<const char*>(&out->msg), sizeof(out->msg));
}

PyObject* write_output(PyObject*, PyObject* h) {
    auto* out = get(h);
    if (!out) return nullptr;
    bool ready = out->prepared;
    out->prepared = false;
    try {
        // Never sleep for discovery or retry a packet. Keep the match check
        // independent of Write(), which may succeed without a matched reader.
        return PyBool_FromLong(ready && out->matched() && out->channel->Write(out->msg, 0));
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError, "rt/user_lowcmd 송신 오류");
        return nullptr;
    }
}
}  // namespace

PyMethodDef output_methods[] = {
    {"allocate", allocate, METH_NOARGS, "Allocate an offline HG packet."},
    {"open_output", open_output, METH_O, "Open the official UserCtrl channel."},
    {"matched", matched, METH_O, "Check for a matched reader without waiting."},
    {"prepare", prepare, METH_VARARGS, "Prepare one 29-axis candidate and its CRC."},
    {"packet", packet, METH_O, "Copy a prepared HG packet for offline SDK comparison."},
    {"write", write_output, METH_O, "Consume one prepared UserCtrl packet."},
    {nullptr, nullptr, 0, nullptr}
};

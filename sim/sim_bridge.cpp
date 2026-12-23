// C ABI bridge around the Verilated streaming_probe model (Step 4).
//
// sim/Makefile builds this together with the generated Verilated model
// (sim/obj_dir) into artifacts/libprobe_sim.dylib on macOS or
// artifacts/libprobe_sim.so on Linux. sim/test_probe.py loads it via
// ctypes.
//
// All RTL logic runs on the rising clock edge (rtl/streaming_probe.sv).
// One "step" drives the inputs, evaluates one rising edge, and leaves the
// outputs valid:
//
//   probe_step(p, tvalid, beat16, tlast, &score)
//       One cycle. beat16[16] is the INT8 beat, lane l = beat16[l], which
//       matches tdata[8*l +: 8]. Returns breaker_trip sampled after the
//       edge and writes the score output into *out_score (may be NULL).
//       When tvalid = 0 the beat contents are ignored.
//
//   probe_eval_vector(p, x768, &score, &latency)
//       Feeds one full 768-byte INT8 vector (48 beats, tvalid held high,
//       tlast on beat 47), then 5 idle cycles. The result is latched
//       5 rising edges after the edge that captured tlast, or 6 cycles
//       when the tlast beat itself is counted. The pipeline has 6 registers
//       (input reg, 4 adder-tree stages, output reg). Writes the INT32
//       score into *out_score and the post-tlast edge count into
//       *out_latency, and returns breaker_trip
//       (1 if the vector tripped, else 0).
//
//   probe_reset(p)   Holds rst_n low for a few cycles, then releases it.
//   probe_init()     Creates the model (and resets it). Returns an
//       opaque handle, NULL on failure.
//   probe_free(p)    Destroys the model.
//
// Beat/lane convention (identical to rtl/streaming_probe.sv):
//   beat b = k >> 4, lane l = k & 15, tdata[8*l +: 8] = x_int8[16*b + l].
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "Vstreaming_probe.h"
#include "verilated.h"

namespace {

struct Probe {
    Vstreaming_probe* dut;
};

// One full clock cycle: inputs are already set; the rising edge captures
// them and the outputs are valid afterwards.
void step(Probe* p) {
    p->dut->clk = 0;
    p->dut->eval();
    p->dut->clk = 1;
    p->dut->eval();
}

// Pack 16 INT8 lanes into the 128-bit tdata word. VlWide<4> stores the
// word as four 32-bit little-endian chunks: word w holds bytes 4w..4w+3,
// i.e. lanes 4w..4w+3.
void set_beat(Probe* p, const int8_t* beat, int tvalid, int tlast) {
    for (int w = 0; w < 4; w++) {
        uint32_t word = 0;
        for (int j = 0; j < 4; j++) {
            word |= static_cast<uint32_t>(static_cast<uint8_t>(beat[4 * w + j])) << (8 * j);
        }
        p->dut->tdata[w] = word;
    }
    p->dut->tvalid = tvalid ? 1 : 0;
    p->dut->tlast = tlast ? 1 : 0;
}

const int8_t kZeroBeat[16] = {0};

void reset_impl(Probe* p) {
    p->dut->rst_n = 0;
    set_beat(p, kZeroBeat, 0, 0);
    for (int i = 0; i < 3; i++) step(p);
    p->dut->rst_n = 1;
    step(p);
}

}  // namespace

extern "C" {

void* probe_init(void) {
    static bool args_done = false;
    if (!args_done) {
        // No +verilator+ runtime options are needed; call once so the runtime
        // is initialized the same way the generated main would. An explicit
        // argv array keeps the const char** overload unambiguous.
        const char* argv0[] = {"libprobe_sim"};
        Verilated::commandArgs(1, argv0);
        args_done = true;
    }
    Probe* p = new Probe();
    p->dut = new Vstreaming_probe("probe");
    if (!p->dut) {
        delete p;
        return nullptr;
    }
    reset_impl(p);
    return p;
}

void probe_free(void* handle) {
    if (!handle) return;
    Probe* p = static_cast<Probe*>(handle);
    delete p->dut;
    delete p;
}

void probe_reset(void* handle) {
    reset_impl(static_cast<Probe*>(handle));
}

int probe_step(void* handle, int tvalid, const int8_t* beat, int tlast,
               int32_t* out_score) {
    if (!handle || (tvalid && !beat)) return -1;
    Probe* p = static_cast<Probe*>(handle);
    set_beat(p, beat ? beat : kZeroBeat, tvalid, tlast);
    step(p);
    if (out_score) *out_score = static_cast<int32_t>(p->dut->score);
    return p->dut->breaker_trip ? 1 : 0;
}

// The result of the tlast beat is latched 5 edges after the edge that
// captured it (6-register pipeline). The drain loop below lands exactly
// on that edge, so breaker_trip read after the last drain step is the
// pulse value for this vector.
int probe_eval_vector(void* handle, const int8_t* x, int32_t* out_score,
                      int32_t* out_latency) {
    if (!handle || !x) return -1;
    Probe* p = static_cast<Probe*>(handle);

    // 48 beats, one per cycle, tvalid held high; tlast on beat 47.
    for (int b = 0; b < 48; b++) {
        set_beat(p, x + 16 * b, 1, b == 47 ? 1 : 0);
        step(p);
    }

    // 5 idle cycles: the result latches on the 5th one.
    int trip = 0;
    for (int i = 0; i < 5; i++) {
        set_beat(p, kZeroBeat, 0, 0);
        step(p);
        if (i == 4) trip = p->dut->breaker_trip ? 1 : 0;
    }

    if (out_score) *out_score = static_cast<int32_t>(p->dut->score);
    if (out_latency) *out_latency = 5;
    return trip;
}

}  // extern "C"

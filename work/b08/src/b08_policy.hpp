// B08 policy facade used by the trace harness (definitions live in b08_policy.cpp).
#pragma once
#include <cstdint>

namespace hmrt { struct Engine; }

namespace b08 {

struct Policy {
    void reset(unsigned sessions);
    void set_engine(const hmrt::Engine *e);
    void prefer_slow(bool value);
    void begin_step(unsigned step, unsigned decodes, unsigned prefill_rows, unsigned n_slots);
    void begin_offer(unsigned step, unsigned active, unsigned pending);
    void end_step();
    uint64_t calls() const;
    uint64_t topups() const;
    uint64_t rejected() const;
    uint64_t src_total() const;
    uint64_t alt_total() const;
    uint64_t dominance_violations() const;
};

Policy *install_policy();
void disable_policy();

} // namespace b08

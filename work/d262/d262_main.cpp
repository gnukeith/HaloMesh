// D262 entry point. d262.cpp carries the pinned e-match fixture, whose own
// main() is renamed to d262_fixture_main by objcopy (see run.sh).
int d262_entry();
int main() { return d262_entry(); }

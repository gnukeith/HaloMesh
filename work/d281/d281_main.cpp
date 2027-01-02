// D281 entry point. d281.cpp carries the pinned e-match fixture, whose own
// main() is renamed by objcopy (see run.sh).
int d281_entry(int argc, char** argv);
int main(int argc, char** argv) { return d281_entry(argc, argv); }

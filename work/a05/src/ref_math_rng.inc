uint64_t Rng::next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
double Rng::uniform01() {
    return double(next() >> 11) * 0x1.0p-53;
}
double Rng::exponential() {
    double u = uniform01();
    if (u <= 0.0) u = 0x1.0p-53;
    return -std::log(u);
}

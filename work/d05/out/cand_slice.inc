// ---- runtime/src/runtime_internal.hpp:1877-1889  ProjectionSlice launch and tile
struct ProjectionSlice {
    unsigned original = 0, offset = 0;
    constexpr unsigned launch(unsigned live, bool fp8) const {
        unsigned limit = fp8 ? 64 : 16;
        if (!live || live >= original || live > limit || (!fp8 && original <= limit)) return live;
        return std::min(original,limit+1);
    }
    constexpr ProjectionSlice tile(unsigned begin, unsigned width) const {
        unsigned pos = offset+begin;
        return {std::min(width,original-pos/width*width),pos%width};
    }
};


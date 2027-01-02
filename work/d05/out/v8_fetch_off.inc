// ---- hip/linear.hip:285-285  fetch_activation plane offset
        size_t offset = (size_t(row) * groups * blocks + z) * 32 + half * 16;

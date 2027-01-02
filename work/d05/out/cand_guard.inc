// ---- hip/linear.hip:733-735  operand entry guard
    if (!valid(c) || !aligned(operand) || !scale || !aligned(w.data) || !w.scales ||
        !aligned(y, 4) || !rows || rows > hm::operand_rows)
        return HM_INVALID_ARGUMENT;

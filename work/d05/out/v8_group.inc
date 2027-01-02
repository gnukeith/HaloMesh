// ---- hip/linear.hip:79-86  gemv_capacity and Group
constexpr unsigned gemv_capacity = 160;
// One extra word for the scale also staggers successive groups across LDS banks.
struct Group {
    Pair pairs[16];
    float scale;
};
static_assert(sizeof(Group) == HM_GROUP_BYTES);


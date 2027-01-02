#include "halomesh_kernels.h"
#include <stddef.h>
#include <stdio.h>

/* Frozen public layout of the attention descriptor. Any change here is a
 * binary break for every prebuilt caller, so the probe fails loudly. */
_Static_assert(sizeof(hm_attention) == 128, "hm_attention size");
_Static_assert(offsetof(hm_attention, q) == 0, "q");
_Static_assert(offsetof(hm_attention, kv) == 8, "kv");
_Static_assert(offsetof(hm_attention, indices) == 16, "indices");
_Static_assert(offsetof(hm_attention, positions) == 24, "positions");
_Static_assert(offsetof(hm_attention, sink) == 32, "sink");
_Static_assert(offsetof(hm_attention, tree) == 40, "tree");
_Static_assert(offsetof(hm_attention, output) == 48, "output");
_Static_assert(offsetof(hm_attention, m) == 56, "m");
_Static_assert(offsetof(hm_attention, heads) == 60, "heads");
_Static_assert(offsetof(hm_attention, n) == 64, "n");
_Static_assert(offsetof(hm_attention, width) == 68, "width");
_Static_assert(offsetof(hm_attention, layer) == 72, "layer");
_Static_assert(offsetof(hm_attention, tree_start) == 76, "tree_start");
_Static_assert(offsetof(hm_attention, pages) == 80, "pages");
_Static_assert(offsetof(hm_attention, gather) == 112, "gather");
_Static_assert(sizeof(hm_kv_pages) == 32, "hm_kv_pages size");
_Static_assert(offsetof(hm_attention, gather_bytes) == 120, "gather_bytes");

int main(void) {
    printf("sizeof %zu indices %zu output %zu pages %zu gather %zu gather_bytes %zu\n",
           sizeof(hm_attention), offsetof(hm_attention, indices), offsetof(hm_attention, output),
           offsetof(hm_attention, pages), offsetof(hm_attention, gather),
           offsetof(hm_attention, gather_bytes));
    return 0;
}

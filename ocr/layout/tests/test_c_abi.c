#include "halomesh_ocr.h"
#include "halomesh_ocr_layout.h"

#include <stdio.h>
#include <string.h>

int main(void) {
    hm_layout_config_t cfg;
    hm_layout_config_init(&cfg);
    if (cfg.abi_version != HM_OCR_ABI_VERSION) return 1;
    if (cfg.struct_size != sizeof(hm_layout_config_t)) return 2;
    if (strcmp(hm_layout_class_name(21u), "table") != 0) return 3;
    if (hm_layout_suggested_task(21u, 0u, 0u) != HM_OCR_TASK_TABLE) return 4;
    if (hm_layout_suggested_task(5u, 0u, 0u) != HM_OCR_TASK_FORMULA) return 5;
    if (hm_layout_suggested_task(11u, 0u, 0u) != HM_OCR_TASK_OCR) return 6;
    if (hm_layout_suggested_task(3u, 1u, 0u) != HM_OCR_TASK_CHART) return 7;
    if (hm_layout_suggested_task(20u, 0u, 1u) != HM_OCR_TASK_SEAL) return 8;
    hm_layout_close(NULL);
    printf("C11 ABI header smoke test PASSED\n");
    return 0;
}

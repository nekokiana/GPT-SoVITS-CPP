#include "gsv.h"
#include <string.h>
int main(void) {
    if (gsv_abi_version() != 1 || !strstr(gsv_defaults(), "ditCache"))
        return 1;
    if (gsv_create(NULL) || !strlen(gsv_error()))
        return 2;
    gsv_result result = {0};
    if (!gsv_synthesize(NULL, "{}", NULL, 0, &result))
        return 3;
    gsv_release(&result);
    gsv_release(&result);
    gsv_destroy(NULL);
    return 0;
}

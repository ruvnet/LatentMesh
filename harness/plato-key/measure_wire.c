/* Measure unsigned diagnostic payloads using the repository's real Air codec. */
#include "latentmesh_air/frame.h"
#include <stdio.h>
#include <string.h>

int main(void) {
    unsigned n;
    while (scanf("%u", &n) == 1) {
        const size_t per_frame = 227 - 16;
        size_t count = n == 0 ? 1 : (n + per_frame - 1) / per_frame;
        size_t total = 0;
        if (count > LM_AIR_MAX_FRAGMENTS) return 2;
        for (size_t i = 0; i < count; ++i) {
            lm_air_frame_t f = {0}, decoded = {0};
            uint8_t buffer[227];
            size_t bytes = 0, remainder = n - i * per_frame;
            f.profile = LM_AIR_PROFILE_MESHTASTIC;
            f.class_id = LM_AIR_CLASS_DIAGNOSTIC;
            f.fragment_count = (uint8_t)count;
            f.fragment_index = (uint8_t)i;
            f.payload_len = (uint8_t)(remainder < per_frame ? remainder : per_frame);
            memset(f.payload, 0x5A, f.payload_len);
            if (lm_air_frame_encode(&f, buffer, sizeof(buffer), &bytes) != LM_AIR_OK ||
                lm_air_frame_decode(buffer, bytes, &decoded) != LM_AIR_OK ||
                f.payload_len != decoded.payload_len ||
                memcmp(f.payload, decoded.payload, f.payload_len) != 0) return 3;
            total += bytes;
        }
        printf("%u %zu %zu\n", n, count, total);
    }
    return ferror(stdin) ? 1 : 0;
}

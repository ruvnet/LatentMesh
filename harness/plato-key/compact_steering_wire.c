/* stdin: one actual compact key. stdout: encoded Air frame and recovered key in hex. */
#include "latentmesh_air/frame.h"
#include <stdio.h>
#include <string.h>

static void print_hex(const uint8_t *bytes, size_t len) {
    for (size_t i = 0; i < len; ++i) printf("%02x", bytes[i]);
    putchar('\n');
}

int main(void) {
    enum { mtu = 227, max_payload = mtu - 16 };
    uint8_t input[max_payload + 1], wire[mtu];
    size_t len = fread(input, 1, sizeof(input), stdin), wire_len = 0;
    if (ferror(stdin) || len == 0 || len > max_payload) return 2;
    lm_air_frame_t frame = {0}, decoded = {0};
    frame.profile = LM_AIR_PROFILE_MESHTASTIC;
    frame.fragment_count = 1;
    frame.stream_id = 277;
    frame.sequence = 1;
    frame.class_id = LM_AIR_CLASS_DIAGNOSTIC;
    frame.payload_len = (uint8_t)len;
    memcpy(frame.payload, input, len);
    if (lm_air_frame_encode(&frame, wire, sizeof(wire), &wire_len) != LM_AIR_OK ||
        lm_air_frame_decode(wire, wire_len, &decoded) != LM_AIR_OK ||
        decoded.payload_len != len || memcmp(decoded.payload, input, len) != 0) return 3;
    print_hex(wire, wire_len);
    print_hex(decoded.payload, decoded.payload_len);
    return ferror(stdout) ? 4 : 0;
}

/* pack/unpack exchange one binary diagnostic Air frame. Without arguments,
 * print the encoded frame and recovered application payload as two hex lines. */
#include "latentmesh_air/frame.h"
#include <stdio.h>
#include <string.h>

enum { mtu = 227, max_payload = mtu - 16 };

static void print_hex(const uint8_t *bytes, size_t len) {
    for (size_t i = 0; i < len; ++i) printf("%02x", bytes[i]);
    putchar('\n');
}

static int unpack(const uint8_t *wire, size_t len, lm_air_frame_t *decoded) {
    return lm_air_frame_decode(wire, len, decoded) == LM_AIR_OK &&
           decoded->profile == LM_AIR_PROFILE_MESHTASTIC &&
           decoded->class_id == LM_AIR_CLASS_DIAGNOSTIC &&
           decoded->flags == 0 && decoded->stream_id == 277 &&
           decoded->fragment_count == 1 && decoded->fragment_index == 0;
}

int main(int argc, char **argv) {
    const int packing = argc == 2 && strcmp(argv[1], "pack") == 0;
    const int unpacking = argc == 2 && strcmp(argv[1], "unpack") == 0;
    if (argc != 1 && !packing && !unpacking) return 1;

    uint8_t input[mtu + 1], wire[mtu];
    size_t len = fread(input, 1, sizeof(input), stdin), wire_len = 0;
    if (ferror(stdin) || len == 0 || len > (unpacking ? mtu : max_payload)) return 2;
    lm_air_frame_t frame = {0}, decoded = {0};
    if (unpacking) {
        if (!unpack(input, len, &decoded)) return 3;
        return fwrite(decoded.payload, 1, decoded.payload_len, stdout) == decoded.payload_len ? 0 : 4;
    }

    frame.profile = LM_AIR_PROFILE_MESHTASTIC;
    frame.fragment_count = 1;
    frame.stream_id = 277;
    frame.sequence = 1;
    frame.class_id = LM_AIR_CLASS_DIAGNOSTIC;
    frame.payload_len = (uint8_t)len;
    memcpy(frame.payload, input, len);
    if (lm_air_frame_encode(&frame, wire, sizeof(wire), &wire_len) != LM_AIR_OK ||
        !unpack(wire, wire_len, &decoded) || decoded.payload_len != len ||
        memcmp(decoded.payload, input, len) != 0) return 3;

    if (packing) return fwrite(wire, 1, wire_len, stdout) == wire_len ? 0 : 4;
    print_hex(wire, wire_len);
    print_hex(decoded.payload, decoded.payload_len);
    return ferror(stdout) ? 4 : 0;
}

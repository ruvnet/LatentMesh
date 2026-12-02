/* Experimental fixed catalog snapshot. stdin/stdout are binary.
 * pack EPOCH: 200 unordered v1 asset payloads -> four 66 byte Air frames.
 * unpack EPOCH: complete frame slots -> 200 ordered v1 asset payloads. */
#include "latentmesh_air/frame.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { assets = 200, width = 50, shards = 4, wire_size = 66, stream = 278 };
typedef uint8_t blocks[shards][width];

static void parity(blocks b, unsigned target) {
    memset(b[target], 0, width);
    for (unsigned s = 0; s < shards; ++s)
        if (s != target)
            for (unsigned i = 0; i < width; ++i) b[target][i] ^= b[s][i];
}

static int pack(uint16_t epoch) {
    unsigned char seen[assets] = {0}, snapshot[150] = {0};
    blocks b;
    for (unsigned i = 0; i < assets; ++i) {
        int hi = getchar(), lo = getchar();
        if (hi == EOF || lo == EOF || (hi >> 6) != 1) return 1;
        unsigned word = ((unsigned)hi << 8) | (unsigned)lo;
        unsigned slot = (word >> 6) & 255u;
        if (slot >= assets || seen[slot]) return 1;
        seen[slot] = 1;
        for (unsigned k = 0; k < 6; ++k) {
            unsigned pos = slot * 6 + k;
            snapshot[pos / 8] |= ((word >> (5 - k)) & 1u) << (7 - pos % 8);
        }
    }
    if (getchar() != EOF || ferror(stdin)) return 1;
    memcpy(b, snapshot, sizeof(snapshot));
    parity(b, 3);
    for (unsigned i = 0; i < shards; ++i) {
        lm_air_frame_t f = {.profile=LM_AIR_PROFILE_MESHTASTIC, .stream_id=stream,
            .sequence=epoch, .fragment_index=i, .fragment_count=shards,
            .class_id=LM_AIR_CLASS_DIAGNOSTIC, .payload_len=width};
        uint8_t wire[wire_size];
        size_t n;
        memcpy(f.payload, b[i], width);
        if (lm_air_frame_encode(&f, wire, sizeof(wire), &n) != LM_AIR_OK ||
            n != wire_size || fwrite(wire, 1, n, stdout) != n) return 1;
    }
    return 0;
}

static int unpack(uint16_t epoch) {
    blocks b = {{0}};
    unsigned seen = 0;
    uint8_t wire[wire_size], records[2*assets];
    size_t n;
    while ((n = fread(wire, 1, sizeof(wire), stdin)) != 0) {
        lm_air_frame_t f;
        if (n != wire_size) return 1;
        if (lm_air_frame_decode(wire, n, &f) != LM_AIR_OK) continue;
        if (f.profile != LM_AIR_PROFILE_MESHTASTIC || f.flags || f.stream_id != stream ||
            f.sequence != epoch || f.fragment_count != shards || f.class_id != LM_AIR_CLASS_DIAGNOSTIC ||
            f.payload_len != width || f.priority || f.state_tag) return 1;
        unsigned s = f.fragment_index;
        if ((seen & (1u << s)) && memcmp(b[s], f.payload, width)) return 1;
        seen |= 1u << s;
        memcpy(b[s], f.payload, width);
    }
    if (ferror(stdin)) return 1;
    if (seen == 15) {
        uint8_t check[width];
        memcpy(check, b[3], width);
        parity(b, 3);
        if (memcmp(check, b[3], width)) return 1;
    } else {
        unsigned missing = 15u ^ seen;
        if (missing & (missing - 1)) return 1;
        for (unsigned s = 0; s < shards; ++s) if (missing == (1u << s)) parity(b, s);
    }
    for (unsigned slot = 0; slot < assets; ++slot) {
        unsigned word = 256 + slot;
        for (unsigned k = 0; k < 6; ++k) {
            unsigned pos = 6 * slot + k, octet = pos / 8;
            word = word * 2 + ((b[octet / width][octet % width] >> (7-pos%8)) & 1);
        }
        records[2*slot] = word >> 8;
        records[2*slot+1] = word & 255;
    }
    return fwrite(records, 1, sizeof(records), stdout) != sizeof(records);
}

int main(int argc, char **argv) {
    if (argc != 3 || !*argv[2] || strspn(argv[2],"0123456789") != strlen(argv[2])) return 1;
    char *end;
    errno = 0;
    unsigned long epoch = strtoul(argv[2], &end, 10);
    if (errno || *end || epoch > 65535) return 1;
    if (!strcmp(argv[1],"pack")) return pack((uint16_t)epoch);
    if (!strcmp(argv[1],"unpack")) return unpack((uint16_t)epoch);
    return 1;
}

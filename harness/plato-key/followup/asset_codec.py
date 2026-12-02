"""Fixed catalog v1 for the disconnected pump experiment."""

PRESSURE = ("low", "high", "normal", "critical")
TEMPERATURE = ("cold", "warm", "hot", "cool")
VALVE = ("open", "closed", "locked", "broken")
SITES = ("North", "South")
COUNT = 200
VERSION = 1


def encode(uid, site, pressure, temperature, valve):
    """Return two network order bytes. Catalog order is pump number then site."""
    if len(uid) != 4 or not uid[1:].isascii() or not uid[1:].isdigit():
        raise ValueError("Invalid pump identifier")
    number = int(uid[1:])
    side = SITES.index(site)
    if not 1 <= number <= COUNT // 2 or uid[0] != site[0]:
        raise ValueError("Identifier and site do not match the catalog")
    slot = (number - 1) * 2 + side
    value = (
        (VERSION << 8 | slot) << 6
        | PRESSURE.index(pressure) << 4
        | TEMPERATURE.index(temperature) << 2
        | VALVE.index(valve)
    )
    return value.to_bytes(2, "big")


def decode(payload):
    if len(payload) != 2:
        raise ValueError("Expected a two byte asset payload")
    value = int.from_bytes(payload, "big")
    slot = (value >> 6) & 255
    if value >> 14 != VERSION or slot >= COUNT:
        raise ValueError("Unsupported version or catalog slot")
    site = SITES[slot % 2]
    return (
        f"{site[0]}{slot // 2 + 1:03}",
        site,
        PRESSURE[(value >> 4) & 3],
        TEMPERATURE[(value >> 2) & 3],
        VALVE[value & 3],
    )


def main():
    """Pipe application bytes to or from the existing Air frame utility."""
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    sender = commands.add_parser("encode")
    for name in ("uid", "site", "pressure", "temperature", "valve"):
        sender.add_argument(name)
    commands.add_parser("decode")
    args = parser.parse_args()
    try:
        if args.operation == "encode":
            sys.stdout.buffer.write(
                encode(args.uid, args.site, args.pressure, args.temperature, args.valve)
            )
        else:
            fields = ("uid", "site", "pressure", "temperature", "valve")
            print(
                json.dumps(
                    dict(zip(fields, decode(sys.stdin.buffer.read(3)), strict=True))
                )
            )
    except ValueError as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()

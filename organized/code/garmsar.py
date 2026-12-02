"""Download satellite data and run the Garmsar urban-expansion workflow."""

import argparse
import importlib
import sys


COMMANDS = {
    "annual": ("download_city_timeseries", "Download harmonized annual Sentinel-2 composites"),
    "monthly": ("monthly_products", "Download Sentinel-2 and Sentinel-1 RTC scenes"),
    "expansion": ("urban_expansion", "Compare two aligned annual composites for built-up growth"),
    "oscd": ("download_oscd", "Fetch or verify the OSCD benchmark archives and labels"),
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    handlers = {}
    for name, (module_name, summary) in COMMANDS.items():
        command = commands.add_parser(name, help=summary, description=summary)
        if argv and argv[0] == name:
            backend = importlib.import_module(module_name)
            backend.add_arguments(command)
            handlers[name] = backend, command
    args = parser.parse_args(argv)
    backend, command = handlers[args.command]
    try:
        return backend.run(args, command)
    except (OSError, ValueError, RuntimeError) as exc:
        command.exit(1, f"{command.prog}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())

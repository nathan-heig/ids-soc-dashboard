"""Command line of the console.

    soc traffic --source NF-CICIDS2018-v3.parquet   build the traffic to replay
    soc replay [--days N | --all]                    replay days through the API
    soc export                                       export the labelled days
    soc reset                                        start a new replay
"""

import argparse
import json

from .api import IdsClient
from .labels import export_feedback
from .replay import next_day, run_day
from .settings import Settings
from .store import Store
from .traffic import build_traffic, load_traffic


def main(argv=None):
    parser = argparse.ArgumentParser(prog="soc", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    traffic = commands.add_parser("traffic", help="sample NF-CICIDS2018-v3 into the traffic file")
    traffic.add_argument("--source", required=True)
    traffic.add_argument("--fraction", type=float, default=0.01)

    replay = commands.add_parser("replay", help="replay the next days through the API")
    group = replay.add_mutually_exclusive_group()
    group.add_argument("--days", type=int, default=1)
    group.add_argument("--all", action="store_true")

    commands.add_parser("export", help="export the labelled days for retraining")
    commands.add_parser("reset", help="forget the replayed days and decisions")

    args = parser.parse_args(argv)
    settings = Settings()

    if args.command == "traffic":
        summary = build_traffic(args.source, settings.traffic_uri, args.fraction)
        print(summary.to_string())
        return

    store = Store(settings.state_dir)
    if args.command == "reset":
        store.reset()
        print("State cleared.")
        return

    client = IdsClient(settings.api_url)
    if args.command == "export":
        features = client.info()["features"]
        for path in export_feedback(store, features, settings.feedback_uri):
            print(path)
        return

    traffic = load_traffic(settings.traffic_uri)
    remaining = len(traffic["day"].unique()) if args.all else args.days
    for _ in range(remaining):
        day = next_day(store, traffic)
        if day is None:
            print("Every day of the traffic has been replayed.")
            break
        result, labelled = run_day(client, store, traffic, day, settings)
        shown = {k: v for k, v in result.items() if k != "attribution"}
        print(day, json.dumps(shown, default=str))
        if labelled:
            print("  labels released:", ", ".join(labelled))


if __name__ == "__main__":
    main()

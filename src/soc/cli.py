"""Command line of the SOC console.

    soc serve [--port 8501]     the console (web page + API that receives the traffic)
    soc export                  export the labelled days for retraining
    soc reset                   forget the received days and decisions

The traffic itself comes from the network simulator (`simulator`, same repository).
"""

import argparse

from .api import IdsClient
from .labels import export_feedback
from .settings import Settings
from .store import Store


def main(argv=None):
    parser = argparse.ArgumentParser(prog="soc", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="start the console")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8501)
    commands.add_parser("export", help="export the labelled days for retraining")
    commands.add_parser("reset", help="forget the received days and decisions")

    args = parser.parse_args(argv)
    settings = Settings()

    if args.command == "serve":
        from .server import serve as run_server
        print(f"SOC console on http://{args.host}:{args.port}")
        run_server(args.host, args.port)
    elif args.command == "reset":
        Store(settings.state_dir).reset()
        print("State cleared.")
    elif args.command == "export":
        features = IdsClient(settings.api_url).info()["features"]
        for path in export_feedback(Store(settings.state_dir), features, settings.feedback_uri):
            print(path)


if __name__ == "__main__":
    main()

"""Network simulator: a web page (static/index.html) to play the traffic
to the SOC console, and the `simulator` command.

    simulator traffic --source NF-CICIDS2018-v3.parquet   build the traffic file
    simulator serve [--port 8502]                         the web page (Play / Pause…)
    simulator run [--days N]                              send days without the page

Settings (environment): SOC_URL (console, http://localhost:8501),
SOC_PUBLIC_URL (link shown on the page, default SOC_URL),
SIM_TRAFFIC (traffic file, data/traffic.parquet).
"""

import argparse
import os
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .player import SPEEDS, ConsoleError, Player
from .traffic import build_traffic, family_name, load_traffic, traffic_exists

STATIC = Path(__file__).parent / "static"
SOC_URL = os.environ.get("SOC_URL", "http://localhost:8501")
SOC_PUBLIC_URL = os.environ.get("SOC_PUBLIC_URL", SOC_URL)
TRAFFIC = os.environ.get("SIM_TRAFFIC", "data/traffic.parquet")


def day_summary(traffic):
    """Per day: flows, share of attacks and the attack families (ground truth)."""
    rows = {}
    for day, flows in traffic.groupby("day"):
        families = flows.loc[flows["truth_label"] == 1, "truth_family"].value_counts()
        rows[day] = {"flows": int(len(flows)),
                     "attack_pct": float(100 * flows["truth_label"].mean()),
                     "attacks": [family_name(f) for f in families.index[:2]]}
    return rows


def create_app(player: Player, public_url=SOC_PUBLIC_URL):
    summary = day_summary(player.traffic)
    app = FastAPI(title="Network simulator")

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def state():
        try:
            console_ok = player.console.get("/api/health").status_code == 200
        except Exception:
            console_ok = False
        with player.lock:
            days = []
            for day, s in summary.items():
                result = player.results.get(day) or {}
                days.append({"day": day, **s, "sent": day in player.sent,
                             "labels_sent": day in player.labels_sent,
                             "flagged_pct": result.get("flagged_pct"),
                             "drift_alert": result.get("drift_alert")})
            return {"console_url": public_url, "console_ok": console_ok, "days": days,
                    "current": dict(player.current) if player.current else None,
                    "playing": player.playing,
                    "busy": bool(player.thread and player.thread.is_alive()),
                    "speed": player.speed, "next_day": player.next_day(), "log": list(player.log)}

    @app.post("/api/play")
    def play():
        player.play()
        return {"ok": True}

    @app.post("/api/pause")
    def pause():
        player.pause()
        return {"ok": True}

    @app.post("/api/next")
    def step():
        player.step()
        return {"ok": True}

    @app.post("/api/restart")
    def restart():
        try:
            player.restart()
        except ConsoleError as error:
            raise HTTPException(503, str(error)) from error
        return {"ok": True}

    @app.post("/api/speed/{speed}")
    def speed(speed: str):
        if speed not in SPEEDS:
            raise HTTPException(422, f"Speed: one of {list(SPEEDS)}")
        player.speed = speed
        return {"ok": True}

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(prog="simulator", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    traffic = commands.add_parser("traffic", help="sample NF-CICIDS2018-v3 into the traffic file")
    traffic.add_argument("--source", required=True)
    traffic.add_argument("--fraction", type=float, default=0.01)
    serve = commands.add_parser("serve", help="start the simulator page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8502)
    run = commands.add_parser("run", help="send days to the console without the page")
    run.add_argument("--days", type=int, default=None, help="default: every day")
    run.add_argument("--reset", action="store_true", help="reset the console first")
    args = parser.parse_args(argv)

    if args.command == "traffic":
        print(build_traffic(args.source, TRAFFIC, args.fraction).to_string())
        return
    if not traffic_exists(TRAFFIC):
        raise SystemExit(f"No traffic file ({TRAFFIC}): run `simulator traffic --source …` first.")
    player = Player(load_traffic(TRAFFIC), httpx.Client(base_url=SOC_URL, timeout=300))
    if args.command == "run":
        if args.reset:
            player.post("/api/reset")
        player.run(args.days)
    else:
        import uvicorn

        print(f"Network simulator on http://{args.host}:{args.port} → console {SOC_URL}")
        uvicorn.run(create_app(player), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

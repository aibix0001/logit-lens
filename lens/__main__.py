"""Command line: python -m lens <command>."""

from __future__ import annotations

import argparse
import json
import sys

from lens.config import Settings, load_thresholds


def main() -> int:
    parser = argparse.ArgumentParser(prog="lens", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="start the backend and serve the front end")
    serve.add_argument("--host", help="interface to listen on (default 0.0.0.0, or LENS_HOST)")
    serve.add_argument("--port", type=int, help="port (default 8700, or LENS_PORT)")
    serve.add_argument("--device", help="torch device (default cuda, or LENS_DEVICE)")

    sub.add_parser("classify", help="measure head scores again and print the classes")
    sub.add_parser("ioi-report", help="compare the automatic head classes with the IOI paper")
    sub.add_parser("verify-concepts", help="check every paper reference: link, anchor, heading")

    args = parser.parse_args()

    if args.command == "verify-concepts":
        from lens.concepts import verify_file

        problems = verify_file(Settings.from_env().concepts_path)
        for p in problems:
            print("FAIL", p)
        print("all references verified" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0

    if args.command == "serve":
        import uvicorn

        from lens.server import create_app

        settings = Settings.from_env(host=args.host, port=args.port, device=args.device)
        if not settings.frontend_dir.is_dir():
            print(f"front end not built ({settings.frontend_dir}); run: npm --prefix frontend run build", file=sys.stderr)
        uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
        return 0

    from lens import classify
    from lens.model import LensModel

    settings = Settings.from_env()
    thresholds = load_thresholds(settings.thresholds_path)
    model = LensModel(settings.model_name, settings.device)
    path = settings.cache_dir / "head_scores.json"
    if args.command == "classify":
        path.unlink(missing_ok=True)
    data = classify.load_or_compute(model, classify.ScoreParams(), thresholds, path)
    table = classify.head_table(data, thresholds)

    if args.command == "classify":
        for layer, row in enumerate(table):
            for head, entry in enumerate(row):
                if entry["class"]:
                    print(f"{layer}.{head}\t{entry['class']}\t{json.dumps({k: round(v, 3) for k, v in entry['scores'].items()})}")
        return 0

    from lens.report import ioi_report

    print(ioi_report(data, table, thresholds))
    return 0


if __name__ == "__main__":
    sys.exit(main())

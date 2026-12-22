"""Command line: python -m lens <command>."""

from __future__ import annotations

import argparse
import json
import re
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

    verify = sub.add_parser("verify-library", help="check the library: structure, then every paper and code reference")
    verify.add_argument("ids", nargs="*", help="check the references of these concepts only")
    verify.add_argument("--offline", action="store_true", help="structure only, no network")
    verify.add_argument("--fresh", action="store_true", help="fetch every page again instead of using the cache")

    ref_toc = sub.add_parser("ref-toc", help="list the anchors and headings of a paper page")
    ref_toc.add_argument("url")
    ref_text = sub.add_parser("ref-text", help="print the text of one section of a paper page")
    ref_text.add_argument("url", help="page address with the anchor of the section")
    ref_text.add_argument("--chars", type=int, default=2500, help="print at most this many characters")
    ref_pdf = sub.add_parser("ref-pdf", help="list the pages of a PDF that contain a text")
    ref_pdf.add_argument("url")
    ref_pdf.add_argument("text")
    ref_pdf.add_argument("--chars", type=int, default=0, help="also print this many characters of each page found")

    code_ls = sub.add_parser("code-ls", help="list the files of a GitHub repository at a pinned commit")
    code_ls.add_argument("repo", help="owner/name")
    code_ls.add_argument("pattern", nargs="?", default="", help="regular expression for the path")
    code_ls.add_argument("--commit", help="full commit hash (default: the head of the default branch now)")
    code_grep = sub.add_parser("code-grep", help="search one file of a GitHub repository at a pinned commit")
    code_grep.add_argument("repo")
    code_grep.add_argument("path")
    code_grep.add_argument("pattern", help="regular expression")
    code_grep.add_argument("--commit", required=True, help="full commit hash, as printed by code-ls")
    code_grep.add_argument("--lines", default="", help="print these lines instead of searching, for example 20-49")

    args = parser.parse_args()

    if args.command == "verify-concepts":
        from lens.concepts import verify_file

        problems = verify_file(Settings.from_env().concepts_path)
        for p in problems:
            print("FAIL", p)
        print("all references verified" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0

    if args.command in ("verify-library", "ref-toc", "ref-text", "ref-pdf", "code-ls", "code-grep"):
        return library_command(args)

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


def library_command(args) -> int:
    """The checker of the library and the helpers for writing its references."""
    from lens import library, refcheck

    settings = Settings.from_env()
    pages = refcheck.Pages(settings.cache_dir / "refs", max_age_days=0 if getattr(args, "fresh", False) else 30)

    if args.command == "verify-library":
        lib = library.load(settings.library_dir)
        problems = library.check(lib)
        if not args.offline:
            problems += refcheck.verify(lib, pages, set(args.ids) if args.ids else None)
        for p in problems:
            print("FAIL", p)
        cards = sum(1 for c in lib.cards.values() if c.get("status") == "card")
        what = "structure" if args.offline else "structure and references"
        print(f"{len(lib.cards)} concepts, {cards} cards: " + (f"{what} verified" if not problems else f"{len(problems)} problem(s)"))
        return 1 if problems else 0

    if args.command in ("ref-toc", "ref-text"):
        page, _, anchor = args.url.partition("#")
        html = pages.get(page).decode("utf-8", errors="replace")
        if args.command == "ref-toc":
            for found, level, heading in refcheck.toc(html):
                print(f"{'  ' * (level - 1)}#{found}\t{heading}")
            return 0
        text = refcheck.section_text(html, anchor)
        if text is None:
            print(f"no anchor #{anchor} in {page}", file=sys.stderr)
            return 1
        print(text[: args.chars])
        return 0

    if args.command == "ref-pdf":
        wanted = "".join(args.text.split())
        for number, text in enumerate(refcheck.pdf_pages(pages.get(args.url)), 1):
            if wanted in "".join(text.split()):
                print(f"#page={number}")
                if args.chars:
                    print(text[: args.chars])
        return 0

    if args.command == "code-ls":
        commit = args.commit or refcheck.repo_head(args.repo)
        print("commit", commit)
        for path in refcheck.repo_files(args.repo, commit, pages):
            if re.search(args.pattern, path):
                print(path)
        return 0

    if args.lines:
        first, _, last = args.lines.partition("-")
        text = pages.get(refcheck.raw_url(args.repo, args.commit, args.path), forever=True).decode("utf-8", errors="replace")
        for number, line in list(enumerate(text.splitlines(), 1))[int(first) - 1 : int(last or first)]:
            print(f"{number}: {line}")
        return 0
    for number, line in refcheck.grep_file(args.repo, args.commit, args.path, args.pattern, pages):
        print(f"{number}: {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command line for every step, so the harness can be used and tested without OpenClaw."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from dataclasses import asdict
from pathlib import Path

from . import gpu, probe, profiles, report, runs, setup, tools, watch
from .case import Case
from .ollama import Ollama


def _claim(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="repro")
    commands = parser.add_subparsers(dest="name", required=True)
    commands.add_parser("doctor", help="describe this machine")
    commands.add_parser("check", help="say what this project still needs here, and how to get it")
    commands.add_parser("fit", help="load the best agent model that runs entirely on the GPU")
    commands.add_parser("setup", help="download a model if there is none yet, fit, then write the OpenClaw config for this machine")
    commands.add_parser("watch", help="show what the current case is doing, live, until Ctrl+C")
    check = commands.add_parser("triage", help="decide whether this machine can run a claim")
    start = commands.add_parser("start", help="freeze a claim and open a case")
    for sub in (check, start):
        sub.add_argument("claim")
        sub.add_argument("--mode", choices=["step", "auto"], default="step")
    find = commands.add_parser("find", help="open a case for any paper: give the GitHub link of its code, or its arXiv link")
    find.add_argument("link")
    find.add_argument("--mode", choices=["step", "auto"], default="step")
    find.add_argument("--wanted", default="", help="which result to check, such as '82.5%% on Cora'")
    check.add_argument("--vram-gb", type=float, help="pretend the GPU has this much memory")
    tool = commands.add_parser("tool", help="what the OpenClaw plugin calls; parameters are JSON on standard input")
    tool.add_argument("tool", choices=list(tools.TOOLS))
    for name in ("env", "edit", "approve", "attempt", "verify", "publish"):
        sub = commands.add_parser(name)
        sub.add_argument("case")
        if name in ("env", "edit"):
            sub.add_argument("file", help="JSON file with the proposal")
        if name == "approve":
            sub.add_argument("hash")
    args = parser.parse_args(argv)

    if args.name == "watch":
        try:
            watch.watch()
        except KeyboardInterrupt:
            print()
            return 0
    if args.name == "check":
        found = probe.needs(setup.ROOT)
        for name, missing in found:
            print(f"   {'MISSING' if missing else 'ok     '}  {name}{'. ' + missing if missing else ''}")
        return int(any(missing for _, missing in found))
    if args.name == "doctor":
        result = probe.hardware()
    elif args.name in ("fit", "setup"):
        card, client = gpu.pick(gpu.detect()), Ollama()
        if card is None:
            raise RuntimeError("no GPU found")
        options = [choice.model for choice in profiles.candidates(card.total_mib)]
        if args.name == "setup" and options and not set(options) & set(client.installed()):
            client.pull(options[0], lambda text: print(text, file=sys.stderr, flush=True))
        choice, entry = profiles.fit(card.total_mib, client)
        result = {"gpu": card.name, "model": choice.model, "num_ctx": choice.num_ctx,
                  "vram_mib": entry["size_vram"] // 2**20, "on_gpu_percent": entry["size_vram"] * 100 // entry["size"]}
        if args.name == "setup":
            result["config"] = str(setup.write(choice, client.url))
            result["telegram"] = "on" if setup.telegram(setup.settings(setup.ROOT / ".env")) else "off, no .env"
    elif args.name == "triage":
        card, ram = gpu.pick(gpu.detect()), probe.ram_mb()
        if args.vram_gb is not None:
            mib = int(args.vram_gb * 1024)
            card, ram = gpu.Gpu(0, "simulated", f"simulated {args.vram_gb:g} GB card", mib, mib, "", None), None
        result = asdict(tools.preflight(_claim(args.claim), args.mode, card, ram))
    elif args.name == "start":
        case, decision = tools.open_case(_claim(args.claim), args.mode)
        result = {"case": str(case.folder), **asdict(decision)}
    elif args.name == "find":
        result = tools.start(args.link, args.mode, args.wanted)
    elif args.name == "tool":
        result = tools.call(args.tool, json.loads(sys.stdin.read() or "{}"))
    else:
        case = Case(Path(args.case))
        if args.name == "env":
            result = runs.propose_environment(case, _claim(args.file))
        elif args.name == "edit":
            edit = _claim(args.file)
            result = runs.propose_edit(case, edit["path"], edit["old"], edit["new"])
        elif args.name == "approve":
            result = runs.decide(case, args.hash, "allow")
        elif args.name == "attempt":
            result = runs.attempt(case)
        elif args.name == "publish":
            result = {"published": str(report.publish(case, setup.ROOT / "samples"))}
        else:
            result = runs.verify(case)
    print(json.dumps(result, indent=2))
    return 0


def entry() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # So a cancelled run still stops its container.
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError) as err:
        sys.exit(f"error: {err}")

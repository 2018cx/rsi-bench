"""Run the Codex held-out evaluations from an authenticated CLI host."""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import json
from shlex import quote
import subprocess
import time

from experiments.sql_meta_rsi.run import MODELS
from experiments.sql_pilot.pilot import codex_reply


def evaluate(task):
    for attempt in range(3):
        start = time.monotonic()
        try:
            reply, usage, finish, model = codex_reply(task["prompt"], MODELS["codex"])
            return {
                "id": task["id"], "response": reply, "usage": usage, "finish": finish,
                "served_model": model, "seconds": round(time.monotonic() - start, 3),
                "transport_attempts": attempt + 1,
            }
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            if attempt == 2:
                raise RuntimeError(f"Codex {task['id']}: {type(error).__name__}") from None
            time.sleep(2 ** attempt)


def bridge(args):
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15",
           "-p", str(args.port), "-i", args.identity, args.host]
    remote = f"umask 077; cd {quote(args.repo)} && python3 -B -m experiments.sql_meta_rsi.run"
    root = quote(args.run)
    version = subprocess.check_output(["codex", "--version"], text=True, encoding="utf-8").strip()
    print(version, flush=True)

    def call(command, content=None, accepted=(0,)):
        for attempt in range(3):
            try:
                result = subprocess.run([*ssh, command], input=content, capture_output=True,
                                        encoding="utf-8", timeout=30)
                if result.returncode in accepted:
                    return result
                if result.returncode != 255:
                    raise RuntimeError(f"Remote held-out command failed: {result.stderr.strip()}")
            except subprocess.TimeoutExpired:
                pass
            if attempt < 2:
                time.sleep(2 ** attempt)
        raise RuntimeError("SSH transport failed while reading or saving held-out data")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            todo = call(f"{remote} heldout-queue {root}").stdout
            if not todo:
                if args.once:
                    return
                ready = call(f"test -f {root}/complete.json", accepted=(0, 1))
                if ready.returncode == 1:
                    time.sleep(8)
                    continue
                # A generation may have completed between the queue read and complete marker.
                todo = call(f"{remote} heldout-queue {root}").stdout
                if not todo:
                    return
            jobs = [pool.submit(evaluate, json.loads(line)) for line in todo.splitlines()]
            for job in as_completed(jobs):
                result = job.result()
                entry = json.dumps({**result, "cli_version": version}, ensure_ascii=True)
                call(f"{remote} heldout-import {root}", entry + "\n")
                print(f"Codex {result['id']}: {result['seconds']:.1f}s", flush=True)
            if args.once:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--once", action="store_true", help="process the currently selected tasks only")
    bridge(parser.parse_args())


if __name__ == "__main__":
    main()

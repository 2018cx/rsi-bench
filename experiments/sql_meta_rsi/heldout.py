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
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            todo = subprocess.check_output([*ssh, f"{remote} heldout-queue {root}"], encoding="utf-8")
            if not todo:
                if args.once:
                    return
                ready = subprocess.run([*ssh, f"test -f {root}/complete.json"], check=False)
                if ready.returncode == 1:
                    time.sleep(8)
                    continue
                ready.check_returncode()
                # A generation may have completed between the queue read and complete marker.
                todo = subprocess.check_output([*ssh, f"{remote} heldout-queue {root}"], encoding="utf-8")
                if not todo:
                    return
            jobs = [pool.submit(evaluate, json.loads(line)) for line in todo.splitlines()]
            with subprocess.Popen([*ssh, f"{remote} heldout-import {root}"],
                                  stdin=subprocess.PIPE, text=True, encoding="utf-8") as writer:
                try:
                    for job in as_completed(jobs):
                        result = job.result()
                        writer.stdin.write(json.dumps({**result, "cli_version": version},
                                                      ensure_ascii=True) + "\n")
                        writer.stdin.flush()
                        print(f"Codex {result['id']}: {result['seconds']:.1f}s", flush=True)
                finally:
                    writer.stdin.close()
                if writer.wait():
                    raise RuntimeError("held-out import failed")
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

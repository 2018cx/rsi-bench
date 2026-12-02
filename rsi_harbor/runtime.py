"""Dual execution backends (LocalSandboxBackend & HarborCLIBackend) under one interface.

Both backends execute the exact same Harbor task layout and read the exact same
deterministic `reward.txt` / `reward.json` emitted by `tests/test.sh`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

from .task_format import HarborTaskDir, load_task_dir


SECRET_ENV_SUBSTRINGS = (
    "API_KEY",
    "API_TOKEN",
    "ACCESS_TOKEN",
    "AUTH_TOKEN",
    "SECRET",
    "PASSWORD",
    "PRIVATE_KEY",
    "CREDENTIAL",
    "COOKIE",
)


@dataclass
class TrialResult:
    """Unified deterministic execution outcome for any agent on a Harbor task."""

    task_id: str
    agent: str
    model: str | None
    backend: str
    reward: float
    passed: bool
    latency_seconds: float
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    error: bool = False
    error_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sanitized_env(extra: dict[str, str]) -> dict[str, str]:
    """Strip secrets from child process environments before running untrusted scripts."""
    safe: dict[str, str] = {}
    for key, val in os.environ.items():
        upper = key.upper()
        if any(token in upper for token in SECRET_ENV_SUBSTRINGS):
            continue
        safe[key] = val
    # Ensure the active Python venv is on PATH so `python3` resolves consistently.
    py_bin = str(Path(sys.executable).parent)
    safe["PATH"] = f"{py_bin}:{safe.get('PATH', '/usr/bin:/bin')}"
    safe["PYTHONNOUSERSITE"] = "1"
    safe["PYTHONDONTWRITEBYTECODE"] = "1"
    safe.update(extra)
    return safe


def _run_bash_script(
    script_path: Path,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: float,
) -> tuple[int, str, str, bool]:
    """Run a bash script in its own process group with guaranteed kill-on-timeout."""
    proc = subprocess.Popen(
        ["bash", str(script_path)],
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return proc.returncode, stdout, stderr, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        return -9, stdout or "", (stderr or "") + f"\n[TIMEOUT after {timeout_sec:.1f}s]", True


def _parse_reward(log_dir: Path) -> tuple[float, dict[str, Any], str]:
    """Read Harbor reward.txt (and optional reward.json) from verifier log dir."""
    reward_txt = log_dir / "reward.txt"
    reward_json = log_dir / "reward.json"
    extra: dict[str, Any] = {}

    if reward_json.is_file():
        try:
            extra["reward_json"] = json.loads(reward_json.read_text(encoding="utf-8"))
        except Exception as exc:
            extra["reward_json_error"] = str(exc)

    if not reward_txt.is_file():
        return 0.0, extra, "verifier did not write reward.txt"

    raw = reward_txt.read_text(encoding="utf-8").strip()
    if not raw:
        return 0.0, extra, "reward.txt is empty"

    try:
        value = float(raw.splitlines()[-1].strip())
    except ValueError:
        return 0.0, extra, f"invalid numeric reward.txt: {raw!r}"

    if not math.isfinite(value):
        return 0.0, extra, f"non-finite reward value: {value!r}"
    return value, extra, ""


# Signature for pluggable LLM/Agent runners executed inside the isolated workspace:
#   runner(task: HarborTaskDir, workspace_dir: Path, model: str) -> dict[str, Any]
AgentRunnerFn = Callable[[HarborTaskDir, Path, str], dict[str, Any]]


class ExecutionBackend(ABC):
    """Abstract runtime backend executing Harbor tasks identically in gate and eval."""

    name: str = "abstract"

    @abstractmethod
    def run_trial(
        self,
        task_dir: Path,
        agent: str,
        model: str | None = None,
        timeout_sec: float | None = None,
        agent_runner: AgentRunnerFn | None = None,
    ) -> TrialResult:
        """Run one isolated trial and return a deterministic TrialResult."""


class LocalSandboxBackend(ExecutionBackend):
    """Zero-Docker isolated local subprocess backend with Harbor-compatible semantics.

    Isolates workspace files, strips API secrets from subprocesses, copies `tests/`
    fresh after the agent finishes (matching Harbor's `environment_mode = "separate"`),
    and grades solely via `tests/test.sh` -> `$VERIFIER_LOG_DIR/reward.txt`.
    """

    name = "local"

    def __init__(self, pass_threshold: float = 1.0, default_agent_runner: AgentRunnerFn | None = None):
        self.pass_threshold = pass_threshold
        self.default_agent_runner = default_agent_runner

    def run_trial(
        self,
        task_dir: Path,
        agent: str,
        model: str | None = None,
        timeout_sec: float | None = None,
        agent_runner: AgentRunnerFn | None = None,
    ) -> TrialResult:
        task = load_task_dir(task_dir)
        agent_timeout = float(timeout_sec or task.agent_timeout_sec)
        verifier_timeout = float(task.verifier_timeout_sec)
        started = time.perf_counter()

        with tempfile.TemporaryDirectory(prefix=f"rsi_trial_{task.task_id}_") as tmp_root_str:
            tmp_root = Path(tmp_root_str)
            workspace = tmp_root / "workspace"
            logs_dir = tmp_root / "logs" / "verifier"
            tests_copy = tmp_root / "tests"
            logs_dir.mkdir(parents=True, exist_ok=True)

            if task.workspace_dir.is_dir():
                shutil.copytree(task.workspace_dir, workspace)
            else:
                workspace.mkdir(parents=True, exist_ok=True)

            agent_env = _sanitized_env({
                "WORKSPACE_DIR": str(workspace),
                "RSI_TASK_ID": task.task_id,
                "RSI_DOMAIN": task.domain,
            })

            agent_stdout = ""
            agent_stderr = ""
            agent_rc = 0
            agent_meta: dict[str, Any] = {}
            agent_error = False
            agent_error_reason = ""

            # Stage 1: Execute agent inside isolated workspace (tests/ NOT mounted yet!).
            if agent == "nop":
                pass
            elif agent == "oracle":
                agent_rc, agent_stdout, agent_stderr, timed_out = _run_bash_script(
                    task.solve_script_path.resolve(), workspace, agent_env, agent_timeout
                )
                if timed_out:
                    agent_error = True
                    agent_error_reason = f"oracle timed out after {agent_timeout:.1f}s"
            elif agent.startswith("script:"):
                script_path = Path(agent.split(":", 1)[1]).resolve()
                if not script_path.is_file():
                    return TrialResult(
                        task_id=task.task_id,
                        agent=agent,
                        model=model,
                        backend=self.name,
                        reward=0.0,
                        passed=False,
                        latency_seconds=time.perf_counter() - started,
                        exit_code=127,
                        error=True,
                        error_reason=f"script not found: {script_path}",
                    )
                agent_rc, agent_stdout, agent_stderr, timed_out = _run_bash_script(
                    script_path, workspace, agent_env, agent_timeout
                )
                if timed_out:
                    agent_meta["script_timeout"] = True
            elif agent == "llm":
                runner = agent_runner or self.default_agent_runner
                if runner is None:
                    return TrialResult(
                        task_id=task.task_id,
                        agent=agent,
                        model=model,
                        backend=self.name,
                        reward=0.0,
                        passed=False,
                        latency_seconds=time.perf_counter() - started,
                        exit_code=1,
                        error=True,
                        error_reason="agent='llm' requires an agent_runner callback",
                    )
                try:
                    agent_meta = dict(runner(task, workspace, model or "unknown") or {})
                except Exception as exc:
                    return TrialResult(
                        task_id=task.task_id,
                        agent=agent,
                        model=model,
                        backend=self.name,
                        reward=0.0,
                        passed=False,
                        latency_seconds=time.perf_counter() - started,
                        exit_code=1,
                        error=True,
                        error_reason=f"agent runner failed: {exc}",
                    )
            else:
                return TrialResult(
                    task_id=task.task_id,
                    agent=agent,
                    model=model,
                    backend=self.name,
                    reward=0.0,
                    passed=False,
                    latency_seconds=time.perf_counter() - started,
                    exit_code=2,
                    error=True,
                    error_reason=f"unsupported local agent spec: {agent!r}",
                )

            # Stage 2: Mount fresh clean tests/ after agent finishes and run tests/test.sh.
            shutil.copytree(task.path / "tests", tests_copy)
            verifier_env = _sanitized_env({
                "WORKSPACE_DIR": str(workspace),
                "TESTS_DIR": str(tests_copy),
                "VERIFIER_LOG_DIR": str(logs_dir),
                "RSI_TASK_ID": task.task_id,
                "RSI_DOMAIN": task.domain,
            })
            test_rc, test_stdout, test_stderr, test_timed_out = _run_bash_script(
                tests_copy / "test.sh", workspace, verifier_env, verifier_timeout
            )

            reward, reward_meta, parse_error = _parse_reward(logs_dir)
            elapsed = time.perf_counter() - started

            verifier_error = test_timed_out or bool(parse_error)
            error = agent_error or verifier_error
            reasons = [r for r in (agent_error_reason, "verifier timed out" if test_timed_out else "", parse_error) if r]

            passed = (not error) and (reward >= self.pass_threshold)
            return TrialResult(
                task_id=task.task_id,
                agent=agent,
                model=model,
                backend=self.name,
                reward=0.0 if error else reward,
                passed=passed,
                latency_seconds=round(elapsed, 4),
                exit_code=test_rc if test_rc != 0 else agent_rc,
                stdout=(agent_stdout + "\n--- VERIFIER ---\n" + test_stdout).strip()[:4000],
                stderr=(agent_stderr + "\n--- VERIFIER ---\n" + test_stderr).strip()[:4000],
                error=error,
                error_reason="; ".join(reasons),
                metadata={**agent_meta, **reward_meta, "agent_rc": agent_rc, "test_rc": test_rc},
            )


class HarborCLIBackend(ExecutionBackend):
    """Native `harbor run` backend for Docker / Daytona / Modal containerized trials.

    Delegates execution directly to the official `harbor` CLI so evolved tasks run
    identically with Claude Code, Codex CLI, OpenHands, oracle, and nop agents.
    """

    name = "harbor-cli"

    def __init__(
        self,
        harbor_bin: str = "harbor",
        environment_type: str | None = None,
        pass_threshold: float = 1.0,
    ):
        self.harbor_bin = harbor_bin
        self.environment_type = environment_type
        self.pass_threshold = pass_threshold

    def is_available(self) -> bool:
        return shutil.which(self.harbor_bin) is not None

    def run_trial(
        self,
        task_dir: Path,
        agent: str,
        model: str | None = None,
        timeout_sec: float | None = None,
        agent_runner: AgentRunnerFn | None = None,
    ) -> TrialResult:
        del agent_runner
        task = load_task_dir(task_dir)
        if not self.is_available():
            raise RuntimeError(
                f"Harbor CLI ({self.harbor_bin!r}) is not installed on PATH. "
                "Install with `uv tool install harbor` or use --backend local."
            )

        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"rsi_harbor_job_{task.task_id}_") as jobs_dir_str:
            jobs_dir = Path(jobs_dir_str)
            run_task_dir = task.path

            # For decoy/parent `script:<path>` trials, stage an ephemeral Harbor task
            # copy with that script swapped into `solution/solve.sh` and run `--agent oracle`!
            # This guarantees 100% identical Docker container & verifier execution.
            harbor_agent = agent
            if agent.startswith("script:"):
                script_path = Path(agent.split(":", 1)[1]).resolve()
                staged = jobs_dir / "staged_task"
                shutil.copytree(task.path, staged)
                shutil.copy2(script_path, staged / "solution" / "solve.sh")
                os.chmod(staged / "solution" / "solve.sh", 0o755)
                run_task_dir = staged
                harbor_agent = "oracle"

            cmd = [
                self.harbor_bin,
                "run",
                "-p",
                str(run_task_dir),
                "-a",
                harbor_agent,
                "--jobs-dir",
                str(jobs_dir / "jobs"),
            ]
            if model:
                cmd.extend(["-m", model])
            if self.environment_type:
                cmd.extend(["--env", self.environment_type])

            wall_timeout = float(timeout_sec or (task.agent_timeout_sec + task.verifier_timeout_sec + 60.0))
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=wall_timeout)
                timed_out = False
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = proc.communicate()
                timed_out = True

            elapsed = time.perf_counter() - started
            reward_files = list((jobs_dir / "jobs").rglob("reward.txt")) if (jobs_dir / "jobs").exists() else []
            if reward_files:
                reward, reward_meta, parse_error = _parse_reward(reward_files[0].parent)
            else:
                reward, reward_meta, parse_error = 0.0, {}, "no reward.txt produced by harbor run"

            error = timed_out or bool(parse_error)
            reasons = [r for r in ("harbor run timed out" if timed_out else "", parse_error) if r]
            return TrialResult(
                task_id=task.task_id,
                agent=agent,
                model=model,
                backend=self.name,
                reward=0.0 if error else reward,
                passed=(not error) and (reward >= self.pass_threshold),
                latency_seconds=round(elapsed, 4),
                exit_code=proc.returncode if not timed_out else -9,
                stdout=(stdout or "")[:4000],
                stderr=(stderr or "")[:4000],
                error=error,
                error_reason="; ".join(reasons),
                metadata={**reward_meta, "cmd": cmd},
            )

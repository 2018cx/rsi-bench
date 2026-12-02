"""Adversarial requirements for admitting a task to the benchmark."""

from . import sandbox
from .evaluator import extract_candidate
from .schema import GateResult, Task


STAGES = ("schema", "static_safety", "reference_pass", "solver_consistency",
          "trivial_rejection", "decoy_rejection", "parent_rejection")
TRIVIAL_ANSWERS = ("", "0", "{}", "pass")


def run_gate(task: Task | dict, parent_reference_solution: str | None = None,
             timeout: float = 5.0) -> GateResult:
    checks = dict.fromkeys(STAGES)

    def fail(stage: str, details: str) -> GateResult:
        checks[stage] = False
        return GateResult(False, stage, details, checks)

    try:
        if isinstance(task, Task):
            task.validate()
        else:
            task = Task.from_dict(task)
    except ValueError as exc:
        return fail("schema", str(exc))
    checks["schema"] = True

    safe, reason = sandbox.check_safety(task.verifier_code, allow_exec=task.track == "code",
                                        require_verify=True)
    if not safe:
        return fail("static_safety", f"verifier_code: {reason}")
    if task.reference_solver_code:
        safe, reason = sandbox.check_safety(task.reference_solver_code)
        if not safe:
            return fail("static_safety", f"reference_solver_code: {reason}")
    checks["static_safety"] = True

    def verify(candidate: str) -> sandbox.VerifierOutcome:
        return sandbox.verifier_outcome(task.verifier_code, candidate, task.track, timeout)

    if task.response_format == "json_answer" and "<answer>" in task.reference_solution.lower():
        return fail("reference_pass", "reference_solution must be raw untagged payload without <answer> tags")

    wrapped_ref = (
        f"```python\n{task.reference_solution}\n```"
        if task.response_format == "python_code"
        else f"<answer>{task.reference_solution}</answer>"
    )
    extracted_ref = extract_candidate(wrapped_ref, task.response_format)
    if not extracted_ref:
        return fail("reference_pass", "extract_candidate failed on wrapped reference_solution")

    reference = verify(extracted_ref)
    if not reference.passed:
        return fail("reference_pass", reference.reason)
    checks["reference_pass"] = True

    if task.reference_solver_code:
        solved, stdout = sandbox.run_solver(task.reference_solver_code, timeout)
        if not solved:
            return fail("solver_consistency", f"Solver failed: {stdout}")
        answer = stdout.strip()
        if not answer:
            return fail("solver_consistency", "Solver produced no answer")
        result = verify(answer)
        if not result.passed:
            return fail("solver_consistency", f"Solver stdout failed verification: {result.reason}")
        if task.track != "code" and answer != task.reference_solution:
            return fail("solver_consistency", "Solver stdout does not match reference_solution")
        checks["solver_consistency"] = True

    for stage, examples in (
        ("trivial_rejection", [(repr(answer), answer) for answer in TRIVIAL_ANSWERS]),
        ("decoy_rejection", [(f"decoy #{i}", answer)
                            for i, answer in enumerate(task.decoy_wrong_answers, 1)]),
        ("parent_rejection", [("parent reference", parent_reference_solution)]
         if task.generation >= 1 and parent_reference_solution is not None else []),
    ):
        if not examples:
            continue
        for label, answer in examples:
            result = verify(answer)
            if not result.completed:
                return fail(stage, f"{label} did not return a verdict: {result.reason}")
            if result.passed:
                return fail(stage, f"Verifier accepted {label}: {result.reason}")
        checks[stage] = True
    return GateResult(True, "", "ok", checks)

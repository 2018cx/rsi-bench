"""Create an easy SQL G0 with single-table tasks on the same four public databases."""

import argparse
from contextlib import closing
import hashlib
from pathlib import Path

from experiments.sql_meta_rsi import run, tasks
from experiments.sql_pilot import pilot


# Three elementary aggregate queries per database. Freeze the wording and SQL
# before running any model. IDs live outside BIRD's annotation ID space.
SEEDS = {
    "california_schools": (
        ("How many school-level SAT score records are there?",
         "The SAT record type code S denotes a school-level record.",
         "SELECT COUNT(*) FROM satscores WHERE rtype = 'S'"),
        ("How many free or reduced-price meal program records list Los Angeles as the county?",
         "Use the county name exactly as written in the question.",
         "SELECT COUNT(*) FROM frpm WHERE \"County Name\" = 'Los Angeles'"),
        ("What is the total number of SAT test takers across all school-level SAT records?",
         "The SAT record type code S denotes a school-level record.",
         "SELECT SUM(NumTstTakr) FROM satscores WHERE rtype = 'S'"),
    ),
    "formula_1": (
        ("How many race results have a finishing position order of 1?", "",
         "SELECT COUNT(*) FROM results WHERE positionOrder = 1"),
        ("How many points in total were scored in race results from starting grid position 1?", "",
         "SELECT SUM(points) FROM results WHERE grid = 1"),
        ("How many driver standings records report at least one win?", "",
         "SELECT COUNT(*) FROM driverStandings WHERE wins > 0"),
    ),
    "student_club": (
        ("How many event attendance records does the club have?", "Count records, including repeat attendees.",
         "SELECT COUNT(link_to_event) FROM attendance"),
        ("How many income entries record a positive amount?", "",
         "SELECT COUNT(*) FROM income WHERE amount > 0"),
        ("What is the total cost of all recorded club expenses?", "",
         "SELECT SUM(cost) FROM expense"),
    ),
    "superhero": (
        ("How many hero attribute score records are in the database?",
         "Count individual score records, including scores for different attributes of the same hero.",
         "SELECT COUNT(attribute_value) FROM hero_attribute"),
        ("How many hero attribute scores are at least 90?",
         "Count individual attribute scores, rather than unique heroes.",
         "SELECT COUNT(*) FROM hero_attribute WHERE attribute_value >= 90"),
        ("How many hero-to-power assignments are recorded?",
         "Count each assignment record, including repeated powers assigned to different heroes.",
         "SELECT COUNT(power_id) FROM hero_power"),
    ),
}


def prepare(pilot_root, output):
    rows = []
    receipt = []
    destinations = {}
    for database, prompts in SEEDS.items():
        original, *variants = pilot.databases(pilot_root, database)
        if hashlib.sha256(original.read_bytes()).hexdigest() != pilot.DATABASE_SHA256[database]:
            raise ValueError(f"{database}: unexpected source bytes")
        for question, evidence, sql in prompts:
            index = 100001 + len(rows)
            with closing(pilot.open_readonly(original)) as db:
                if len(tasks.read_set(db, sql, ())) != 1:
                    raise ValueError(f"{index}: calibration seed must use exactly one table")
            gold = pilot.query(original, sql)
            if not tasks.nondegenerate(gold):
                raise ValueError(f"{index}: empty reference")
            contrast = next((path for path in variants
                             if tasks.nondegenerate(result := pilot.query(path, sql))
                             and not pilot.equal(gold, result, False)), None)
            if contrast is None:
                raise ValueError(f"{index}: no informative contrast changes the result")
            rows.append({"question_id": index, "db_id": database, "question": question,
                         "evidence": evidence, "SQL": sql, "difficulty": "simple"})
            receipt.append({"question_id": index, "contrast": contrast.name})
        destinations[database] = (original, *variants)
    output.mkdir(parents=True, exist_ok=False)
    (output / "data").mkdir()
    (output / "data/db").mkdir()
    (output / "variants").mkdir()
    for database, (original, *variants) in destinations.items():
        (output / "data/db" / original.name).symlink_to(original)
        for variant in variants:
            (output / "variants" / variant.name).symlink_to(variant)
    annotations = output / "data/mini_dev_sqlite.jsonl"
    pilot.write_lines(annotations, rows)
    pilot.write_lines(output / "selection.jsonl", [
        {"question_id": row["question_id"], "ordered": False} for row in rows
    ])
    run.put(output / "data/manifest.json", {
        "cohort": "single-table calibration",
        "seed_count": len(rows), "seeds_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
        "source_manifest": hashlib.sha256((pilot_root / "data/manifest.json").read_bytes()).hexdigest(),
        "receipt": receipt,
    })
    print(f"{len(rows)} single-table seeds frozen before model inference", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.pilot_root.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()

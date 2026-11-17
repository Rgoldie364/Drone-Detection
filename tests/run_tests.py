"""Run the documented cases and write explicit pass/fail/skip JSON evidence."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


class CaseResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = {}

    def startTest(self, test):
        super().startTest(test)
        self.started = time.perf_counter()
        self.records[test.id()] = {"test": test.id(), "status": "running"}

    def mark(self, test, status, detail=None):
        record = self.records[test.id()]
        # Preserve failures if multiple subtests report outcomes.
        if record["status"] not in ("failed", "error"):
            record["status"] = status
        if detail:
            record.setdefault("details", []).append(detail)

    def addSuccess(self, test):
        super().addSuccess(test)
        self.mark(test, "passed")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.mark(test, "failed", self._exc_info_to_string(err, test))

    def addError(self, test, err):
        super().addError(test, err)
        self.mark(test, "error", self._exc_info_to_string(err, test))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.mark(test, "skipped", reason)

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.mark(test, "failed" if issubclass(err[0], test.failureException) else "error",
                      str(subtest) + "\n" + self._exc_info_to_string(err, subtest))

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.mark(test, "expected_failure", self._exc_info_to_string(err, test))

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.mark(test, "unexpected_success")

    def stopTest(self, test):
        self.records[test.id()]["duration_seconds"] = round(time.perf_counter()-self.started, 4)
        super().stopTest(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-ai", action="store_true", help="Fail if AI dependencies or any documented test are skipped")
    parser.add_argument("--report", type=Path, default=ROOT / "test-results" / "latest.json")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "tests" / "test_cases.json").read_text(encoding="utf-8"))
    versions, unavailable = {}, []
    for name in ("torch", "numpy", "PIL"):
        try:
            module = importlib.import_module(name)
            versions[name] = module.__version__
        except (ImportError, OSError) as error:
            versions[name] = None
            unavailable.append(f"{name}: {error}")
    report = {"schema_version": 1, "started_at": datetime.now(timezone.utc).isoformat(),
              "python": platform.python_version(), "platform": platform.system(),
              "dependencies": versions, "require_ai": args.require_ai,
              "application_baseline": manifest["application_baseline"],
              "input_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                               for p in manifest["source_files"]},
              "manual_cases": [{"case_id": c["id"], "status": "not_run"} for c in manifest["manual"]]}
    if args.require_ai and unavailable:
        report.update(status="blocked", errors=unavailable, summary={}, cases=[])
        code = 2
    else:
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_*.py")
        tests = [test.id() for test in flatten(suite)]
        cases = manifest["automated"]
        mapping = {case["test"]: case for case in cases}
        ids = [case["id"] for case in cases] + [case["id"] for case in manifest["manual"]]
        if (set(tests) != set(mapping) or len(tests) != len(set(tests))
                or len(mapping) != len(cases) or len(ids) != len(set(ids))):
            report.update(status="blocked", errors=["Catalog and discovered tests differ.",
                         {"undocumented": sorted(set(tests)-set(mapping)),
                          "missing": sorted(set(mapping)-set(tests))}], summary={}, cases=[])
            code = 2
        else:
            result = unittest.TextTestRunner(verbosity=2, resultclass=CaseResult).run(suite)
            records = [dict(record, case_id=mapping[name]["id"]) for name, record in result.records.items()]
            counts = dict(Counter(record["status"] for record in records))
            strict_ok = all(record["status"] == "passed" for record in records)
            ok = result.wasSuccessful() and (not args.require_ai or strict_ok)
            report.update(status=("passed" if strict_ok else "incomplete") if ok else "failed",
                          summary={"total": result.testsRun, **counts}, cases=records)
            code = 0 if ok else 1
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(f"Test report: {args.report.resolve()}")
    if report.get("errors"):
        print(json.dumps(report["errors"], indent=2), file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

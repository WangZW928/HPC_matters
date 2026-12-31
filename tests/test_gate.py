"""Only synthetic records. This suite makes no scientific claims."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import tomllib
import unittest

from tools import gate

TEMPLATES = Path(__file__).resolve().parents[1] / "templates"


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.git("init", "-q")
        self.index = self.root / "migration.toml"
        self.index.write_text(f'baseline = "{"a"*40}"\nroot = "old"\n[items]\n')
        for folder in ("plans", "oracles", "evidence", "src"):
            (self.root / folder).mkdir()
        self.plan = self.root / "plans/sample.toml"
        self.oracle = self.root / "oracles/sample.toml"
        self.record = self.root / "evidence/sample.json"
        self.source = self.root / "src/example.txt"

    def check(self, target=None):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return gate.audit(self.root, target)

    def setup_plan(self, stage="research"):
        self.source.write_text("synthetic input")
        text = (TEMPLATES / "plan.toml").read_text()
        for key, value in tomllib.loads(text).items():
            if key in gate.PLAN_TEXT:
                text = text.replace(value, "synthetic " + key)
        self.plan.write_text(text.replace('"research"', f'"{stage}"')
                            .replace('inputs = []', 'inputs = ["src/example.txt"]'))

    def setup_measurements(self, stage="supported"):
        self.setup_plan(stage)
        template = (TEMPLATES / "oracle.toml").read_text()
        blocks = []
        for index, group in enumerate(gate.GATES):
            op = ("==", "<=", ">=", "<=")[index]
            block = template.replace("<metric_id>", group).replace("<group>", group)
            block = block.replace("<comparison>", op).replace('"<number>"', '1')
            block = block.replace("<单位或无量纲约定>", "1")
            block = block.replace("<独立参照的版本、工况、采样和误差定义>", "synthetic")
            blocks.append(block)
        self.oracle.write_text("\n".join(blocks))
        digest = gate.fingerprint(self.root, "sample", *gate.contract(self.root, "sample"))
        self.data = dict(revision=self.commit(), fingerprint=digest, environment="test", artifact="test",
                         values={key: 1 for key in gate.GATES})
        self.assertEqual(self.data.keys(), json.loads((TEMPLATES / "evidence.json").read_text()).keys())
        self.save()

    def save(self):
        self.record.write_text(json.dumps(self.data))

    def test_archived_signed_measurement(self):
        self.setup_measurements()
        self.data["values"]["verification"] = -1
        self.save()
        self.assertFalse(self.check())
        self.oracle.write_text(self.oracle.read_text().replace(
            'name = "verification"', 'name = "verification"\nsigned = true'))
        self.data["revision"] = self.commit()
        self.data["fingerprint"] = gate.fingerprint(self.root, "sample", *gate.contract(self.root, "sample"))
        self.save()
        self.assertTrue(self.check())

    def test_shared_manifest_is_checked_in_both_trees(self):
        self.setup_plan()
        folder = self.root / "plans/inputs"
        folder.mkdir()
        manifest = folder / "core.toml"
        manifest.write_text('inputs = ["src/example.txt"]')
        self.plan.write_text(self.plan.read_text().replace('src/example.txt', '@core'))
        tree = gate.Tree(self.root, self.commit())
        plan, _ = gate.contract(self.root, "sample", tree)
        self.assertIn("src/example.txt", plan["inputs"])
        manifest.write_text('inputs = ["src/missing.txt"]')
        with self.assertRaisesRegex(ValueError, "plain repository file"):
            gate.contract(self.root, "sample")
        self.assertEqual(plan, gate.contract(self.root, "sample", tree)[0])

    def test_empty_is_not_a_release(self):
        self.assertTrue(self.check())
        with self.assertRaisesRegex(ValueError, "unknown capability"):
            self.check("sample")

    def test_research_can_be_inconclusive(self):
        self.setup_plan()
        self.assertTrue(self.check())
        self.assertFalse(self.check("sample"))
        self.setup_measurements("research")
        self.data["values"]["verification"] = 2
        self.save()
        self.assertTrue(self.check())
        self.assertEqual(gate.evaluate(self.root, "sample")[1]["verification"], "FAIL")

    def test_candidate_requires_implementation_and_verification(self):
        self.setup_measurements("candidate")
        del self.data["values"]["performance"]
        self.data["values"]["validation"] = 0
        self.save()
        self.assertTrue(self.check())
        self.assertFalse(self.check("sample"))
        self.data["values"]["verification"] = 2
        self.save()
        self.assertFalse(self.check())

    def test_promotion_checks_every_group(self):
        self.setup_measurements("candidate")
        self.setup_plan("supported")
        self.assertTrue(self.check("sample"))
        for group in gate.GATES:
            with self.subTest(group=group):
                del self.data["values"][group]
                self.save()
                self.assertFalse(self.check())
                self.data["values"][group] = 1

    def test_failed_and_malformed_measurements(self):
        self.setup_measurements()
        for value in (2, True, "1", float("nan"), float("inf")):
            self.data["values"]["performance"] = value
            self.save()
            self.assertFalse(self.check())
        self.record.write_text('{"values": {}, "values": {}}')
        self.assertFalse(self.check())

    def test_changed_input_or_oracle_invalidates_evidence(self):
        for part in ("source", "oracle", "plan"):
            self.setup_measurements()
            path = getattr(self, part)
            path.write_text(path.read_text().replace("synthetic", "changed"))
            self.assertFalse(self.check())
            self.assertEqual(gate.evaluate(self.root, "sample")[1]["verification"], "STALE")

    def test_migration_needs_a_separate_comparison(self):
        with self.index.open("a") as f:
            f.write('[items.sample]\nentry="old"\nreference="sample"\ngoal="compare"\n')
        self.setup_measurements()
        self.assertFalse(self.check("sample"))
        with self.oracle.open("a") as f:
            f.write('[[checks]]\nname="delta"\ngate="compatibility"\nreference="old"\n'
                    'unit="1"\nop="<="\nlimit=0.01\n')
        self.data["fingerprint"] = gate.fingerprint(self.root, "sample", *gate.contract(self.root, "sample"))
        self.data["revision"] = self.commit()
        self.data["values"]["delta"] = 0.001
        self.save()
        self.assertTrue(self.check("sample"))
        self.index.write_text(self.index.read_text().replace("a"*40, "b"*40))
        self.assertFalse(self.check("sample"))

    def test_template_does_not_prove_support(self):
        self.plan.write_text((TEMPLATES / "plan.toml").read_text())
        self.assertFalse(self.check())
        self.setup_plan("supported")
        self.assertFalse(self.check())

    def test_retirement_keeps_decision(self):
        self.setup_measurements()
        self.setup_plan("retired")
        self.assertFalse(self.check())
        self.record.unlink()
        self.source.unlink()
        self.assertTrue(self.check())
        self.assertFalse(self.check("sample"))

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def commit(self):
        self.git("add", "-A")
        self.git("-c", "user.name=Test", "-c", "user.email=dev@example.invalid",
                 "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-qm", "test")
        return self.git("rev-parse", "HEAD")

    def test_verify_revision_and_snapshot(self):
        self.setup_measurements()
        original = self.data["revision"]
        self.data["revision"] = self.git("rev-parse", "HEAD:src/example.txt")
        self.save()
        self.assertFalse(self.check())
        self.source.write_text("different source")
        self.data["revision"] = self.commit()
        self.source.write_text("synthetic input")
        self.save()
        self.assertFalse(self.check())
        self.data["revision"] = original
        self.save()
        self.assertTrue(self.check())
        self.data["revision"] = "0"*40
        self.save()
        self.assertFalse(self.check())

    def test_staged_changes_and_initial_push(self):
        self.setup_measurements("candidate")
        base = self.commit()
        (self.root/"tests").mkdir()
        self.source.write_text("new implementation")
        (self.root/"tests/probe.py").write_text("changed oracle")
        self.git("add", "-A")
        with self.assertRaisesRegex(ValueError, "separate changes"):
            gate.check_change(self.root, "HEAD")
        self.commit()
        with self.assertRaisesRegex(ValueError, "mixed policy"):
            gate.check_initial_push(self.root, base)
        with self.assertRaisesRegex(ValueError, "empty base"):
            gate.check_change(self.root, "0"*40)

    def test_research_requires_checks_and_registered_test(self):
        self.setup_measurements("research")
        base = self.commit()
        with self.assertRaisesRegex(ValueError, "unregistered"):
            gate.check_change(self.root, base)
        (self.root/"tests").mkdir()
        (self.root/"tests/test.py").write_text("probe")
        self.plan.write_text(self.plan.read_text().replace('example.txt"]','example.txt", "tests/test.py"]'))
        self.commit()
        gate.check_change(self.root, base)
        other = self.root/"src/new.cpp"
        other.write_text("new")
        self.git("add", "src/new.cpp")
        self.plan.write_text(self.plan.read_text().replace('example.txt",', 'example.txt", "src/new.cpp",'))
        with self.assertRaisesRegex(ValueError, "unregistered"):
            gate.check_change(self.root, "HEAD")
        self.git("add", "plans")
        gate.check_change(self.root, "HEAD")

    def test_index_audit_ignores_worktree(self):
        self.setup_measurements("candidate")
        self.data["values"].pop("performance")
        self.save()
        self.commit()
        self.setup_plan("supported")
        self.git("add", "plans")
        self.setup_plan("candidate")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertFalse(gate.audit(self.root,tree=gate.check_change(self.root, "HEAD")))
            self.git("add", "plans")
            self.setup_plan("supported")
            self.assertTrue(gate.audit(self.root,tree=gate.check_change(self.root, "HEAD")))

    def test_initial_push_includes_side_branch(self):
        self.setup_measurements("candidate")
        base = self.commit()
        branch = self.git("branch", "--show-current")
        self.git("checkout", "-qb", "side")
        self.source.write_text("new code")
        original = self.oracle.read_text()
        self.oracle.write_text(original+"\n")
        self.commit()
        self.oracle.write_text(original)
        self.commit()
        self.git("checkout", "-q", branch)
        self.git("-c", "user.name=Test", "-c", "user.email=dev@example.invalid",
                 "merge", "--no-ff", "-qm", "branch", "side")
        with self.assertRaisesRegex(ValueError, "mixed policy"):
            gate.check_initial_push(self.root, base)

    def test_duplicate_matrix_check(self):
        self.setup_measurements()
        oracle = self.oracle.read_text()
        self.oracle.write_text('backends = ["serial","mpi"]\n'+oracle+oracle)
        with self.assertRaisesRegex(ValueError, "duplicate check"):
            gate.contract(self.root, "sample")

    def test_cuda_matrix_preserves_cpu_requirements(self):
        self.setup_measurements()
        raw = self.oracle.read_text()
        self.oracle.write_text('backends = ["serial","mpi","cuda"]\n' + raw)
        _, checks = gate.contract(self.root, "sample")
        self.assertEqual(set(checks), {b+"_"+k for b in ("serial", "mpi", "cuda")
                                      for k in gate.GATES})
        for matrix in (["cuda"], ["serial", "cuda"], ["serial", "mpi", "mpi"],
                       ["serial", "mpi", "unknown"], []):
            self.oracle.write_text("backends = " + json.dumps(matrix) + "\n" + raw)
            with self.assertRaisesRegex(ValueError, "backend matrix"):
                gate.contract(self.root, "sample")

    def test_live_candidate_can_be_promoted(self):
        self.setup_measurements("candidate")
        self.record.unlink()
        self.addCleanup(gate.LIVE.discard, "sample")
        gate.LIVE.add("sample")
        self.assertEqual(gate.evaluate(self.root,"sample")[1]["implementation"], "PENDING")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            gate.evaluate(self.root, "sample", {"sample":{"implementation":1}})
        checks = gate.daily_checks(gate.contract(self.root,"sample")[1])
        self.assertEqual(set(checks), {"implementation","verification"})
        runs = {"sample": {k:1 for k in checks}}
        self.assertEqual(gate.evaluate(self.root,"sample",runs)[1]["verification"], "PASS")
        runs["sample"]["verification"] = 2
        self.assertEqual(gate.evaluate(self.root,"sample",runs)[1]["verification"], "FAIL")
        self.setup_plan("supported")
        self.save()
        self.assertTrue(self.check("sample"))

    def test_empty_directory_markers(self):
        self.git("init", "-q")
        base = self.commit()
        for folder in ("src/numerics/time", "applications/avwis", "cmake"):
            path = self.root / folder
            path.mkdir(parents=True)
            (path / ".gitkeep").touch()
        self.index.write_text(self.index.read_text() + "\n")
        markers = self.commit()
        gate.check_change(self.root, base)

        marker = self.root / "cmake/.gitkeep"
        marker.write_text("\n")
        nonempty = self.commit()
        marker.write_bytes(b"")
        self.git("add", "cmake/.gitkeep")  # An empty index entry cannot hide nonempty HEAD.
        with self.assertRaisesRegex(ValueError, "unregistered"):
            gate.check_change(self.root, markers)
        self.index.write_text(self.index.read_text() + "\n")
        restored = self.commit()
        with self.assertRaisesRegex(ValueError, "separate changes"):
            gate.check_change(self.root, nonempty)
        self.git("update-index", "--chmod=+x", "cmake/.gitkeep")
        with self.assertRaisesRegex(ValueError, "unregistered"):
            gate.check_change(self.root, restored)
        marker.unlink()
        marker.symlink_to("../applications/avwis/.gitkeep")
        self.commit()
        with self.assertRaisesRegex(ValueError, "unregistered"):
            gate.check_change(self.root, restored)
        marker.unlink()
        (self.root / "src/empty.cpp").touch()
        self.commit()
        with self.assertRaisesRegex(ValueError, "unregistered"):
            gate.check_change(self.root, restored)

    def test_marker_cannot_qualify_as_implementation(self):
        self.setup_measurements("candidate")
        (self.root / "src/.gitkeep").touch()
        self.plan.write_text(self.plan.read_text().replace("src/example.txt", "src/.gitkeep"))
        with self.assertRaisesRegex(ValueError, "register implementation"):
            gate.contract(self.root, "sample")

    def test_change_is_checked_against_history(self):
        self.git("init", "-q")
        self.setup_measurements("candidate")
        base = self.commit()
        self.source.write_text("v2")
        v2 = self.commit()
        gate.check_change(self.root, base)
        self.oracle.write_text(self.oracle.read_text() + "\n")
        rules = self.commit()
        with self.assertRaisesRegex(ValueError, "separate changes"):
            gate.check_change(self.root, base)
        gate.check_change(self.root, v2)
        (self.root / "src/other.txt").write_text("unregistered")
        self.commit()
        with self.assertRaisesRegex(ValueError, "unregistered"):
            gate.check_change(self.root, rules)
        self.plan.unlink()
        self.commit()
        with self.assertRaisesRegex(ValueError, "retain"):
            gate.check_change(self.root, rules)


if __name__ == "__main__":
    unittest.main()

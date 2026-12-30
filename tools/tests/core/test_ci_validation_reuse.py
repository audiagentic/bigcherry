import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

CI_SCRIPTS = Path(__file__).resolve().parents[3] / ".github/scripts"
sys.path.insert(0, str(CI_SCRIPTS))

from ci_validation_reuse import Check, git, input_key, observed_job_image, previous_base_has_same_inputs, ran_check, reusable_prior_jobs
from payload_identity import main as run_packaged_tests, packed_members_key


class ReuseTests(unittest.TestCase):
    check = Check("host-scheduler", "radiance / validation (host-scheduler)",
                  "Run the validation in the ROCm image", ("engines/radiance/**", "workflow.yml"))
    image = "ghcr.io/audiagentic/bigcherry-radiance-build@sha256:" + "a" * 64
    lane = "radiance:stock:linux-radiance"

    def setUp(self):
        work = Path(__file__).resolve().parents[3] / "work"
        work.mkdir(exist_ok=True)
        temp = TemporaryDirectory(dir=work)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        git(self.root, "init", "-b", "main")
        git(self.root, "config", "user.name", "Fixture")
        git(self.root, "config", "user.email", "ci@example.invalid")
        self.commit("engines/radiance/sched.cpp", "old")

    def commit(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-m", "fixture")
        return git(self.root, "rev-parse", "HEAD").decode().strip()

    def identity(self, revision, *, image=None):
        return input_key(self.root, revision, self.check, image=image or self.image, lane=self.lane)

    def test_unrelated_docs_do_not_change_the_key(self):
        first = self.identity("HEAD")
        self.commit("docs/notes.md", "notes")
        self.assertEqual(first, self.identity("HEAD"))
        self.assertNotEqual(first, self.identity("HEAD", image=self.image[:-1] + "b"))
        self.commit("workflow.yml", "new check")
        self.assertNotEqual(first, self.identity("HEAD"))
        first = self.identity("HEAD")
        self.commit("engines/radiance/sched.cpp", "new")
        self.assertNotEqual(first, self.identity("HEAD"))

    def test_base_moved_over_docs_allows_reuse_but_changed_then_reverted_input_does_not(self):
        git(self.root, "switch", "-c", "feature")
        head = self.commit("workflow.yml", "new check")
        git(self.root, "switch", "main")
        docs = self.commit("docs/notes.md", "new docs")
        self.assertTrue(previous_base_has_same_inputs(self.root, head, docs, self.check))
        self.commit("engines/radiance/sched.cpp", "temporary")
        reverted = self.commit("engines/radiance/sched.cpp", "old")
        self.assertEqual(self.identity(docs), self.identity(reverted))
        self.assertFalse(previous_base_has_same_inputs(self.root, head, reverted, self.check))

    def test_failed_forked_or_skipped_jobs_provide_no_proof(self):
        repo = "audiagentic/bigcherry"
        head = "b" * 40
        run = {"id": 71, "repository": {"full_name": repo}, "head_repository": {"full_name": repo},
               "event": "pull_request", "head_sha": head, "path": ".github/workflows/pr-ci.yml",
               "status": "completed", "conclusion": "success"}
        step = {"name": self.check.step, "status": "completed", "conclusion": "success"}
        job = {"run_id": 71, "head_sha": head, "name": self.check.job, "status": "completed",
               "conclusion": "success", "steps": [step]}
        self.assertTrue(ran_check(run, [job], repo=repo, head=head, check=self.check))
        for other in (
            run | {"head_repository": {"full_name": "other/bigcherry"}},
            run | {"head_sha": "c" * 40},
            run | {"conclusion": "failure"},
            run | {"path": ".github/workflows/other.yml"},
        ):
            self.assertFalse(ran_check(other, [job], repo=repo, head=head, check=self.check))
        self.assertFalse(ran_check(run, [job | {"steps": [step | {"conclusion": "skipped"}]}],
                                   repo=repo, head=head, check=self.check))

    def test_image_marker_is_distinct_from_other_container_pulls(self):
        digest = b"sha256:" + b"a" * 64
        log = b"Digest: sha256:" + b"b" * 64 + b"\nCI_VALIDATION_IMAGE " + digest + b"\n"
        self.assertEqual(observed_job_image(log), digest.decode())
        with self.assertRaisesRegex(ValueError, "one validation SDK image digest"):
            observed_job_image(log + b"CI_VALIDATION_IMAGE sha256:" + b"c" * 64)

    def test_api_failure_causes_a_fresh_run(self):
        parent = git(self.root, "rev-parse", "HEAD").decode().strip()
        commit = self.commit("docs/notes.md", "new")
        with patch("ci_validation_reuse.successful_pr_runs", side_effect=subprocess.CalledProcessError(1, "gh")):
            proof = reusable_prior_jobs(self.root, repo="audiagentic/bigcherry", main_commit=commit,
                                        parent=parent, checks=(self.check,), image=self.image, lane=self.lane)
        self.assertEqual(proof, {})

    def test_packaged_build_reuses_only_when_both_payloads_match(self):
        seals = {"tested": "a" * 64, "packaged": "b" * 64}
        proof = {"run": 42, **seals}
        args = ["payload_identity.py", "--root", str(self.root), "--build", str(self.root),
                "--scratch", str(self.root)]
        with (patch("sys.argv", args),
              patch("payload_identity.runtime_payload_identity", return_value=seals),
              patch("payload_identity.subprocess.run") as component_tests,
              patch.dict("os.environ", {"CI_RUNTIME_PROOF": json.dumps(proof)})):
            run_packaged_tests()
            component_tests.assert_not_called()
            with patch.dict("os.environ", {"CI_RUNTIME_PROOF": json.dumps(proof | {"packaged": "c" * 64})}):
                run_packaged_tests()
            component_tests.assert_called_once()
            self.assertIn("--suite", component_tests.call_args.args[0])

    def test_one_shipped_library_byte_changes_the_payload_key(self):
        library = self.root / "libfixture.so"
        library.write_bytes(b"m")
        files = {"radiance_home/kernels/libfixture.so": library}
        first = packed_members_key(files)
        library.write_bytes(b"n")
        self.assertNotEqual(first, packed_members_key(files))

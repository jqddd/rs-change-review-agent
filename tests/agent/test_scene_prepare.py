"""Exercise local Job preparation and the actual six-action boundary offline."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from agent_framework.scene_runtime import main as run_cli, open_job
from mcp_services.scene_c.server import _DESCRIPTIONS
from scripts.scene_c_prepare import prepare


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class ScenePrepareTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        private = TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name).resolve()
        self.before, self.after = self.root / "before.png", self.root / "after.png"
        Image.new("RGB", (16, 16), "white").save(self.before)
        Image.new("RGB", (16, 16), "black").save(self.after)
        self.deployment = self.write_json("deployment.json", {"services": {}, "backends": {}})
        self.options = {
            "deployment": self.deployment,
            "deployment_sha256": digest(self.deployment),
            "request_id": "offline-01",
            "before": self.before,
            "after": self.after,
            "target": (0, 0, 16, 16),
            "intent": "strict",
            "output": self.root / "job",
        }

    def write_json(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def prepare(self, **overrides):
        return prepare(**(self.options | overrides))

    def registration_options(self):
        manifest = self.write_json("reviewed-manifest.json", {"request": "offline-01"})
        record = self.write_json("reviewed-registration.json", {
            "id": "offline-01", "target": [0, 0, 16, 16], "intent": "strict",
            "declared_source": "levir", "before_sha256": digest(self.before), "after_sha256": digest(self.after),
            "manifest_sha256": digest(manifest), "source": "levir", "source_conflict": False, "same_parent": True,
            "temporal_pair": True, "published_grid_comparable": False,
        })
        return dict(manifest=manifest, registration=record, registration_sha256=digest(record), declared_source="levir")

    async def test_empty_deployment_retains_unverified_source_and_enforces_action_boundary(self):
        job_path, pin = self.prepare(mcp=True, declared_source="levir")
        self.assertEqual(digest(job_path), pin)
        self.assertEqual((job_path.parent / "job.sha256").read_text().strip(), pin)
        self.assertEqual({path.name for path in job_path.parent.iterdir()}, {"job.json", "job.sha256", "mcp.json"})
        job = json.loads(job_path.read_bytes())
        self.assertIsNone(job["registration"])
        self.assertEqual(job["request"]["declared_source"], "levir")
        self.assertEqual((job["request"]["before_sha256"], job["request"]["after_sha256"]),
                         (digest(self.before), digest(self.after)))
        work = Path(job["work"])
        self.assertFalse(work.exists())
        mcp = json.loads((job_path.parent / "mcp.json").read_bytes())
        self.assertEqual(set(mcp["mcpServers"]), {"scene_c"})
        self.assertEqual(mcp["mcpServers"]["scene_c"]["args"][-4:], ["--job", str(job_path), "--sha256", pin])
        self.assertEqual(tuple(_DESCRIPTIONS), ("inspect", "geometry", "detect", "review", "statistics", "diagnose"))

        async with open_job(job_path, pin) as runtime:
            self.assertEqual((await runtime.act("geometry"))["reason"], "step_out_of_order")
            self.assertEqual((await runtime.act("inspect", before=str(self.after)))["reason"], "invalid_action_parameters")
            self.assertEqual((await runtime.act("invoke"))["reason"], "unknown_action")
            reply = await runtime.run_fixed()
            self.assertEqual((reply["outcome"], reply["reason"]), ("diagnosis", "source_registration_missing"))
        self.assertEqual(list((work / "mcp-calls").iterdir()), [])

    def test_runtime_cli_exit_one_is_the_expected_unregistered_diagnosis(self):
        path, pin = self.prepare()
        stdout = StringIO()
        with redirect_stdout(stdout):
            code = run_cli(["--job", str(path), "--sha256", pin])
        result = json.loads(stdout.getvalue())
        self.assertEqual((code, result["outcome"], result["reason"]),
                         (1, "diagnosis", "source_registration_missing"))

    def test_job_is_exclusive_and_order_changes_bindings_and_local_manifest(self):
        original, pin = self.prepare()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(digest(original), pin)

        reversed_path, _ = self.prepare(before=self.after, after=self.before, output=self.root / "reversed")
        first = json.loads(original.read_bytes())["request"]
        second = json.loads(reversed_path.read_bytes())["request"]
        self.assertEqual((first["before"], first["after"]), (second["after"], second["before"]))
        self.assertEqual(first["before_sha256"], second["after_sha256"])
        self.assertNotEqual(first["manifest_sha256"], second["manifest_sha256"])

    async def test_runtime_rejects_input_bytes_changed_after_preparation(self):
        job_path, pin = self.prepare()
        Image.new("RGB", (16, 16), "green").save(self.after)
        with self.assertRaisesRegex(ValueError, "after digest"):
            async with open_job(job_path, pin):
                self.fail("Runtime accepted modified pixels")

    def test_preserves_independent_registration_and_rejects_wrong_order_or_manifest(self):
        options = self.registration_options()
        job_path, _ = self.prepare(**options)
        job = json.loads(job_path.read_bytes())
        self.assertEqual(job["registration"], json.loads(options["registration"].read_bytes()))
        self.assertEqual(job["request"]["manifest_sha256"], digest(options["manifest"]))

        output = self.root / "invalid-registration"
        with self.assertRaisesRegex(ValueError, "Registration does not bind"):
            self.prepare(**options, before=self.after, after=self.before, output=output)
        self.assertFalse(output.exists())
        options["manifest"].write_text("edited manifest", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Registration does not bind"):
            self.prepare(**options, output=output)
        self.assertFalse(output.exists())

    def test_registration_requires_independent_pin_and_manifest(self):
        options = self.registration_options()
        for override, expected in (
            ({"manifest": None}, "require the manifest"),
            ({"registration_sha256": None}, "must be given together"),
            ({"registration_sha256": "0" * 64}, "Registration SHA-256"),
        ):
            with self.subTest(override=override):
                with self.assertRaisesRegex(ValueError, expected):
                    self.prepare(**(options | override))
                self.assertFalse(self.options["output"].exists())

    def test_rejects_unapproved_deployment_digest_or_fields(self):
        with self.assertRaisesRegex(ValueError, "Deployment SHA-256"):
            self.prepare(deployment_sha256="0" * 64)
        bad = self.write_json("extra.json", {"backends": {}, "services": {}, "extra": True})
        with self.assertRaisesRegex(ValueError, "Invalid deployment fields"):
            self.prepare(deployment=bad, deployment_sha256=digest(bad))
        self.assertFalse(self.options["output"].exists())

    def test_service_preflight_requires_pins_and_contract_fields(self):
        command = Path(sys.executable).absolute()
        entry = Path(__file__).resolve()
        service = {
            "command": str(command), "args": ["-B", str(entry)], "cwd": str(entry.parent),
            "command_sha256": digest(command), "entry_sha256": digest(entry),
            "tools": ["rs_inspect_pair_grid"],
        }
        failures = (
            ({key: value for key, value in service.items() if key != "entry_sha256"}, "Expected pinned"),
            (service | {"entry_sha256": "0" * 64}, "entry_sha256 does not match"),
            (service | {"args": ["server.py"]}, "absolute local file path"),
            (service | {"cwd": "."}, "absolute local path"),
            (service | {"url": "http://localhost/"}, "approved service fields"),
            (service | {"env": {"UNAPPROVED_KEY": "fixture"}}, "outside the deployment contract"),
            (service | {"env": {"FOTBCD_OUTPUT": str(self.root)}}, "outside the deployment contract"),
            (service | {"tools": ["detect"]}, "Invalid deployment tool allowlist"),
        )
        for fields, expected in failures:
            with self.subTest(expected=expected, fields=fields.keys()):
                config = self.write_json("approval.json", {"services": {"scene_review": fields}, "backends": {}})
                with self.assertRaisesRegex(ValueError, expected):
                    self.prepare(deployment=config, deployment_sha256=digest(config))
                self.assertFalse(self.options["output"].exists())

        config = self.write_json("approval.json", {"services": {"scene_review": service}, "backends": {}})
        job_path, _ = self.prepare(deployment=config, deployment_sha256=digest(config))
        self.assertEqual(json.loads(job_path.read_bytes())["services"]["scene_review"], service)

"""Bind ordered RSPi uploads to approved Scene C jobs."""

import asyncio
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from agent_framework import scene_runtime
from scripts.scene_c_prepare import _approved_json, _file_hash, _json_bytes


def _diagnosis(reason):
    return {"outcome": "diagnosis", "reason": reason, "public_delivery": False}


class _ActiveJob:
    def __init__(self, job_path, digest, references=None, mode=None):
        self.mode = mode
        self._queue = asyncio.Queue()
        self._ready = asyncio.get_running_loop().create_future()
        self._lock = asyncio.Lock()
        self.task = asyncio.create_task(self._run(job_path, digest, references))

    async def _run(self, job_path, digest, references):
        pending = self._ready
        try:
            # Keep the transport context and every action in the owning task.
            options = {} if references is None else {"references": references}
            if self.mode is not None:
                options["web_mode"] = self.mode
            async with scene_runtime.open_job(job_path, digest, **options) as runtime:
                pending.set_result(None)
                while command := await self._queue.get():
                    action, arguments, pending = command
                    reply = await runtime.act(action, **arguments)
                    if reply["outcome"] in scene_runtime._TERMINAL:
                        break
                    if not pending.done():
                        pending.set_result(reply)
                else:
                    return
            if not pending.done():
                pending.set_result(reply)
        except Exception as error:
            if not pending.done():
                pending.set_exception(error)

    async def start(self):
        await asyncio.shield(self._ready)

    async def act(self, action, arguments):
        async with self._lock:
            if self.task.done():
                return _diagnosis("web_job_inactive")
            reply = asyncio.get_running_loop().create_future()
            self._queue.put_nowait((action, arguments, reply))
            try:
                await asyncio.wait((reply, self.task), return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                reply.cancel()
                raise
            if reply.done():
                return reply.result()
            return _diagnosis("web_job_inactive")

    async def close(self):
        self._queue.put_nowait(None)
        await self.task


class WebJobs:
    def __init__(self, config_path, config_sha256):
        config = _approved_json(config_path, config_sha256, "Scene C web config")
        ref = config.pop("references", None)
        screening = config.pop("screening_deployment", None)
        self.references = self._screening = None
        if ref is not None:
            from agent_framework.scene_advice import ModelAdvice
            scene_runtime._object(ref, {"root", "python", "feature_manifest_sha256",
                                        "screening_template_sha256"}, "reference configuration")
            self.references = ModelAdvice(ref)
        scene_runtime._object(config, {"project_root", "approved_jobs"}, "web configuration")
        self._root = scene_runtime._path(config["project_root"])
        if not self._root.is_dir() or not isinstance(config["approved_jobs"], list):
            raise ValueError("Expected a project directory and approved Jobs list")
        self._approved = {}
        for entry in config["approved_jobs"]:
            scene_runtime._object(entry, {"path", "sha256"}, "approved Job")
            template = scene_runtime._load_job(entry["path"], entry["sha256"])
            registration = template["registration"]
            request = template["request"]
            if (not isinstance(registration, dict)
                    or any(registration[key] != request[key] for key in scene_runtime._REQUEST_BINDINGS)):
                raise ValueError("Expected a Job with an approved ordered source registration")
            identity = (request["before_sha256"], request["after_sha256"])
            if identity in self._approved:
                raise ValueError("Ambiguous approval for the same ordered pair")
            self._approved[identity] = template
            if ref and entry["sha256"] == ref["screening_template_sha256"]:
                self._screening = template
        if ref and self._screening is None:
            raise ValueError("Missing approved deployment for reference queries")
        if screening is not None:
            if not ref:
                raise ValueError("Screening deployment requires model references")
            scene_runtime._object(screening, {"path", "sha256"}, "screening pin")
            deployment = _approved_json(scene_runtime._path(screening["path"]), screening["sha256"], "screening deployment")
            self._screening = scene_runtime._object(deployment, {"backends", "services"}, "screening deployment")
        self._jobs = {}

    def _attachment(self, value):
        if not isinstance(value, str) or "\\" in value or ":" in value:
            raise ValueError("Expected a project-relative upload path")
        parts = value.split("/")
        if len(parts) < 2 or parts[0] != "inputs" or any(part in {"", ".", ".."} for part in parts):
            raise ValueError("Expected a project-relative upload path")
        path = self._root.joinpath(*parts)
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("Expected a local uploaded file")
        return path

    async def start(self, attachments, mode="quick"):
        if mode not in ("quick", "strict"):
            return _diagnosis("invalid_action_parameters")
        if not isinstance(attachments, list) or len(attachments) > 2:
            return _diagnosis("expected_two_attachments")
        if len(attachments) < 2:
            return _diagnosis("missing_second_epoch")
        try:
            before, after = (self._attachment(value) for value in attachments)
        except (ValueError, OSError):
            return _diagnosis("invalid_upload_path")
        if before == after:
            return _diagnosis("expected_two_attachments")
        identity = (_file_hash(before), _file_hash(after))
        template = self._approved.get(identity)
        job_id = uuid4().hex
        if template is None:
            if identity[0] == identity[1] or identity[::-1] in self._approved:
                return _diagnosis("not_temporal_pair")
            if self._screening is None:
                return _diagnosis("source_registration_missing")
            request = dict(id=job_id, target=[0, 0, 256, 256], declared_source=None,
                           intent="estimate_allowed", before_sha256=identity[0], after_sha256=identity[1])
            request["manifest_sha256"] = sha256(_json_bytes(request)).hexdigest()
            # Reuse deployment only. Never inherit the example's source or pairing.
            names = set(self._screening["backends"])
            template = dict(request=request, registration=None,
                            backends={k: b for k, b in self._screening["backends"].items() if k in names},
                            services={k: s for k, s in self._screening["services"].items()
                                      if k in names | {"scene_review", "quality_registration"}})

        output = self._root / "outputs" / "scene-c"
        if output.resolve() != output:
            raise ValueError("Scene C output must remain inside the project")
        work = output / job_id
        job = deepcopy(template)
        job["request"].update(before=str(before), after=str(after))
        job.update(work=str(work / "run"), attempt=1, assist_statistics=True)
        scene_runtime._validate_job(deepcopy(job))
        data = _json_bytes(job)
        digest = sha256(data).hexdigest()
        work.mkdir(mode=0o700, parents=True)
        job_path = work / "job.json"
        with job_path.open("xb") as stream:
            stream.write(data)
        with (work / "job.sha256").open("x", encoding="ascii") as stream:
            stream.write(digest + "\n")
        active = _ActiveJob(job_path, digest, self.references, mode)
        self._jobs[job_id] = active
        try:
            await active.start()
        except BaseException:
            await active.close()
            self._jobs.pop(job_id)
            raise
        return {"outcome": "incomplete", "reason": "web_job_started", "job_id": job_id}

    async def act(self, job_id, action, arguments):
        active = self._jobs.get(job_id) if isinstance(job_id, str) else None
        if active is None:
            return _diagnosis("web_job_inactive")
        try:
            reply = await active.act(action, arguments)
        finally:
            if active.task.done():
                self._jobs.pop(job_id, None)
        return reply

    async def close(self):
        await asyncio.gather(*(active.close() for active in self._jobs.values()))

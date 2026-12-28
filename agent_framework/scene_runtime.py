"""Run one approved Scene C deployment job and retain a private action journal."""

import argparse
import asyncio
from contextlib import asynccontextmanager
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from time import monotonic, sleep

from agent_framework.scene_detector import EXPERT_TOOLS, REGISTERED_TOOLS, _TOOLS as DETECTOR_TOOLS
from agent_framework.scene_session import SceneSession, _request_target
from agent_framework.scene_transport import SERVICE_TOOLS, SceneTransport, verify_service_pins


_REQUEST_BINDINGS = {
    "id", "target", "intent", "declared_source", "before_sha256", "after_sha256", "manifest_sha256",
}
_DELIVERED = {"strict_full", "strict_partial", "estimate", "authorized_estimate"}
_TERMINAL = _DELIVERED | {"diagnosis", "technical_failure"}
_QUALIFICATION = {
    "strict_full": "严格全窗交付", "strict_partial": "严格交付，仅覆盖已核验区域",
    "estimate": "经授权的刊发网格估计", "authorized_estimate": "经授权的刊发网格估计",
}


def _object(value, fields, name):
    if not isinstance(value, dict) or value.keys() != fields:
        raise ValueError(f"Invalid {name} fields")
    return value


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA-256 digest")
    return value


def _verify_file(path, expected, role):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != _digest(expected):
        raise ValueError(f"{role} digest does not match its deployment approval")


def _path(value, *, must_exist=True):
    if not isinstance(value, (str, Path)):
        raise ValueError("Expected an absolute local path")
    path = Path(value)
    if not path.is_absolute() or path.drive.startswith("\\\\"):
        raise ValueError("Expected an absolute local path")
    if must_exist:
        return path.resolve(strict=True)
    if path.name in {"", ".."}:
        raise ValueError("Expected a new run directory")
    return path.parent.resolve(strict=True) / path.name


def _load_job(job_path, expected_sha256):
    expected_sha256 = _digest(expected_sha256)
    data = _path(job_path).read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Job digest does not match its deployment approval")
    return _object(json.loads(data), {
        "request", "registration", "backends", "services", "work", "attempt", "assist_statistics",
    }, "job")


def _validate_job(job):
    request = _object(job["request"], _REQUEST_BINDINGS | {"before", "after"}, "request")
    if not isinstance(request["id"], str) or not request["id"]:
        raise ValueError("Expected a request ID")
    if request["intent"] not in ("strict", "estimate_allowed"):
        raise ValueError("Invalid request intent")
    if request["declared_source"] is not None and not isinstance(request["declared_source"], str):
        raise ValueError("Invalid declared source")
    target = request["target"]
    if (not isinstance(target, list) or len(target) != 4 or any(type(v) is not int for v in target)
            or min(target[:2]) < 0 or min(target[2:]) < 1):
        raise ValueError("Invalid request target")
    for field in ("manifest_sha256", "before_sha256", "after_sha256"):
        _digest(request[field])
    for role in ("before", "after"):
        path = _path(request[role])
        _verify_file(path, request[f"{role}_sha256"], role)
        request[role] = str(path)

    registration = job["registration"]
    if registration is not None and (not isinstance(registration, dict)
            or any(field not in registration or registration[field] != request[field]
                   for field in _REQUEST_BINDINGS)):
        raise ValueError("Registration does not bind this ordered request")
    if type(job["attempt"]) is not int or job["attempt"] < 1:
        raise ValueError("Expected a positive attempt number")
    if type(job["assist_statistics"]) is not bool:
        raise ValueError("assist_statistics must be a boolean")

    services, backends = job["services"], job["backends"]
    if not isinstance(services, dict) or not isinstance(backends, dict):
        raise ValueError("Expected deployment service and backend objects")
    for alias, config in services.items():
        if alias not in SERVICE_TOOLS or not isinstance(config, dict):
            raise ValueError("Unknown deployment service")
        verify_service_pins(config)
        tools = config.get("tools")
        if tools is not None and (not isinstance(tools, list) or any(
                not isinstance(tool, str) or tool not in SERVICE_TOOLS[alias] for tool in tools)):
            raise ValueError("Invalid deployment tool allowlist")
    for alias, backend in backends.items():
        _object(backend, {"domain", "checkpoint", "checkpoint_sha256", "tool"}, "backend")
        if (alias not in DETECTOR_TOOLS or alias not in services
                or backend["tool"] != DETECTOR_TOOLS[alias] or backend["tool"] not in SERVICE_TOOLS[alias]):
            raise ValueError("Backend tool is outside the approved service allowlist")
        if not isinstance(backend["domain"], str) or not backend["domain"]:
            raise ValueError("Expected a backend domain")
        checkpoint = _path(backend["checkpoint"])
        env = services[alias].setdefault("env", {})
        if not isinstance(env, dict):
            raise ValueError("Invalid backend service environment")
        if alias in EXPERT_TOOLS:
            from agent_framework.scene_history import _EXTERNAL
            if (_EXTERNAL[alias] != (backend["domain"], backend["checkpoint_sha256"])
                    or f"scene_expert={alias}" not in services[alias].get("args", [])
                    or checkpoint != _path(env.get("SCENE_EXPERT_WEIGHTS"))):
                raise ValueError("Expert domain or checkpoint mismatch")
        if alias in REGISTERED_TOOLS:
            if alias not in {"tinycd", "tinycd_whu"}:
                from .domain_registry import building_specs
                spec = building_specs().get(backend["tool"])
                if (not spec or spec["service"] != alias or backend["domain"] != spec["dataset"]
                        or backend["checkpoint_sha256"] != spec["sha256"]):
                    raise ValueError("Unapproved building model or checkpoint")
                if alias == "ddpm_cd":
                    component = spec["components"][0]
                    diffusion = checkpoint.with_name(Path(component["path"]).name)
                    if _path(env.get("RS_DIFFUSION_PATH", diffusion)) != diffusion.resolve(strict=True):
                        raise ValueError("DDPM-CD diffusion path mismatch")
                    _verify_file(diffusion, component["sha256"], "DDPM-CD diffusion")
                    env["RS_DIFFUSION_PATH"] = str(diffusion)
            selected = env.get("RS_WEIGHT_PATH")
            if selected is not None and _path(selected) != checkpoint:
                raise ValueError("Building service uses a different checkpoint path")
            env["RS_WEIGHT_PATH"] = str(checkpoint)
        if alias == "fotbcd_hybridsiam" and backend["domain"] != "fotbcd":
            raise ValueError("FOTBCD service requires the fotbcd domain")
        if alias == "fotbcd_hybridsiam" and checkpoint != _path(env.get("FOTBCD_WEIGHTS")):
            raise ValueError("FOTBCD service uses a different checkpoint path")
        if alias == "schanger":
            if backend["domain"] != "s2looking":
                raise ValueError("Approved SChanger tool requires the s2looking domain")
            root = _path(env.get("SCHANGER_HOME"))
            if checkpoint != (root / "schanger_small_s2looking.pth").resolve(strict=True):
                raise ValueError("SChanger service uses a different checkpoint path")
        _verify_file(checkpoint, backend["checkpoint_sha256"], "Checkpoint")
        backend["checkpoint"] = str(checkpoint)
        tools = services[alias].get("tools")
        if tools is not None and backend["tool"] not in tools:
            raise ValueError("Backend tool is disabled in its service configuration")
        services[alias]["tools"] = [backend["tool"]]


def _elapsed_ms(start):
    return round((monotonic() - start) * 1000)


def read_runtime_result(work: Path) -> dict:
    """Read the private journal, preferring an emergency receipt if one was needed."""
    try:
        data = (work / "result.failed.json").read_text(encoding="utf-8")
    except FileNotFoundError:
        data = (work / "result.json").read_text(encoding="utf-8")
    return json.loads(data)


def _write_result(path, data):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(data, encoding="utf-8")
    for delay in (0.01, 0.02, 0.04, 0.08, None):
        try:
            pending.replace(path)
            return
        except PermissionError as error:
            if delay is None or getattr(error, "winerror", None) not in {5, 32, 33}:
                raise
            sleep(delay)


class _RuntimeSession:
    def __init__(self, work, job_sha256, job):
        self._work = work
        self._start = monotonic()
        self._job_sha256 = job_sha256
        self._request_id = job["request"].get("id") if isinstance(job["request"], dict) else None
        self._attempt = job["attempt"]
        self._actions = []
        self._session = None
        self._lock = asyncio.Lock()
        self._failure = None
        self._result_path = work / "result.json"

    def attach(self, session):
        self._session = session
        self._act = session.act
        session.act = self.act

    def result(self):
        return read_runtime_result(self._work)

    def _record(self, *, outcome=None, reason=None, closed=False):
        result = self._session.result() if self._session is not None else {}
        effective_outcome = outcome or result.get("outcome", "incomplete")
        effective_reason = reason or result.get("reason")
        runtime_error = None
        if self._failure is not None:
            failure, error = self._failure
            runtime_error = {"reason": failure, "type": type(error).__name__, "message": str(error)}
            if effective_outcome not in _DELIVERED or result.get("public_delivery") is not True:
                effective_outcome, effective_reason = "technical_failure", failure
        result = {
            **result, "request_id": self._request_id, "attempt": self._attempt,
            "job_sha256": self._job_sha256, "outcome": effective_outcome, "reason": effective_reason,
            "termination_reason": effective_reason if closed or effective_outcome in _TERMINAL else None,
            "elapsed_ms": _elapsed_ms(self._start), "runtime_actions": self._actions,
        }
        if runtime_error is not None:
            result["runtime_error"] = runtime_error
        data = json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
        try:
            _write_result(self._result_path, data)
        except OSError:
            if runtime_error is None or self._result_path.name != "result.json":
                raise
            fallback = self._work / "result.failed.json"
            _write_result(fallback, data)
            self._result_path = fallback

    def _record_failure(self, failure, error):
        if self._failure is not None:
            return self._failure[1]
        self._failure = (failure, error)
        try:
            self._record()
        except Exception as journal_error:
            error.add_note(f"Could not retain the private failure receipt: {journal_error}")
        return error

    async def act(self, action, **kwargs):
        async with self._lock:
            if not isinstance(action, str):
                raise ValueError("Expected a Scene C action name")
            if self._failure is not None:
                raise RuntimeError("Scene C runtime already failed") from self._failure[1]
            start = monotonic()
            item = {"action": action, "state": "running"}
            self._actions.append(item)
            failure = "journal_write_failed"
            try:
                self._record()
                failure = "action_failed"
                reply = await self._act(action, **kwargs)
                item.update(state=reply["outcome"], reason=reply.get("reason"), elapsed_ms=_elapsed_ms(start))
                failure = "journal_write_failed"
                self._record()
            except BaseException as error:
                item.update(state="failed", reason=failure, elapsed_ms=_elapsed_ms(start))
                self._record_failure(failure, error)
                raise
            return reply

    async def run_fixed(self):
        reply = await self._session.run_fixed()
        try:
            self._record()
        except Exception as error:
            self._record_failure("journal_write_failed", error)
            raise
        return reply


@asynccontextmanager
async def open_job(job_path, expected_sha256, *, references=None, web_mode=None):
    """Open exactly one trusted job. Actions cannot override its file paths."""
    job = _load_job(job_path, expected_sha256)
    work = _path(job["work"], must_exist=False)
    work.mkdir(mode=0o700)
    runtime = _RuntimeSession(work, expected_sha256, job)
    stage = "job_preflight_failed"
    try:
        _validate_job(job)
        stage = "transport_start_failed"
        async with SceneTransport(job["services"], work=work, timeout=180) as invoke:
            stage = "session_setup_failed"
            session_work = work / "job"
            session_work.mkdir()
            session_type = SceneSession
            if job["registration"] and "spatial" in job["registration"]:
                from .scene_windows import BuildingWindows
                session_type = BuildingWindows
            session = session_type(
                invoke, request=job["request"], registration=job["registration"], backends=job["backends"],
                work=session_work, attempt=job["attempt"], assist_statistics=job["assist_statistics"],
                **({"references": references} if references is not None else {}),
                **({"web_mode": web_mode} if web_mode is not None else {}),
            )
            runtime.attach(session)
            stage = "journal_write_failed"
            runtime._record()
            stage = "session_failed"
            yield runtime
            stage = "transport_close_failed"
        stage = "journal_write_failed"
        if session.result()["outcome"] not in _TERMINAL:
            runtime._record(outcome="incomplete", reason="session_closed_before_terminal", closed=True)
        else:
            runtime._record()
    except BaseException as error:
        primary = runtime._record_failure(stage, error)
        if primary is not error:
            primary.add_note(f"Exiting the job also raised {type(error).__name__}: {error}")
            raise primary from None
        raise


async def _run_cli(job, expected_sha256):
    runtime = None
    reply = {}
    try:
        async with open_job(job, expected_sha256) as runtime:
            reply = await runtime.run_fixed()
    except Exception as error:
        if runtime is None:
            raise
        try:
            result = runtime.result()
        except (OSError, ValueError):
            raise error from None
        if not result.get("runtime_error"):
            raise
        return result
    result = runtime.result()
    if result["outcome"] == "diagnosis" and isinstance(reply.get("guidance"), str):
        result["guidance"] = reply["guidance"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(_run_cli(args.job.absolute(), args.sha256))
    except (Exception, KeyboardInterrupt):
        result = {"outcome": "technical_failure", "reason": "job_execution_failed"}
    summary = {key: result[key] for key in (
        "request_id", "attempt", "outcome", "reason", "changed_pixels", "valid_pixels", "region_count", "guidance",
    ) if key in result}
    if result["outcome"] == "diagnosis":
        request = result.get("request")
        target = _request_target(request.get("target")) if isinstance(request, dict) else None
        total = target[2] * target[3] if target else None
        count = result.get("input_valid_pixels")
        if total is None or type(count) is not int or not 0 <= count <= total:
            count = None
        summary.update(affected_scope="整个请求目标", target=target, target_pixels=total, input_valid_pixels=count,
                       report_covered_pixels=0, public_delivery=False, changed_pixels=None, valid_pixels=None)
    published = result.get("public_delivery") is True and result["outcome"] in _DELIVERED
    if published:
        summary.update(qualification=_QUALIFICATION[result["outcome"]], delivery_dir="job/customer-delivery",
                       report="job/customer-delivery/report.md")
    if result.get("runtime_error"):
        summary["runtime_failure"] = result["runtime_error"]["reason"]
    failed = bool(result.get("runtime_error")) or result["outcome"] not in _DELIVERED | {"diagnosis"}
    if failed:
        summary["guidance"] = (
            "可打开已发布报告。请把运行编号交给部署方核对本地服务。" if published else
            "请核对部署方提供的作业摘要、输入文件和本地服务配置，再使用新的工作目录重试。"
        )
    print(json.dumps(summary, ensure_ascii=False))
    if failed:
        return 2
    if result["outcome"] in _DELIVERED:
        return 0
    return 1 if result["outcome"] == "diagnosis" else 2


if __name__ == "__main__":
    raise SystemExit(main())

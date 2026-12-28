"""A registered building job over approved native windows, using the usual SceneSession actions."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

from .scene_session import SceneSession
from .scene_spatial import NativePair, check_pair, digest, options_for, publish


class BuildingWindows(SceneSession):
    """Keep child publications private. Only the verified parent product is a delivery."""

    async def _inspect(self, work):
        issue = self._validate_registration()
        if issue:
            return self._diagnosis(issue)
        if self._request["intent"] != "estimate_allowed" or self._web_mode == "strict":
            return self._diagnosis("strict_measurement_unavailable")
        self._source = deepcopy(self._registration)
        if self._source.get("published_grid_comparable") is not True:
            return self._diagnosis("grid_unverified")
        original = [Path(self._request[role]) for role in ("before", "after")]
        width, height, _ = check_pair(*original)
        if self._request["target"] != [0, 0, width, height]:
            return self._diagnosis("invalid_target")
        copies = []
        for role, path in zip(("before", "after"), original):
            target = work / (role + path.suffix)
            copyfile(path, target)
            if digest(target) != self._request[role + "_sha256"]:
                raise ValueError("input_sha_mismatch")
            copies.append(target)
        self._options = options_for("T01", *copies, options=self._source["spatial"])
        self._grid = NativePair.prepare(self._work, *copies, self._options["tile_size"])
        self._input_valid_pixels = sum(t["valid_pixels"] for t in self._grid.tiles)
        if not all(t["eligible"] for t in self._grid.tiles):
            return self._diagnosis("incomplete_target_support")
        self._children = {}
        replies = []
        for t in self._grid.tiles:
            req = dict(self._request, id=self._request["id"] + "-" + t["id"],
                       target=[0, 0, self._grid.size, self._grid.size])
            for role, key in (("before", "A"), ("after", "B")):
                req[role] = str(t[key])
                req[role + "_sha256"] = self._grid.pins[t[key]]
            binding = (self._request["manifest_sha256"], self._grid.pins[self._grid.manifest],
                       req["id"], req["target"], t["crop"], req["before_sha256"], req["after_sha256"])
            req["manifest_sha256"] = sha256(json.dumps(binding).encode()).hexdigest()
            registration = dict(self._source)
            registration.pop("spatial")
            registration.update({k: v for k, v in req.items() if k not in ("before", "after")})
            child = SceneSession(self._invoke, request=req, registration=registration, backends=self._backends,
                                 work=self._work / "windows" / t["id"], attempt=self._attempt)
            child._fixed = self._fixed
            self._children[t["id"]] = child
            reply = await child.act("inspect")
            if reply["outcome"] == "diagnosis":
                return self._diagnosis(reply["reason"])
            if reply["reason"] != "inputs_inspected":
                raise ValueError("Building window inspection failed")
            replies.append(reply)
        self._grid.check()
        self._available = sorted(set.intersection(*(set(row["backends"]) for row in replies)))
        if not self._available:
            return self._diagnosis("no_adaptive_backend")
        quality = "risk" if any(r["quality"] == "risk" for r in replies) else "normal"
        self._quality = {"quality": quality, "windows": len(replies)}
        self._stage, self._reason = "eligible", "inputs_inspected"
        details = {}
        if all("candidates" in r for r in replies):
            details["candidates"] = {k: replies[0]["candidates"][k] for k in self._available}
            details["features"] = {
                role: {k: sum(r["features"][role][k] for r in replies) / len(replies)
                       for k in ("brightness", "contrast", "entropy", "texture")}
                for role in ("before", "after")
            }
        return self._response(self._reason, quality=quality, next_action="detect", delivery_kind="estimate",
                              backends=self._available, valid_pixels=width * height, coverage=width * height, **details)

    async def _advance(self, action, **args):
        self._grid.check()
        replies = []
        for child in self._children.values():
            reply = await child.act(action, **args)
            if reply["outcome"] == "diagnosis":
                return self._diagnosis(reply["reason"])
            if reply["outcome"] not in ("estimate", "incomplete"):
                raise ValueError("Building window failed")
            replies.append(reply)
        reason, = {r["reason"] for r in replies}
        if reason == "delivered":
            return self._assemble()
        stages = {"candidate_detected": ("detected", "review"), "mask_reviewed": ("reviewed", "statistics"),
                  "statistics_ready": ("measured", "review")}
        self._stage, following = stages[reason]
        self._reason = reason
        return self._response(reason, next_action=following)

    async def _detect(self, work, *, backend):
        self._backend = backend
        self._checkpoint_sha256 = self._backends[backend]["checkpoint_sha256"]
        return await self._advance("detect", backend=backend)

    async def _review(self, work):
        return await self._advance("review")

    async def _statistics(self, work, *, questions):
        return await self._advance("statistics", questions=questions)

    def _assemble(self):
        outputs = {}
        for key, child in self._children.items():
            child._check_post_detection()
            result = child.result()
            if (result["outcome"] != "estimate" or result["public_delivery"] is not True
                    or result["backend"] != self._backend or result["checkpoint_sha256"] != self._checkpoint_sha256
                    or result["valid_pixels"] != self._grid.size**2 or not result["publication"]["verified"]):
                raise ValueError("Unverified child delivery")
            outputs[key] = {"mask_label": (result["mask"], result["publication_sha256"]["mask.png"])}
        model = dict(backend=self._backend, checkpoint_sha256=self._checkpoint_sha256,
                     same_domain=self._backends[self._backend]["domain"] == self._source["source"],
                     quality_warning=self._quality["quality"] == "risk")
        product = publish(self._grid, outputs, "T01", self._options, building=model)
        if product["status"] != "delivered":
            return self._diagnosis(product["reason_code"])
        files, metrics = product["artifacts"], product["summary"]
        self._publication = {"observed": True, "verified": True, "path": str(Path(files["mask_label"]).parent),
                             "sha256": {Path(p["path"]).name: p["sha256"] for p in product["verified_artifacts"]}}
        self._delivery = dict(public_delivery=True, mask=files["mask_label"], report_json=files["statistics"],
                              overlay=files["overlay"], support=files["support"], report=files["report"],
                              publication_sha256=self._publication["sha256"], artifacts=files,
                              verified_artifacts=product["verified_artifacts"], **metrics)
        self._stage, self._outcome, self._reason = "terminal", "estimate", "delivered"
        return self._response("delivered", public_delivery=True, spatial=metrics,
                              products=self._options["metrics"],
                              same_domain=model["same_domain"])

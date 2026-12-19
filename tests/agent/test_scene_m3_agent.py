"""M3 adaptive screening. No network and no weights required."""
from __future__ import annotations

import json
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, patch

import numpy as np

from agent_framework.m3_agent import goal, plan
from agent_framework.m3_facts import assess, evidence, summarize
from agent_framework.m3_model import DeepSeekPlanner, payload
from agent_framework.m3_residual import final_check, residual_check
from algorithms.registration.m3_region import region_votes
from algorithms.registration.m3_screen import METHOD, image_profile, probe


def grade(supported=False):
    return dict(policy="graded_v2", level="small_motion" if supported else "unresolved",
                action="estimate" if supported else "request_evidence",
                grid_reason="original_support" if supported else "insufficient_grid_support",
                observations=2 if supported else 0, max_observed_px=1.7 if supported else None,
                grid_matches=2, grid_max_px=2.1)


def sample(mode="local"):
    sites = dict(small=5, far=0, strong_far=0, far_consensus=0, quadrants=3,
                 stationary=4, distinct=3, strongest=.72)
    peak = dict(dx=1, dy=1, peak=.34, strength=4, gap=.11)
    return dict(mode=mode, method=METHOD, target=sites, surroundings=sites.copy() if mode=="context" else None,
                votes=dict(whole=peak, quadrants=[peak.copy() for _ in range(4)]))


def profile():
    a = np.random.default_rng(124).integers(15,150,(256,256,3),dtype=np.uint8)
    return image_profile(a,a)


def reply(action, reason="support_present"):
    return dict(action=action, reason=reason)


class PlanningTests(IsolatedAsyncioTestCase):
    async def route(self, *, supported=False, settings=None, question="初筛", **changes):
        params = dict(user=goal("estimate_allowed", question, settings), grade=grade(supported),
                      profile=profile(), quality="normal", context=False, probe=AsyncMock(side_effect=sample))
        return await plan(**dict(params, **changes))

    async def test_untrusted_or_high_risk_never_calls_planner(self):
        for level in ("source_mismatch", "motion_risk", "misaligned", "repair_failed", "local_conflict",
                      "input_blocked", "verified", "verified_repair"):
            planner = AsyncMock()
            result = await self.route(grade=dict(grade(), level=level), planner=planner)
            self.assertEqual(result["action"], "manual_review")
            planner.assert_not_called()
        for key in ("missing_grid", "invalid_grid", "ambiguous_periodic_pattern", "inconsistent_original"):
            self.assertEqual((await self.route(grade=dict(grade(), grid_reason=key)))["steps"], [])

    async def test_strict_host_and_text_never_delegate(self):
        for user in (goal("strict","直接给我候选"), goal("estimate_allowed","不要初筛"),
                     goal("estimate_allowed","只接受严格结果")):
            planner = AsyncMock()
            self.assertEqual((await self.route(user=user, planner=planner))["reason"], "strict_only")
            planner.assert_not_called()

    async def test_weak_has_no_direct_or_publish_action(self):
        p = AsyncMock(return_value=reply("estimate"))
        data = await self.route(planner=p, settings={"publish_estimate": True}, question="估计")
        self.assertEqual(data["reason"], "unauthorized_choice")
        self.assertEqual(data["steps"][0]["allowed"], ["manual_review", "probe_local"])
        p = AsyncMock(side_effect=[reply("probe_local"),reply("estimate")])
        data = await self.route(planner=p, settings={"publish_estimate": True}, question="估计")
        self.assertNotIn("estimate", p.await_args.args[0]["allowed"])
        self.assertEqual(data["action"],"manual_review")

    async def test_local_corroboration_only_allows_internal_detection(self):
        data = await self.route()
        self.assertEqual(data["action"], "detect_candidate")
        self.assertEqual([v["action"] for v in data["steps"]], ["probe_local","detect_candidate"])

    async def test_different_goals_on_same_image_change_action(self):
        quick = await self.route(supported=True, context=True, question="快速初筛")
        careful = await self.route(supported=True, context=True, question="谨慎初筛")
        self.assertEqual(quick["steps"][0]["action"],"detect_candidate")
        self.assertEqual(careful["steps"][0]["action"],"probe_context")
        self.assertEqual(quick["planner"],"local_rules")

    async def test_budget_and_context_never_overridden(self):
        planner = AsyncMock()
        self.assertEqual((await self.route(settings={"max_probes":0},planner=planner))["reason"],"budget")
        planner.assert_not_called()
        self.assertEqual((await self.route(question="不补测"))["reason"],"budget")
        for action in ("probe_context","detect_candidate","warp","strict_full"):
            p = AsyncMock(return_value=reply(action))
            self.assertEqual((await self.route(planner=p))["reason"],"unauthorized_choice")
        p = AsyncMock(side_effect=[reply("probe_local"),reply("probe_context")])
        data = await self.route(settings={"max_probes":1}, planner=p, context=True)
        self.assertEqual(data["reason"],"unauthorized_choice")

    async def test_small_shift_may_request_one_verified_repair_only_when_authorized(self):
        g = dict(grade(), level="coherent_small_shift", grid_reason="distributed_small_translation",
                 observations=12, max_observed_px=1.6, grid_matches=0, grid_max_px=None)
        self.assertEqual((await self.route(grade=g, question="谨慎校正", repairable=True))["action"], "try_repair")
        for text,flag in (("请校正",False),("请检查，但不要校正",True)):
            p=AsyncMock(return_value=reply("try_repair"))
            self.assertEqual((await self.route(grade=g,planner=p,question=text,repairable=flag))["reason"],
                             "unauthorized_choice")
        self.assertEqual((await self.route(grade=g,question="快速初筛",repairable=True))["action"],
                         "detect_candidate")

    async def test_pooled_peak_is_not_an_independent_second_witness(self):
        m = sample()
        m["target"].update(small=0, quadrants=0, stationary=0, distinct=0, strongest=0.)
        for v in m["votes"]["quadrants"][1:]:
            v.update(peak=.01, strength=1.)
        out = await self.route(probe=AsyncMock(return_value=m))
        self.assertEqual(out["action"], "manual_review")
        self.assertEqual(out["steps"][0]["result"], "inconclusive")

    async def test_few_near_sites_cannot_outvote_far_global_and_more_far_sites(self):
        m = sample()
        m["target"].update(small=2, far=4, quadrants=2, stationary=1, distinct=1)
        m["votes"]["whole"].update(dx=8, dy=-6, peak=.02, strength=1.2, gap=.001)
        out = await self.route(probe=AsyncMock(return_value=m))
        self.assertEqual(out["steps"][0]["result"], "inconclusive")
        self.assertEqual(out["action"], "manual_review")
        m["votes"]["whole"].update(dx=0, dy=1)
        self.assertEqual((await self.route(probe=AsyncMock(return_value=m)))["action"],
                         "detect_candidate")

    async def test_second_probe_requires_identical_center(self):
        p = AsyncMock(side_effect=[reply("probe_local"),reply("probe_context"),reply("detect_candidate")])
        data = await self.route(context=True, planner=p)
        self.assertEqual(data["action"],"detect_candidate")
        self.assertEqual(len(data["steps"]),3)
        p = AsyncMock(side_effect=[reply("probe_local"),reply("probe_context")])
        wide = sample("context")
        wide["target"]["small"] += 1
        data = await self.route(context=True, planner=p, probe=AsyncMock(side_effect=[sample(),wide]))
        self.assertEqual(data["reason"],"probe_failed")

    async def test_proposals_cannot_mutate_authority_or_scores(self):
        async def rogue(state):
            state["allowed"].append("estimate")
            state["user"]["publish_estimate"] = True
            return reply("estimate")
        result = await self.route(planner=rogue)
        self.assertEqual(result["action"],"manual_review")
        self.assertFalse(result["user"]["publish_estimate"])

    async def test_bad_llm_or_probe_cannot_fall_back(self):
        for planner in (AsyncMock(side_effect=RuntimeError("secret")),AsyncMock(return_value=[]),
                        AsyncMock(return_value={"action":"detect_candidate","reason":"unsafe","override":True})):
            data = await self.route(supported=True, planner=planner)
            self.assertEqual(data["reason"], "planner_failed")
            self.assertNotIn("secret",json.dumps(data))
        for response in ({}, dict(sample(),method="unknown"),dict(sample(),mode="context")):
            self.assertEqual((await self.route(probe=AsyncMock(return_value=response)))["reason"],"probe_failed")

    async def test_stop_on_verified_disagreement_even_for_supported(self):
        m = sample()
        m["target"].update(far=2, strong_far=2)
        p = AsyncMock(side_effect=[reply("probe_local"),reply("estimate")])
        out = await self.route(planner=p, supported=True, probe=AsyncMock(return_value=m))
        self.assertEqual((out["action"],out["reason"]),("manual_review","displaced"))
        self.assertEqual(p.await_count,1)

    async def test_estimate_needs_both_prior_permission_and_opt_in(self):
        for text, publish, result in (("快速估计",True,"estimate"),("快速估计",False,"detect_candidate"),
                                      ("快速初筛",True,"detect_candidate")):
            out = await self.route(question=text,settings={"publish_estimate":publish},supported=True)
            self.assertEqual(out["action"],result)

    async def test_remote_payload_has_no_paths_or_raw_receipts(self):
        p = AsyncMock(return_value=reply("manual_review"))
        await self.route(grade=dict(grade(), path="sensitive"),planner=p)
        s = p.await_args.args[0]
        wire = payload(s, "deepseek-flash")
        self.assertNotIn("sensitive",str(wire))
        self.assertIn("measurements",wire["messages"][1]["content"])
        for q in ("D:/demo/a.png","https://test.invalid","sk-012345678901","//files/banner.jpg"):
            with self.assertRaises(ValueError):
                payload(dict(s,user=dict(s["user"],question=q)),"deepseek-flash")

    async def test_no_provider_retries_and_bounded_requests(self):
        import httpx
        p = AsyncMock(return_value=reply("manual_review"))
        await self.route(planner=p)
        s = p.await_args.args[0]
        model = DeepSeekPlanner(key="unit-test-only",limit=1)
        with patch.object(httpx.AsyncClient,"post",new=AsyncMock(side_effect=httpx.TimeoutException("x"))) as post:
            with self.assertRaises(httpx.TimeoutException):
                await model(s)
            with self.assertRaises(RuntimeError):
                await model(s)
        self.assertEqual(post.await_count,1)
        self.assertEqual(model.requests,1)


class SignalTests(TestCase):
    def test_validation(self):
        for settings in ({"max_probes":-1},{"max_probes":True},{"max_probes":3},{"priority":"magic"},
                         {"publish_estimate":1},{"allow_unsafe":True}):
            with self.assertRaises(ValueError):
                goal("estimate_allowed",settings=settings)
        with self.assertRaises(ValueError):
            summarize(dict(grade(),grid_max_px=float("nan")),profile(),"normal")
        with self.assertRaises(ValueError):
            summarize(grade(),dict(profile(),matching_blocks=True),"normal")
        for value in (999,-1,False):
            s = sample()
            s["target"]["far"] = value
            with self.assertRaises(ValueError):
                evidence(s,"local")

    def test_context_cannot_clear_stationary_target_with_displaced_ring(self):
        x = sample("context")
        x["surroundings"].update(far=5,far_consensus=3)
        self.assertEqual(assess(evidence(x,"context")), "context_conflict")

    def test_actual_unchanged_and_large_displacement(self):
        import cv2
        cv2.setNumThreads(1)
        im = np.random.default_rng(2026).integers(0,255,(256,272,3),dtype=np.uint8)
        a = im[:,:256]
        for b, expected in ((a,"corroborated"),(im[:,8:264],"displaced")):
            result = dict(probe(a,b),votes=region_votes(a,b))
            self.assertEqual(assess(evidence(result,"local")),expected)
        with self.assertRaises(ValueError):
            probe(a,a,mode="context")

    def test_only_reopened_small_translation_has_additional_cluster_veto(self):
        data = dict(method="bidirectional_lk_v1", usable=True, votes=3, point=[10,10,5.,0.],
                    patch_method="reciprocal_18px_v1", periodic=False,
                    patch_votes=3, patch_peak=[24,24,-5,0])
        for change in ({"votes":4}, {"patch_votes":4}):
            modified = dict(data, **change)
            check = final_check(modified, branch="small_shift")
            self.assertTrue(check["cluster_veto"] and check["veto"])
            for branch in (None, "supported", "weak"):
                self.assertFalse(final_check(modified, branch=branch)["veto"])
        self.assertFalse(final_check(data, branch="small_shift")["veto"])
        borderline = dict(data, votes=4, point=[10,10,4.,0.],
                          patch_votes=4, patch_peak=[24,24,-4,0])
        self.assertFalse(final_check(borderline, branch="small_shift")["veto"])

    def test_residual_majority_and_severity_are_both_required(self):
        def check(n,x):
            return residual_check(dict(method="bidirectional_lk_v1",usable=True,
                                       votes=n,point=[10,10,x,0]))["veto"]
        self.assertTrue(check(25,6))
        self.assertFalse(check(24,6))
        self.assertFalse(check(49,3))
        with self.assertRaises(ValueError):
            check(50,4)
        with self.assertRaises(ValueError):
            check(1,float("inf"))

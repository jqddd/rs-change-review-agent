"""Selection and MCP interface regressions for the local Scene C study."""
import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock
import numpy as np
from mcp.shared.memory import create_connected_server_and_client_session
from mcp_services.scene_c.review_policy import METHODS, choose, features, priority, score, select
from mcp_services.scene_c.study import Study, create_server


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((3, 16, len(METHODS)))
        self.ok = np.ones((3, 16), bool)
        self.names = [f"test_{i:03d}_{j:02d}" for i in range(1, 4) for j in range(16)]

    def test_uncertainty_is_inclusive_and_area_is_strict(self):
        p = np.zeros((256, 256), np.float32)
        p[0,:5] = [.4, .5, .6, 1, .39]
        v = features(p)
        self.assertEqual(v[0], 3)
        self.assertEqual(v[1], 2)
        self.assertTrue(np.isfinite(v).all())

    def test_non_probability_or_bad_grid_cannot_be_ranked(self):
        for a in (np.zeros((1, 256)), np.full((256, 256), np.nan),
                  np.full((256, 256), -0.1), np.full((256,256), 1.01)):
            with self.assertRaises(ValueError):
                features(a)

    def test_fixed_order_and_replacement_of_invalid_slots(self):
        lib = {"slots": [2, 12, 0, 1]+[i for i in range(3, 16) if i != 12]}
        self.ok[1, 12] = False
        self.ok[2] = False
        a = choose(self.x, self.ok, self.names, "fixed", 2, lib)
        self.assertEqual(np.flatnonzero(a[0]).tolist(), [2, 12])
        self.assertEqual(np.flatnonzero(a[1]).tolist(), [0, 2])
        self.assertFalse(a[2].any())

    def test_fixed_uniform_reference(self):
        a = choose(self.x, self.ok, self.names, "uniform", 2)
        self.assertEqual(np.flatnonzero(a[1]).tolist(), [0, 8])

    def test_tied_input_uses_prescribed_order(self):
        a = choose(self.x, self.ok, self.names, "uncertain", 2)
        expected = sorted(range(16), key=lambda i:priority(self.names[i]))[:2]
        self.assertEqual(set(np.flatnonzero(a[0])), set(expected))

    def test_global_quota_matches_per_scene_quota(self):
        self.x[0,:,0] = np.arange(30, 46)
        self.ok[2,1:] = False
        self.ok[0,15] = False
        local = choose(self.x, self.ok, self.names, "uncertain", 2)
        global_mask = choose(self.x, self.ok, self.names, "uncertain", 2, pooled=True)
        self.assertEqual(local.sum(axis=1).tolist(), [2, 2, 1])
        self.assertEqual(global_mask.sum(axis=1).tolist(), [5, 0, 0])
        self.assertFalse((global_mask & ~self.ok).any())

    def test_invalid_quota_never_grants_an_action(self):
        for k in (-1,17):
            with self.assertRaises(ValueError):
                choose(self.x, self.ok, self.names, "area", k)
        self.assertFalse(choose(self.x, self.ok, self.names, "area", 0).any())

    def test_history_and_conservative_fallback(self):
        lib = dict(slots=list(range(16)), winner="area", promoted="fixed")
        self.x[:,15,1] = 99
        for strategy, target in [("history", 15),("promotion", 0)]:
            a = choose(self.x, self.ok, self.names, strategy, 1, lib)
            self.assertTrue(a[:,target].all())

    def test_constant_history_no_division_by_zero(self):
        lib = dict(archive=[[1]*len(METHODS)]*4, benefit=[1,3,10,15])
        self.assertTrue((score(self.x, "knn", lib)==2).all())

    def test_unknown_or_unavailable_policy(self):
        for name in ("expert_mask", "truth", "history", "knn", "promotion", "fixed"):
            with self.assertRaises(ValueError):
                choose(self.x,self.ok,self.names,name,2)


class StudyApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_has_only_pinned_pair_operations(self):
        stub = AsyncMock()
        stub.lock = asyncio.Lock()
        stub.live.return_value = {"n":1}
        async with create_connected_server_and_client_session(create_server(stub)) as client:
            exposed = {t.name:set(t.inputSchema["properties"]) for t in (await client.list_tools()).tools}
            self.assertEqual(exposed, {"measure_parent":{"split","number"},
                            "review_parent":{"number","policy","budget","batch","memory_pin"}})
            await client.call_tool("review_parent",{"number":1,"policy":"uncertain","budget":2,
                                                     "batch":"a"*16})
            stub.live.assert_awaited_once_with(1,"uncertain",2,"a"*16,"")

    async def test_invalid_batch_cannot_select_a_path_or_request_extra_calls(self):
        obj = Study.__new__(Study)
        obj.cfg = {"archives":{"test":{"count":128}}}
        with tempfile.TemporaryDirectory() as tmp:
            obj.root = Path(tmp)
            for n,m,k,b in [(0,"fixed",2,"a"*16),(1,"uncertain",3,"a"*16),
                            (1,"truth",2,"a"*16),(1,"area",1,"../../local/path")]:
                with self.assertRaises(ValueError):
                    await obj.live(n,m,k,b)
            self.assertEqual(list(obj.root.iterdir()),[])

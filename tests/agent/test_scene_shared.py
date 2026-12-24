"""The pooled workbench tool must be sequential and may not use original labels."""
import unittest
import asyncio
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import AsyncMock, Mock
import numpy as np
from mcp.shared.memory import create_connected_server_and_client_session
from mcp_services.scene_c.shared import Shared,create_server
from mcp_services.scene_c.review_policy import METHODS,choose,score

class StreamingTests(unittest.TestCase):
    def test_online_heap_matches_vectorized_policy_for_ties_and_exclusions(self):
        rng=np.random.default_rng(329)
        x=rng.integers(0,20,size=(16,16,len(METHODS))).astype(float)
        eligible=rng.random(size=(16,16))>.25
        eligible[0]=False
        eligible[1,1:]=False
        keys=["p{}".format(k) for k in range(eligible.size)]
        library=dict(archive=x[2:5].reshape(-1,len(METHODS)).tolist(),benefit=rng.integers(-10,10,48).tolist())
        for method in ("uncertain","area","knn"):
            q=Shared.__new__(Shared)
            q.policy=method
            q.reserved={}
            q.capacity=len(x)*2
            q.heap=[]
            q.pending={}
            q.keys=keys
            created=[]
            for i in np.flatnonzero(eligible):
                folder=Mock()
                created.append(folder)
                metric=score(x.reshape(-1,1,5)[i:i+1],method,library)[0,0]
                q.consider(metric,int(i),folder,object(),None)
                self.assertLessEqual(len(q.heap),q.capacity)
            actual=[-v[2] for v in sorted(q.heap,reverse=True)]
            expected=choose(x,eligible,keys,method,2,library,pooled=True)
            self.assertEqual(sorted(actual[:expected.sum()]),np.flatnonzero(expected).tolist())
            q.clear()
            self.assertTrue(all(a.cleanup.call_count==1 for a in created))

    def test_minimum_coverage_with_a_sparse_parent_and_a_missing_parent(self):
        from mcp_services.scene_c.coverage_policy import covered
        rng=np.random.default_rng(405)
        x=rng.integers(0,50,size=(12,16,len(METHODS))).astype(float)
        eligible=rng.random(size=(12,16))>.25
        eligible[0]=False
        eligible[1,:]=False
        eligible[1,2]=True
        keys=[f"q{j}" for j in range(eligible.size)]
        q=Shared.__new__(Shared)
        q.policy="balanced"
        q.reserved={}
        q.capacity=len(x)
        q.heap=[]
        q.pending={}
        q.keys=keys
        folders=[]
        for i in np.flatnonzero(eligible):
            folder=Mock()
            folders.append(folder)
            q.consider(x.reshape(-1,len(METHODS))[i,0],int(i),folder,object(),None)
            self.assertLessEqual(len(q.pending),2*len(x))
        plan=covered(x,eligible,keys)
        self.assertTrue(np.array_equal(eligible.any(axis=1),plan.any(axis=1)))
        self.assertEqual(plan.sum(),21)
        self.assertTrue(set(np.flatnonzero(plan)).issubset(q.pending))
        self.assertEqual(len(q.reserved),11)
        q.clear()
        self.assertTrue(all(f.cleanup.call_count==1 for f in folders))

    def test_minimum_coverage_with_an_all_zero_priority(self):
        from mcp_services.scene_c.coverage_policy import covered
        ok=np.ones((5,16),bool)
        x=np.zeros((5,16,len(METHODS)))
        keys=[f"t{i}" for i in range(ok.size)]
        plan=covered(x,ok,keys)
        self.assertTrue(plan.any(axis=1).all())
        self.assertEqual(plan.sum(),10)
        self.assertTrue(np.array_equal(plan,covered(x,ok,keys)))

    def test_minimum_coverage_edge_case_all_blocked(self):
        from mcp_services.scene_c.coverage_policy import covered
        self.assertFalse(covered(np.zeros((1,16,len(METHODS))),np.zeros((1,16),bool),
                                 [str(i) for i in range(16)]).any())

    def test_half_budget_keeps_highest_eight_per_scene_in_aggregate(self):
        with TemporaryDirectory() as t:
            stub=Mock()
            stub.root=Path(t)
            stub.cfg={"archives":{"test":{"count":6}}}
            q=Shared(stub,"half","1234abcd"*2,"")
            self.assertEqual((q.metric,q.quota,q.capacity),("uncertain",8,48))
            q.keys=[str(i) for i in range(96)]
            for i in range(96):
                q.consider(i,i,Mock(),None,None)
            self.assertEqual(sorted(q.pending),list(range(48,96)))
            q.clear()

    def test_invalid_caller_inputs_have_no_filesystem_effect(self):
        with TemporaryDirectory() as t:
            stub=Mock()
            stub.root=Path(t)
            stub.cfg={"archives":{"test":{"count":128}}}
            for method,name,pin in [("oracle","1"*16,""),("uncertain","../out",""),("area","2"*16,"extra")]:
                with self.assertRaises(ValueError):
                    Shared(stub,method,name,pin)
            self.assertEqual(list(stub.root.iterdir()),[])

class BatchMcpTests(unittest.IsolatedAsyncioTestCase):
    async def test_server_will_not_skip_the_first_pass_or_accept_images(self):
        stub=AsyncMock()
        stub.lock=asyncio.Lock()
        async with create_connected_server_and_client_session(create_server(stub)) as client:
            choices=(await client.list_tools()).tools
            self.assertEqual(len(choices),1)
            self.assertEqual(choices[0].name,"review_shared")
            self.assertEqual(set(choices[0].inputSchema["properties"]),{"number","policy","batch","memory_pin"})
            reply=await client.call_tool("review_shared",dict(number=128,policy="uncertain",batch="0"*16))
            self.assertTrue(reply.isError)
            stub.ensure.assert_not_called()

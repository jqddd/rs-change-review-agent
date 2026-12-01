from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_framework.evidence_gates import corroborate_quality, fits_native_clarity


def observations(pair, maximum=.31, span=90):
    return dict(method="crete_blur_effect_11", threshold=.35, minimum_span=16,
                images={side: dict(path=path, sha256=sha256(Path(path).read_bytes()).hexdigest(),
                                   global_blur=maximum, p01_p99_span=span, supports_native_detail=maximum<.35,
                                   quadrants=[dict(x=x,y=y,blur=maximum) for y in (0,128) for x in (0,128)])
                        for side,path in pair.items()})


class ClarityEvidenceTests(unittest.TestCase):
    def test_image_bound_observations_and_input_warning_scope(self):
        with TemporaryDirectory() as tmp:
            pair={s:str(Path(tmp)/s) for s in ("before","after")}
            for role,path in pair.items():
                Path(path).write_bytes(role.encode())
            flags=["after.low_laplacian_variance_screening"]
            for changed in (False, True):
                facts={}
                flow=corroborate_quality(pair, {"heuristic_flags":flags}, {"clarity_available":True}, facts)
                self.assertEqual(next(flow), ("clarity_inspect",pair))
                received=observations(pair)
                if changed:
                    received["images"]["after"]["sha256"]="0"*64
                with self.assertRaises(StopIteration) as stopped:
                    flow.send(received)
                self.assertEqual(bool(stopped.exception.value),not changed)
            flow=corroborate_quality(pair, {"heuristic_flags":["after.low_texture_or_constant"]},
                                     {"clarity_available":True},{})
            with self.assertRaises(StopIteration):
                next(flow)

    def test_native_reference_requires_four_measured_regions_and_a_valid_observation(self):
        flags=["pair.before_has_lower_gradient_metrics"]
        with TemporaryDirectory() as tmp:
            pair={k:str(Path(tmp)/k) for k in ("before","after")}
            for p in pair.values():
                Path(p).write_bytes(b"input")
            proof=dict(flags=flags, method="crete_blur_effect_11", phases=["before"],
                       observation=observations(pair, maximum=.42))
            self.assertTrue(fits_native_clarity(proof))
            proof["observation"]["images"]["before"]["p01_p99_span"]=17
            self.assertFalse(fits_native_clarity(proof))
            proof["observation"]["images"]["before"]["p01_p99_span"]=90
            proof["observation"]["images"]["before"]["quadrants"].pop()
            self.assertFalse(fits_native_clarity(proof))
            proof["observation"]=observations(pair)
            proof["observation"]["method"]="different"
            self.assertFalse(fits_native_clarity(proof))

import unittest
from unittest.mock import patch

from agent_framework.domain_registry import BUILDING, load_registry
from agent_framework.scene_detector import _TOOLS
from agent_framework.scene_history import history_for


def tinycd_config(tool):
    spec = BUILDING[tool]
    return {"tool": tool, "domain": spec["dataset"], "checkpoint_sha256": spec["sha256"]}


LEVIR = tinycd_config("rs_tinycd_detect_buildings")
WHU = tinycd_config("rs_tinycd_whu_detect_buildings")
SCHANGER = {
    "tool": "schanger_detect_building_change",
    "domain": "s2looking",
    "checkpoint_sha256": "70fe41a9c0c58ac447cd69dfd863c48ae5902186bffc39ab96f99093057b184c",
}
FOTBCD = {
    "tool": "fotbcd_detect_building_change",
    "domain": "fotbcd",
    "checkpoint_sha256": "01fde316902691e7c97dfb468570611870f916de6e1e70aaf671caea10610eed",
}


class SceneHistoryTests(unittest.TestCase):
    def test_registry_projects_only_requested_routing_references(self):
        history = history_for(
            {"tinycd": LEVIR, "tinycd_whu": WHU},
            ["mci", " LEVIR-MCI ", "LEVIR-CD", "WHU-CD", "S2Looking"],
        )
        self.assertEqual(set(history["tinycd"].pop("historical_benchmarks")[0]),
                         {"evaluation_id", "domain", "sample_count", "change_f1"})
        self.assertEqual(history, {
            "tinycd": {"training_domains": ["levir"], "references": [
                {"evaluation_id": "existing-entries-0", "domain": "levir-mci", "sample_count": 24, "change_f1": 0.9335125393285885},
            ]},
            "tinycd_whu": {"training_domains": ["whu"], "references": [
                {"evaluation_id": "existing-entries-2", "domain": "levir-mci", "sample_count": 24, "change_f1": 0.6187562037406114},
            ]},
        })

    def test_unrecognized_and_unmeasured_domains_have_no_reference(self):
        history = history_for(
            {"tinycd": LEVIR, "schanger": SCHANGER, "fotbcd_hybridsiam": FOTBCD},
            ["unknown-tile", "EGY-BCD", "levircd", "levirplus", "gz", "second", "fotbcd", "s2looking"],
        )
        for entry in history.values():
            entry.pop("historical_benchmarks")
        self.assertEqual(history, {
            "tinycd": {"training_domains": ["levir"], "references": []},
            "schanger": {"training_domains": ["s2looking"], "references": []},
            "fotbcd_hybridsiam": {"training_domains": ["fotbcd"], "references": []},
        })

    def test_wrong_weight_tool_or_domain_cannot_inherit_evidence(self):
        history = history_for({
            "tinycd": dict(LEVIR, checkpoint_sha256=WHU["checkpoint_sha256"]),
            "tinycd_whu": dict(WHU, tool=LEVIR["tool"]),
            "schanger": dict(SCHANGER, domain="levirplus"),
            "fotbcd_hybridsiam": dict(FOTBCD, checkpoint_sha256="0" * 64),
            "unapproved": LEVIR,
        }, ["mci", "valaiscd"])
        self.assertEqual(history, {})

    def test_fixed_model_history_keeps_exposed_domains_separate_from_training(self):
        plus = {
            "tool": _TOOLS["schanger_plus"],
            "domain": "levirplus",
            "checkpoint_sha256": "5a8e7bfa3222354d12a55e1f205c86f2e4199384be7e7b91aefbc07ca8408530",
        }
        history = history_for({"schanger_plus": plus}, [])
        self.assertEqual(history["schanger_plus"]["training_domains"], ["levirplus"])
        self.assertEqual(history["schanger_plus"]["references"], [])
        self.assertEqual(history["schanger_plus"]["historical_benchmarks"], [
            {"evaluation_id": "dev16-fixed-excluding-quick-panel-whu",
             "domain": "whu", "sample_count": 30, "change_f1": 0.8293558557521921},
            {"evaluation_id": "dev16-fixed-excluding-quick-panel-egy",
             "domain": "egy-bcd", "sample_count": 26, "change_f1": 0.41517781623703626},
        ])
        self.assertEqual(history_for({"schanger_plus": dict(plus, checkpoint_sha256="0" * 64)}, []), {})

    def test_missing_change_f1_stays_null_and_wrong_evidence_weight_is_skipped(self):
        registry = load_registry()
        model = registry["models"]["R001"]
        rows = [row for row in model["local_evaluations"] if row.get("eligible_for_routing")]
        model["local_evaluations"] = [
            dict(rows[0], metrics={"macro_f1": .99}),
            dict(rows[1], observed_checkpoint_sha256=[WHU["checkpoint_sha256"]]),
        ]
        with patch("agent_framework.scene_history.load_registry", return_value=registry):
            history = history_for({"tinycd": LEVIR}, ["mci", "valaiscd"])
        self.assertEqual(history["tinycd"]["references"], [
            {"evaluation_id": "existing-entries-0", "domain": "levir-mci", "sample_count": 24, "change_f1": None},
        ])


if __name__ == "__main__":
    unittest.main()

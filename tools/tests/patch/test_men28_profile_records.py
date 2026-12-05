"""MEN28: committed profile records qualify, whatever the pin or patch bytes are today."""
from __future__ import annotations

import unittest
from pathlib import Path

from bigcherry.patch import catalog, profile_evidence

PATCHES_ROOT = Path(__file__).resolve().parents[3] / "engines/llamacpp/patches"
RECORDED = (
    "1297_draft_vocab_trim",
    "1303_attn_kv_tensor_split",
    "1315_mtp_draft_trace",
    "1316_node_hash_trace",
    "1317_spec_round_timing",
    "1318_mtp_draft_timing",
    "1322_mtp_ahead_overlap",
    "1329_alloc_top_trace",
    "1331_alloc_peak_live",
)


class TestHistoricalPromotionEvidence(unittest.TestCase):
    def test_committed_records_qualify(self):
        for pid in RECORDED:
            with self.subTest(pid=pid):
                package = PATCHES_ROOT / pid
                record = profile_evidence.load(package)
                self.assertIsNotNone(record)
                self.assertEqual(record.patch_id, pid)
                self.assertFalse(record.default_on)
                self.assertEqual(profile_evidence.verify(package, patch_id=pid), profile_evidence.Verdict(()))

    def test_edited_promoted_patches_still_qualify(self):
        # 1355 (profile record) and 1274 (campaign record) were edited after
        # their evidence was taken; that is not a rerun trigger.
        statuses = catalog.validation_evidence_statuses(
            "llamacpp", ["1274_mmvq_kquant_f32_decode", "1355_hc_post_gate_fuse"],
        )
        for pid, check in statuses.items():
            with self.subTest(pid=pid):
                self.assertTrue(check.ok, check.problems)


if __name__ == "__main__":
    unittest.main()

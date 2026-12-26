"""Release compatibility checks; these do not reproduce benchmark metrics."""

import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from .checkpoints import (
    load_correctness_ensemble,
    load_masked_fusion_checkpoint,
    predict_correctness,
    predict_masked_fusion,
)
from .features import (
    SUBSETS,
    affect_state,
    apply_frozen_feature_ablation,
    apply_information_block,
    INFORMATION_BLOCKS,
    chsimsv2_event_features,
    emotiontalk_prefix_features,
)


class FeatureContractTests(unittest.TestCase):
    def test_sentiment_boundaries(self):
        np.testing.assert_array_equal(
            affect_state([-0.11, -0.1, 0.0, 0.1, 0.11]), [-1, 0, 0, 0, 1]
        )

    def test_h0_uses_nine_coordinates_and_no_future_prediction(self):
        predictions = {subset: np.asarray([0.2]) for subset in SUBSETS}
        qualities = {modality: np.ones((1, 2)) for modality in "TAV"}
        before = chsimsv2_event_features(0, "TAV", 0, predictions, qualities)
        for subset in SUBSETS:
            if subset != "T":
                predictions[subset] = np.asarray([-100.0])
        after = chsimsv2_event_features(0, "TAV", 0, predictions, qualities)
        np.testing.assert_array_equal(before, after)
        zeroed = [2, 3, 4, 5, 6, 7, 15, 16, 17, 18]
        retained = apply_frozen_feature_ablation(before, zeroed)
        self.assertEqual(retained.shape, (25,))
        np.testing.assert_array_equal(retained[zeroed + list(range(19, 25))], 0)
        np.testing.assert_allclose(
            retained[[0, 1, 8, 9, 10, 11, 12, 13, 14]],
            [0.2, 0.2, 0, 1, 0, 0, 0, 0, 1],
        )

    def test_emotiontalk_weighted_vote_and_feature_layout(self):
        classes = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
        sensors = {
            "T": {"label": "happy", "agreement": 0.8, "confidence": 0.9},
            "A": {"label": "neutral", "agreement": 0.7, "confidence": 1.0},
        }
        state, score, features = emotiontalk_prefix_features(sensors, ["T", "A"], classes)
        self.assertEqual(state, 3)
        self.assertAlmostEqual(score, 0.36, places=6)
        self.assertEqual(features.shape, (15,))
        np.testing.assert_allclose(features[:8], [0.36, 0.01, 0.71, 0.5, 2 / 3, 1, 1, 0], atol=1e-6)
        self.assertEqual(int(np.argmax(features[8:])), state)

    def test_information_blocks_remove_all_omitted_aliases_without_mutation(self):
        original = np.arange(50, dtype=np.float32).reshape(2, 25)
        for block, retained in INFORMATION_BLOCKS.items():
            masked = apply_information_block(original, block)
            np.testing.assert_array_equal(masked[:, list(retained)], original[:, list(retained)])
            omitted = sorted(set(range(25)) - set(retained))
            np.testing.assert_array_equal(masked[:, omitted], 0)
            np.testing.assert_array_equal(apply_information_block(masked, block), masked)
        np.testing.assert_array_equal(original, np.arange(50).reshape(2, 25))
        with self.assertRaisesRegex(ValueError, "最后一维"):
            apply_information_block(np.zeros((2, 24)), "prediction")
        with self.assertRaisesRegex(ValueError, "未知信息块"):
            apply_information_block(original, "unknown")


class ReleasedCheckpointTests(unittest.TestCase):
    weights = Path(__file__).resolve().parents[1] / "weights"

    def test_checkpoint_hashes(self):
        manifest = json.loads((self.weights / "manifest.json").read_text())
        for checkpoint in manifest["checkpoints"]:
            with self.subTest(checkpoint=checkpoint["file"]):
                actual = hashlib.sha256((self.weights / checkpoint["file"]).read_bytes()).hexdigest()
                self.assertEqual(actual, checkpoint["sha256"])

    def test_correctness_loaders_and_predictions(self):
        for name, dimensions in [("chsimsv2_correctness_ensemble.pt", 25), ("emotiontalk_correctness_ensemble.pt", 15)]:
            with self.subTest(checkpoint=name):
                ensemble = load_correctness_ensemble(self.weights / name)
                self.assertEqual(len(ensemble.members), 5)
                features = np.zeros((2, dimensions), dtype=np.float32)
                per_seed = predict_correctness(ensemble, features, aggregate=False)
                self.assertEqual(per_seed.shape, (5, 2))
                self.assertTrue(np.isfinite(per_seed).all())
                self.assertTrue(((0 <= per_seed) & (per_seed <= 1)).all())
                np.testing.assert_allclose(predict_correctness(ensemble, features), per_seed.mean(axis=0))

    def test_masked_fusion_ignores_absent_modalities(self):
        checkpoint = load_masked_fusion_checkpoint(self.weights / "chsimsv2_masked_fusion.pt")
        pooled = {modality: np.zeros_like(mean) for modality, (mean, _) in checkpoint.scalers.items()}
        expected = predict_masked_fusion(checkpoint, pooled, ["T"])
        pooled["A"][:] = 1e6
        pooled["V"][:] = -1e6
        actual = predict_masked_fusion(checkpoint, pooled, ["T"])
        self.assertTrue(np.isfinite(expected).all())
        np.testing.assert_array_equal(actual, expected)

    def test_nested_checkpoints_match_original_scaler_inference(self):
        path = Path(__file__).parent / "fixtures" / "nested_correctness_reference.json"
        reference = json.loads(path.read_text())
        features = np.asarray(reference["features"], dtype=np.float32)
        for fold, expected in reference["fold_scores"].items():
            with self.subTest(fold=fold):
                ensemble = load_correctness_ensemble(
                    self.weights / f"chsimsv2_nested_fold{fold}_correctness.pt"
                )
                actual = predict_correctness(ensemble, features, aggregate=False)
                self.assertEqual([m.seed for m in ensemble.members], [1, 12, 123, 1234, 12345])
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_information_checkpoint_metadata_rejects_invalid_retained_coordinates(self):
        from . import checkpoints
        payload = checkpoints._load(self.weights / "chsimsv2_nested_fold0_correctness.pt")
        for invalid in ([0, 0], [-1], [25], [1.5], [True], [], "0"):
            with self.subTest(indices=invalid):
                changed = dict(payload)
                changed["architecture"] = dict(payload.get("architecture", {}), input_mask_indices=invalid)
                with patch.object(checkpoints, "_load", return_value=changed):
                    with self.assertRaisesRegex(ValueError, "保留坐标"):
                        load_correctness_ensemble("unused.pt")

    def test_information_checkpoints_enforce_omitted_inputs_and_match_training(self):
        reference = json.loads((Path(__file__).parent / "fixtures" / "information_correctness_reference.json").read_text())
        for block, item in reference["blocks"].items():
            features = np.asarray(reference["raw_features"], dtype=np.float32)
            original = features.copy()
            retained = INFORMATION_BLOCKS[block]
            perturbed = features.copy()
            omitted = sorted(set(range(25)) - set(retained))
            perturbed[:, omitted] = 1e6
            for fold, expected in item["fold_scores"].items():
                with self.subTest(block=block, fold=fold):
                    ensemble = load_correctness_ensemble(self.weights / f"chsimsv2_information_{block}_fold{fold}_correctness.pt")
                    self.assertEqual(ensemble.input_mask_indices, retained)
                    self.assertEqual([m.seed for m in ensemble.members], [1, 12, 123, 1234, 12345])
                    actual = predict_correctness(ensemble, features, aggregate=False)
                    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
                    np.testing.assert_array_equal(predict_correctness(ensemble, perturbed, aggregate=False), actual)
                    np.testing.assert_array_equal(predict_correctness(ensemble, apply_information_block(features, block), aggregate=False), actual)
            np.testing.assert_array_equal(features, original)


if __name__ == "__main__":
    unittest.main()

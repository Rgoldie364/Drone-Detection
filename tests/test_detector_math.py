"""Independent numeric oracles for detector2, separate from model accuracy."""

import unittest
from support import AIEnvironment, HAS_AI


@unittest.skipUnless(HAS_AI, "Install requirements-detector.txt for AI cases")
class DetectorMathTests(AIEnvironment, unittest.TestCase):
    def test_cnn_accepts_variable_sizes_and_returns_64_features(self):
        for classes, shape in ((2, (1, 3, 8, 8)), (37, (3, 3, 16, 24))):
            with self.subTest(classes=classes, shape=shape):
                model = self.ai.DroneRF_CNN(classes).eval()
                with self.torch.no_grad():
                    logits, features = model(self.torch.zeros(shape), return_features=True)
                self.assertEqual(tuple(logits.shape), (shape[0], classes))
                self.assertEqual(tuple(features.shape), (shape[0], 64))
                self.assertTrue(self.torch.isfinite(logits).all())
                self.assertTrue(self.torch.isfinite(features).all())

    def test_mahalanobis_distance_and_threshold_boundary(self):
        ood = self.ai.MahalanobisOOD()
        ood.class_means = {0: self.torch.tensor([0., 0.]).double(), 1: self.torch.tensor([20., 0.]).double()}
        ood.inverse_covariance = self.torch.eye(2).double()
        ood.threshold = 5
        unknown, distances = ood.predict(self.torch.tensor([[3., 4.], [3., 4.01], [20., 0.], [19., 0.]]))
        self.torch.testing.assert_close(distances[[0, 2, 3]], self.torch.tensor([5., 0., 1.]).double())
        self.assertEqual(unknown.tolist(), [False, True, False, False])

    def test_fit_uses_within_class_covariance_and_clears_threshold(self):
        ood = self.ai.MahalanobisOOD(regularization=0.5)
        ood.threshold = 99
        ood.fit(self.torch.tensor([[0., 0.], [2., 0.], [10., 2.], [12., 2.]]), self.torch.tensor([0, 0, 1, 1]))
        self.torch.testing.assert_close(ood.class_means[0], self.torch.tensor([1., 0.]).double())
        self.torch.testing.assert_close(ood.class_means[1], self.torch.tensor([11., 2.]).double())
        self.torch.testing.assert_close(ood.inverse_covariance, self.torch.diag(self.torch.tensor([0.4, 2.])).double())
        self.assertIsNone(ood.threshold)

    def test_fit_rejects_invalid_training_features(self):
        t = self.torch
        for features, labels in ((t.empty(0, 2), t.empty(0)), (t.zeros(2, 2), t.zeros(1)),
                                 (t.tensor([[float("nan"), 0.], [0., 0.]]), t.zeros(2)),
                                 (t.zeros(2, 2), t.tensor([0, 1]))):
            with self.subTest(shape=tuple(features.shape), labels=labels.tolist()), self.assertRaises(ValueError):
                self.ai.MahalanobisOOD().fit(features, labels)

    def test_calibration_uses_validation_quantile_and_preserves_fit(self):
        ood = self.ai.MahalanobisOOD()
        ood.class_means = {0: self.torch.zeros(2).double()}
        ood.inverse_covariance = self.torch.eye(2).double()
        threshold = ood.calibrate_threshold(self.torch.tensor([[1., 0.], [2., 0.], [3., 0.]]), percentile=50)
        self.assertEqual(threshold, 2)
        self.assertEqual(ood.predict(self.torch.tensor([[2., 0.], [2.1, 0.]]))[0].tolist(), [False, True])
        self.assertTrue((ood.class_means[0] == 0).all())
        self.torch.testing.assert_close(ood.inverse_covariance, self.torch.eye(2).double())

    def test_ood_requires_fit_and_valid_calibration_inputs(self):
        ood = self.ai.MahalanobisOOD()
        with self.assertRaises(RuntimeError):
            ood.predict(self.torch.zeros(1, 2))
        with self.assertRaises(RuntimeError):
            ood.calibrate_threshold(self.torch.zeros(1, 2))
        ood.class_means = {0: self.torch.zeros(2).double()}
        ood.inverse_covariance = self.torch.eye(2).double()
        for data, percentile in ((self.torch.empty(0, 2), 95), (self.torch.zeros(2, 2), 0),
                                 (self.torch.zeros(2, 2), 100), (self.torch.full((2, 2), float("inf")), 95)):
            with self.subTest(percentile=percentile, shape=tuple(data.shape)), self.assertRaises(ValueError):
                ood.calibrate_threshold(data, percentile)

    def test_evaluation_weights_unequal_batches_and_rejects_empty_loader(self):
        model = self.ai.DroneRF_CNN(2)
        with self.torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        loader = [(self.torch.zeros(2, 3, 8, 8), self.torch.tensor([0, 1])),
                  (self.torch.zeros(1, 3, 8, 8), self.torch.tensor([0]))]
        criterion = self.torch.nn.CrossEntropyLoss()
        loss, accuracy = self.ai.evaluate_model(model, loader, criterion, self.torch.device("cpu"))
        import math
        self.assertAlmostEqual(loss, math.log(2), places=6)
        self.assertAlmostEqual(accuracy, 2/3)
        self.assertFalse(model.training)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        with self.assertRaises(ValueError):
            self.ai.evaluate_model(model, [], criterion, self.torch.device("cpu"))

    def test_feature_extraction_preserves_sample_order_without_gradients(self):
        model = self.ai.DroneRF_CNN(2)
        batches = [(self.torch.zeros(2, 3, 8, 8), self.torch.tensor([7, 3])),
                   (self.torch.ones(1, 3, 8, 8), self.torch.tensor([9]))]
        features, labels = self.ai.extract_features(model, batches)
        self.assertEqual(tuple(features.shape), (3, 64))
        self.assertEqual(labels.tolist(), [7, 3, 9])
        self.assertFalse(features.requires_grad)
        self.assertEqual(features.device.type, "cpu")
        with self.assertRaises(ValueError):
            self.ai.extract_features(model, [])

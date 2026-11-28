"""Small deterministic checks; no competition data or network access required."""

import unittest
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from soft_parzen import SoftParzenClassifier


class TestSoftParzenClassifier(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        self.y = np.array([0, 0, 1, 1])

    def test_probabilities_match_manual_kernel_weights(self):
        model = SoftParzenClassifier(bandwidth=0.8).fit(self.X, self.y)
        query = np.array([[0.3]])
        weights = np.exp(-((self.X[:, 0] - 0.3) ** 2) / (2 * 0.8 ** 2))
        expected = np.array([[weights[:2].sum(), weights[2:].sum()]])
        expected = expected / expected.sum()
        np.testing.assert_allclose(model.predict_proba(query), expected)

    def test_probabilities_are_finite_nonnegative_and_normalized(self):
        model = SoftParzenClassifier().fit(self.X, self.y)
        probability = model.predict_proba([[-1.5], [0.0], [1.5]])
        self.assertEqual(probability.shape, (3, 2))
        self.assertTrue(np.isfinite(probability).all())
        self.assertTrue((probability >= 0).all())
        np.testing.assert_allclose(probability.sum(axis=1), 1.0)

    def test_nearby_queries_and_tie(self):
        model = SoftParzenClassifier().fit(self.X, self.y)
        np.testing.assert_array_equal(model.predict([[-1.5], [1.5]]), [0, 1])
        tied = SoftParzenClassifier().fit([[-1.0], [1.0]], [0, 1])
        np.testing.assert_allclose(tied.predict_proba([[0.0]]), [[0.5, 0.5]])
        np.testing.assert_array_equal(tied.predict([[0.0]]), [0])

    def test_string_labels_and_three_classes(self):
        model = SoftParzenClassifier(0.1).fit(
            [[-3.0], [0.0], [3.0]], ["left", "middle", "right"]
        )
        np.testing.assert_array_equal(
            model.predict([[-3.0], [0.0], [3.0]]), ["left", "middle", "right"]
        )
        self.assertEqual(model.predict_proba([[0.0]]).shape, (1, 3))

    def test_small_bandwidth_far_from_training_is_finite(self):
        model = SoftParzenClassifier(1e-6).fit(self.X, self.y)
        probability = model.predict_proba([[1000.0]])
        self.assertTrue(np.isfinite(probability).all())
        np.testing.assert_allclose(probability.sum(axis=1), 1.0)

    def test_invalid_bandwidth(self):
        for bandwidth in [0.0, -1.0, np.nan, np.inf]:
            with self.subTest(bandwidth=bandwidth):
                with self.assertRaises(ValueError):
                    SoftParzenClassifier(bandwidth).fit(self.X, self.y)

    def test_unfitted_model_and_incorrect_input_shape(self):
        with self.assertRaises(NotFittedError):
            SoftParzenClassifier().predict([[0.0]])
        model = SoftParzenClassifier().fit(self.X, self.y)
        with self.assertRaises(ValueError):
            model.predict([[0.0, 1.0]])
        with self.assertRaises(ValueError):
            SoftParzenClassifier().fit(self.X, [0, 1])
        with self.assertRaises(ValueError):
            model.predict([[np.nan]])

    def test_fit_copies_training_inputs(self):
        X = self.X.copy()
        y = self.y.copy()
        model = SoftParzenClassifier().fit(X, y)
        before = model.predict_proba([[-1.5]])
        X[:] = 100.0
        y[:] = 1
        np.testing.assert_allclose(model.predict_proba([[-1.5]]), before)

    def test_clone_pipeline_and_cross_validation(self):
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SoftParzenClassifier(0.4))
        ])
        copied = clone(model)
        self.assertEqual(copied.get_params()["classifier__bandwidth"], 0.4)
        X = np.array([[-3.0], [-2.5], [-2.0], [-1.5], [1.5], [2.0], [2.5], [3.0]])
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=66)
        scores = cross_val_score(model, X, y, cv=cv, scoring="f1_macro")
        np.testing.assert_allclose(scores, [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()

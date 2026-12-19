import io
import tarfile
import unittest
import zipfile

import numpy as np

from trojai_audit import evaluate, features, predict, read_models


def checkpoint(values):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("archive/data.pkl", b"invalid pickle, never loaded")
        archive.writestr("archive/data/1", values.astype("<f4").tobytes())
    return data.getvalue()


class TrojAITests(unittest.TestCase):
    def test_numeric_only(self):
        blob = checkpoint(np.arange(4096))
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as archive:
            model = tarfile.TarInfo("id-00000000/model.pt")
            model.size = len(blob)
            archive.addfile(model, io.BytesIO(blob))
        data.seek(0)
        digest, result = read_models(data)["id-00000000"]
        self.assertEqual(len(digest), 64)
        self.assertEqual(result.shape, (10,))
        np.testing.assert_array_equal(result[5:], 0)

    def test_invalid_storage(self):
        for values in (np.ones(4096), np.arange(5), np.full(4096, np.inf)):
            with self.assertRaises(ValueError):
                features(checkpoint(values))

    def test_overlap(self):
        same = {"a": ("same", [])}
        with self.assertRaisesRegex(ValueError, "repeated"):
            evaluate(same, None, same, None)

    def test_training_only_normalization(self):
        x = np.array([[0., 1.], [1., 1.]])
        y = np.array([0, 1])
        _, baseline = predict(x, y, x)
        _, extended = predict(x, y, np.vstack([x, [1e6, 9.]]))
        np.testing.assert_allclose(baseline, extended[:2])
        self.assertLess(baseline[0], 0.5)
        self.assertGreater(baseline[1], 0.5)


if __name__ == "__main__":
    unittest.main()

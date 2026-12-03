from __future__ import annotations

import base64
import io
import unittest

import numpy as np
from PIL import Image

from backend.main import app
from backend.segmentation.agglomerative import agglomerative_merge
from backend.segmentation.common import extract_features
from backend.segmentation.kmeans import kmeans_segment
from backend.segmentation.mean_shift import _effective_seed_stride, mean_shift
from backend.segmentation.region_growing import region_growing_segment
from backend.segmentation.router import SegmentationRunRequest, run_segmentation
from backend.thresholding.image_utils import (
    decode_image_bytes,
    render_colormap_base64,
)
from backend.thresholding.router import _store_image


class SegmentationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rgb = np.zeros((12, 14, 3), dtype=np.uint8)
        self.rgb[:, :7] = (220, 30, 20)
        self.rgb[:, 7:] = (15, 40, 210)

    def test_feature_extraction_supports_gray_and_color_modes(self) -> None:
        gray = np.arange(20, dtype=np.uint8).reshape(4, 5)
        positional = extract_features(
            gray,
            feature_mode="grayscale",
            gray_feature_type="intensity_position",
            lambda_pos=0.4,
        )
        self.assertEqual(positional.shape, (4, 5, 3))
        self.assertAlmostEqual(float(positional[-1, -1, 1]), 0.4)

        lab = extract_features(self.rgb, feature_mode="color", rgb_feature_type="LAB")
        self.assertEqual(lab.shape, self.rgb.shape)
        forced_color = extract_features(gray, feature_mode="color")
        self.assertEqual(forced_color.shape, (4, 5, 3))

    def test_kmeans_supports_each_notebook_distance_metric(self) -> None:
        features = extract_features(self.rgb)
        for metric in ("Euclidean", "Mahalanobis", "Cosine", "Manhattan"):
            with self.subTest(metric=metric):
                result = kmeans_segment(
                    features, n_clusters=2, similarity_metric=metric, random_state=4
                )
                self.assertEqual(result["labels"].shape, self.rgb.shape[:2])
                self.assertEqual(np.unique(result["labels"]).size, 2)
                self.assertEqual(result["reconstructed"].shape, self.rgb.shape)

    def test_mean_shift_does_not_mutate_features_and_bounds_seed_grid(self) -> None:
        features = np.full((96, 96, 1), 0.5, dtype=np.float32)
        original = features.copy()
        result = mean_shift(
            features,
            is_grayscale=True,
            gray_feature_type="only_intensity",
            h_s=3,
            h_r=0.2,
            max_iter=2,
            seed_stride=1,
        )
        np.testing.assert_array_equal(features, original)
        self.assertLessEqual(result["seed_count"], 4096)
        self.assertGreater(result["effective_seed_stride"], 1)
        self.assertEqual(result["labels"].shape, features.shape[:2])
        long_stride = _effective_seed_stride(1, 2_000_000, 1)
        capped_seed_count = int(
            np.ceil(1 / long_stride) * np.ceil(2_000_000 / long_stride)
        )
        self.assertLessEqual(capped_seed_count, 4096)

    def test_mean_shift_orders_modes_and_keeps_reconstruction_aligned(self) -> None:
        gray = np.zeros((16, 16), dtype=np.uint8)
        gray[:, 8:] = 220
        features = extract_features(
            gray, feature_mode="grayscale", gray_feature_type="only_intensity"
        )
        result = mean_shift(
            features,
            is_grayscale=True,
            gray_feature_type="only_intensity",
            h_s=3,
            h_r=0.2,
            max_iter=10,
            seed_stride=4,
        )
        self.assertTrue(np.all(np.diff(result["modes_r"][:, 0]) >= 0))
        np.testing.assert_array_equal(
            result["reconstructed"], result["modes_r"][result["labels"]]
        )

    def test_label_map_boundary_overlay_marks_region_edges(self) -> None:
        labels = np.array([[0, 0], [1, 1]], dtype=np.int32)
        encoded = render_colormap_base64(
            labels, cmap="turbo", vmin=0, vmax=1, boundary_overlay=True
        )
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            rendered = np.asarray(image.convert("RGB"))
        self.assertTrue(
            np.any(
                np.all(rendered[1] == (0, 0, 0), axis=1)
                | np.all(rendered[1] == (255, 255, 255), axis=1)
            )
        )

    def test_image_decoder_can_return_gray_and_original_rgb(self) -> None:
        stream = io.BytesIO()
        Image.fromarray(self.rgb).save(stream, format="PNG")
        gray, source = decode_image_bytes(stream.getvalue(), include_color=True)
        self.assertEqual(gray.shape, self.rgb.shape[:2])
        np.testing.assert_array_equal(source, self.rgb)

    def test_region_growing_matches_known_grid_and_ramp_results(self) -> None:
        grid = np.array(
            [
                [10, 12, 11, 50, 52],
                [11, 13, 12, 51, 90],
                [12, 11, 14, 49, 88],
                [10, 12, 13, 50, 91],
            ],
            dtype=np.float64,
        )
        result = region_growing_segment(
            grid[..., None],
            True,
            threshold=5,
            seeds=[(0, 0)],
            connectivity=4,
            smooth_sigma=0,
            min_region_size=0,
        )
        self.assertEqual(result["n_regions"], 1)
        self.assertEqual(int(np.sum(result["labels"] == 0)), 12)
        self.assertTrue(np.all(result["labels"][:, :3] == 0))
        self.assertTrue(np.all(result["labels"][:, 3:] == -1))

        ramp = np.array([[10, 14, 18, 22, 26, 30]], dtype=np.float64)
        for compare, expected in (("region_mean", 2), ("neighbor", 6)):
            with self.subTest(compare=compare):
                grown = region_growing_segment(
                    ramp[..., None],
                    True,
                    threshold=5,
                    seeds=[(0, 0)],
                    connectivity=4,
                    compare=compare,
                    smooth_sigma=0,
                    min_region_size=0,
                )
                self.assertEqual(int(np.sum(grown["labels"] == 0)), expected)

    def test_agglomerative_merge_matches_known_chain_costs(self) -> None:
        values = np.array([[1.0], [2.0], [6.0], [7.0], [20.0]])
        sizes = np.ones(5, dtype=np.float64)
        original_values = values.copy()
        original_sizes = sizes.copy()
        adjacency = np.zeros((5, 5), dtype=bool)
        for index in range(4):
            adjacency[index, index + 1] = True
            adjacency[index + 1, index] = True

        expected_costs = {"single": 4.0, "complete": 6.0, "average": 5.0, "ward": 25.0}
        for linkage, expected in expected_costs.items():
            with self.subTest(linkage=linkage):
                cluster_of, history = agglomerative_merge(
                    values,
                    sizes,
                    linkage=linkage,
                    n_clusters=2,
                    adjacency=adjacency,
                )
                self.assertEqual(len(history), 3)
                self.assertAlmostEqual(history[2][2], expected)
                groups = {
                    frozenset(np.flatnonzero(cluster_of == cluster).tolist())
                    for cluster in np.unique(cluster_of)
                }
                self.assertEqual(
                    groups,
                    {frozenset({0, 1, 2, 3}), frozenset({4})},
                )

        np.testing.assert_array_equal(values, original_values)
        np.testing.assert_array_equal(sizes, original_sizes)

    def test_new_algorithms_round_trip_on_gray_and_color(self) -> None:
        gray_id = _store_image(self.rgb[..., 0], "new-gray-test.png", self.rgb)
        color_id = _store_image(self.rgb[..., 0], "new-color-test.png", self.rgb)
        cases = [
            (
                gray_id,
                "region_growing",
                {
                    "feature_mode": "grayscale",
                    "threshold": 0.08,
                    "connectivity": 4,
                    "compare": "region_mean",
                    "smooth_sigma": 0,
                    "min_region_size": 0,
                },
            ),
            (
                gray_id,
                "agglomerative",
                {
                    "feature_mode": "grayscale",
                    "n_superpixels": 20,
                    "compactness": 10.0,
                    "linkage": "ward",
                    "n_clusters": 2,
                    "adjacent_only": True,
                },
            ),
            (
                color_id,
                "region_growing",
                {
                    "feature_mode": "color",
                    "rgb_feature_type": "LAB",
                    "threshold": 10.0,
                    "connectivity": 8,
                    "compare": "region_mean",
                    "smooth_sigma": 1.0,
                    "min_region_size": 10,
                },
            ),
            (
                color_id,
                "agglomerative",
                {
                    "feature_mode": "color",
                    "rgb_feature_type": "LAB",
                    "n_superpixels": 20,
                    "compactness": 10.0,
                    "linkage": "ward",
                    "n_clusters": 2,
                    "adjacent_only": True,
                },
            ),
        ]
        for image_id, algorithm, extra in cases:
            with self.subTest(algorithm=algorithm, image_id=image_id):
                response = run_segmentation(
                    SegmentationRunRequest(
                        image_id=image_id, algorithm=algorithm, **extra
                    )
                )
                self.assertGreaterEqual(response["cluster_count"], 1)
                self.assertEqual(response["n_regions"], response["cluster_count"])
                self.assertEqual(
                    response["meta"]["n_regions"], response["cluster_count"]
                )
                self.assertEqual((response["width"], response["height"]), (14, 12))
                for key in ("label_map_base64", "reconstructed_base64"):
                    image_data = base64.b64decode(response[key])
                    with Image.open(io.BytesIO(image_data)) as image:
                        self.assertEqual(image.size, (14, 12))

    def test_large_new_algorithm_image_is_downscaled_and_restored(self) -> None:
        large = np.tile(
            np.linspace(0, 255, 900, dtype=np.uint8)[None, :], (800, 1)
        )
        image_id = _store_image(large, "large-new-test.png", large)
        response = run_segmentation(
            SegmentationRunRequest(
                image_id=image_id,
                algorithm="agglomerative",
                feature_mode="grayscale",
                n_superpixels=12,
                compactness=10.0,
                linkage="ward",
                n_clusters=2,
                adjacent_only=True,
            )
        )
        self.assertEqual((response["width"], response["height"]), (900, 800))
        self.assertLessEqual(response["meta"]["processed_width"], 384)
        self.assertLessEqual(response["meta"]["processed_height"], 384)
        self.assertLess(response["meta"]["resize_scale"], 1.0)
        for key in ("label_map_base64", "reconstructed_base64"):
            image_data = base64.b64decode(response[key])
            with Image.open(io.BytesIO(image_data)) as image:
                self.assertEqual(image.size, (900, 800))

    def test_api_route_serializes_both_segmentation_outputs(self) -> None:
        image_id = _store_image(self.rgb[..., 0], "segmentation-test.png", self.rgb)
        for algorithm in ("kmeans", "mean_shift"):
            request = SegmentationRunRequest(
                image_id=image_id,
                algorithm=algorithm,
                rgb_feature_type="LAB",
                n_clusters=2,
                random_state=4,
                h_r=15,
            )
            response = run_segmentation(request)
            self.assertGreaterEqual(response["cluster_count"], 1)
            if algorithm == "kmeans":
                self.assertEqual(response["cluster_count"], 2)
            else:
                self.assertEqual(response["meta"]["max_iter"], 10)
                self.assertEqual(response["meta"]["seed_stride"], 20)
            for key in ("label_map_base64", "reconstructed_base64"):
                with self.subTest(algorithm=algorithm, output=key):
                    image_data = base64.b64decode(response[key])
                    with Image.open(io.BytesIO(image_data)) as image:
                        self.assertEqual(image.size, (14, 12))

        self.assertIn("/api/segmentation/run", app.openapi()["paths"])


if __name__ == "__main__":
    unittest.main()

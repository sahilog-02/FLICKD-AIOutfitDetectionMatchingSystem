"""End-to-end pipeline and API behavior, using the fakes in conftest.py"""

import json

import pytest
from fastapi.testclient import TestClient

from process_dataset import process_all_videos
from src.api.main import app
from src.pipeline import IndexNotBuiltError

RED, BLUE = (0, 0, 255), (255, 0, 0)  # BGR


def test_items_in_later_frames_are_matched_and_deduplicated(pipeline, catalog, make_video):
    assert pipeline.build_index(catalog) == 3  # the broken image is skipped
    video = make_video(colors=[RED] * 20 + [BLUE] * 10)

    products = pipeline.process(video, "v")["products"]

    assert {(p["type"], p["matched_product_id"]) for p in products} == {("top", "007"), ("top", "2")}
    assert all(p["confidence"] <= 1.0 for p in products)
    assert next(p for p in products if p["matched_product_id"] == "007")["product_name"] == "Product 007"


def test_index_survives_restart(pipeline, catalog):
    pipeline.build_index(catalog)
    restarted = type(pipeline)(pipeline.config)
    assert restarted.faiss_index.metadata == pipeline.faiss_index.metadata


def test_failed_rebuild_keeps_the_working_index(pipeline, catalog, make_video, tmp_path):
    pipeline.build_index(catalog)
    bad = tmp_path / "bad.csv"
    bad.write_text("product_id,image_url\n1,missing.png\n", encoding="utf-8")
    with pytest.raises(ValueError):
        pipeline.build_index(str(bad))
    assert pipeline.process(make_video(), "v")["products"]


def test_caption_file_is_used_even_when_nothing_matches(pipeline, catalog, make_video, tmp_path, monkeypatch):
    pipeline.build_index(catalog)
    monkeypatch.setattr(pipeline.yolo_detector, "detect", lambda frame: [])
    seen = {}
    monkeypatch.setattr(pipeline.vibe_classifier, "classify",
                        lambda **kwargs: seen.update(kwargs) or [("Boho", 0.5)])
    video = make_video()
    (tmp_path / "video.txt").write_text("festival look #boho", encoding="utf-8")

    result = pipeline.process(video, "v")

    assert seen == {"caption": "festival look", "hashtags": "#boho"}
    assert result == {"video_id": "v", "vibes": ["Boho"], "products": []}


def test_processing_without_an_index_fails(pipeline, make_video):
    with pytest.raises(IndexNotBuiltError):
        pipeline.process(make_video(), "v")


def test_dataset_continues_after_a_bad_video(pipeline, catalog, make_video, tmp_path):
    pipeline.build_index(catalog)
    (tmp_path / "videos").mkdir()
    make_video("videos/good.mp4")
    (tmp_path / "videos" / "bad.mp4").write_text("not a video")

    results = process_all_videos(str(tmp_path), str(tmp_path / "out" / "nested"), pipeline)

    assert ["error" in r for r in results] == [True, False]
    assert json.loads((tmp_path / "out" / "nested" / "good.json").read_text())["products"]


def test_api(pipeline, catalog, make_video):
    client = TestClient(app)  # not used as a context manager, so real models never load
    app.state.pipeline = pipeline
    video = {"video_id": "v", "video_path": make_video()}

    assert client.get("/health").json() == {"status": "healthy", "models_loaded": True, "index_built": False}
    assert client.post("/process-video", json=video).status_code == 400
    assert client.post("/build-index", json={"catalog_path": "nope.csv"}).status_code == 404
    assert client.post("/build-index", json={"catalog_path": catalog}).json()["num_products"] == 3
    assert client.post("/process-video", json={**video, "video_path": "nope.mp4"}).status_code == 404

    response = client.post("/process-video", json=video)
    assert response.status_code == 200
    product = response.json()["products"][0]
    assert (product["type"], product["match_type"], product["matched_product_id"]) == ("top", "exact", "007")

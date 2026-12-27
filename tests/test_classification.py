"""Tests for classification module, using the real CLIP model"""

import pytest

from src.classification import ColorClassifier, VibeClassifier
from src.config import load_config
from src.matching import CLIPEncoder

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def encoder():
    return CLIPEncoder(**load_config()["models"]["clip"])


@pytest.mark.parametrize("caption, expected", [
    ("ribbons in my hair and ballet flats", "Coquette"),
    ("getting ready for the club, sparkly heels and red lip", "Party Glam"),
    ("new jordans and oversized graphic tee in the city", "Streetcore"),
    ("Casual street style: jackets, denim and sneakers #streetwear #ootd", "Streetcore"),
    ("baby tee and cargo pants, early 2000s street look #y2k #streetwear", "Streetcore, Y2K"),
    ("my outfit today #ootd", ""),
    ("best pasta recipe", ""),
    ("asdf", ""),
])
def test_vibes(encoder, caption, expected):
    config = load_config()["vibes"]
    classifier = VibeClassifier(encoder, min_confidence=config["min_confidence"], max_gap=config["max_gap"])
    assert ", ".join(sorted(vibe for vibe, _ in classifier.classify(caption))) == expected


@pytest.mark.parametrize("rgb, expected", [((10, 10, 10), "black"), ((200, 20, 30), "red")])
def test_colors(encoder, rgb, expected):
    from PIL import Image
    embedding = encoder.encode_image(Image.new("RGB", (224, 224), rgb))
    assert ColorClassifier(encoder).classify(embedding) == expected

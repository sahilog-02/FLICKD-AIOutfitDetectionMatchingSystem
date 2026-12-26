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
    ("best pasta recipe", None),
    ("asdf", None),
])
def test_vibes(encoder, caption, expected):
    classifier = VibeClassifier(encoder, min_confidence=load_config()["vibes"]["min_confidence"])
    vibes = [vibe for vibe, _ in classifier.classify(caption)]
    assert (vibes[0] if vibes else None) == expected


@pytest.mark.parametrize("rgb, expected", [((10, 10, 10), "black"), ((200, 20, 30), "red")])
def test_colors(encoder, rgb, expected):
    from PIL import Image
    embedding = encoder.encode_image(Image.new("RGB", (224, 224), rgb))
    assert ColorClassifier(encoder).classify(embedding) == expected

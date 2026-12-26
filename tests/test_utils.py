"""Tests for utility modules"""

from src.utils import load_video_caption, extract_hashtags_from_text


def test_extract_hashtags():
    """Test hashtag extraction"""
    text = "This is a test #coquette #summer #fashion post"
    hashtags = extract_hashtags_from_text(text)
    
    assert isinstance(hashtags, str)
    assert "#coquette" in hashtags
    assert "#summer" in hashtags
    assert "#fashion" in hashtags


def test_load_video_caption_nonexistent():
    """Test loading caption from non-existent file"""
    # Use a non-existent video path
    caption = load_video_caption("/nonexistent/path/video.mp4")
    assert caption == ""


def test_bbox_expand():
    """Test bounding box expansion"""
    from src.detection import expand_bbox
    
    bbox = (10, 10, 50, 50)
    img_width, img_height = 200, 200
    
    expanded = expand_bbox(bbox, img_width, img_height, padding_ratio=0.1)
    
    assert len(expanded) == 4
    assert expanded[0] <= bbox[0]  # x should be smaller or equal
    assert expanded[1] <= bbox[1]  # y should be smaller or equal
    assert expanded[2] >= bbox[2]  # w should be larger or equal
    assert expanded[3] >= bbox[3]  # h should be larger or equal


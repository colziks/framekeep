import numpy as np

from ml.ml_app.cv.diff import compute_difference, extract_regions


def create_start_images():
    img1 = np.ones((256, 256, 3), dtype=np.uint8) * 134
    img2 = img1.copy()
    mask = np.ones((256, 256), dtype=np.uint8) * 255
    return img1, img2, mask

def test_identical():
    img1, img2, valid_mask = create_start_images()
    diff = compute_difference(img1, img2, valid_mask)
    findings = extract_regions(diff, valid_mask)

    assert diff.shape == (256, 256)
    assert diff.dtype == np.float32
    assert np.allclose(diff, 0)
    assert findings == []

def test_change():
    img1, img2, valid_mask = create_start_images()
    img2[80:120, 60:100] = 240
    diff = compute_difference(img1, img2, valid_mask)
    findings = extract_regions(diff, valid_mask)

    assert len(findings) == 1
    finding = findings[0]
    assert finding.type == "visual_change"
    assert finding.source == "ssim"
    assert 0 < finding.score <= 1
    x, y, w, h = finding.bbox_xywh
    assert x <= 60
    assert y <= 80
    assert x + w >= 100
    assert y + h >= 120

    assert abs(x - 60) <= 3
    assert abs(y - 80) <= 3
    assert abs(x + w - 100) <= 3
    assert abs(y + h - 120) <= 3

def test_invalid_area():
    """Изменения вне валидной области игнорируются."""

    reference = np.full((256, 256, 3), 128, dtype=np.uint8)
    candidate = reference.copy()

    valid_mask = np.full((256, 256), 255, dtype=np.uint8)
    valid_mask[:, :100] = 0

    candidate[30:80, 20:70] = 255

    difference = compute_difference(reference, candidate, valid_mask)
    findings = extract_regions(difference, valid_mask)

    assert np.all(difference[valid_mask == 0] == 0)
    assert findings == []

def test_multiple_regions():
    img1, img2, valid_mask = create_start_images()
    img2[30:70, 30:70] = 255
    img2[150:190, 150:190] = 0
    difference = compute_difference(img1, img2, valid_mask)
    findings = extract_regions(difference, valid_mask)

    assert len(findings) == 2
    for finding in findings:
        x, y, w, h = finding.bbox_xywh
        assert x >= 0
        assert y >= 0
        assert w > 0
        assert h > 0
        assert x + w <= 256
        assert y + h <= 256

def test_noise():
    diff = np.zeros((256, 256), dtype=np.float32)
    valid_mask = np.full((256, 256), 255, dtype=np.uint8)
    diff[50, 50] = 1.0
    diff[100, 100] = 1.0
    diff[150, 150] = 1.0
    findings = extract_regions(diff, valid_mask)
    assert findings == []
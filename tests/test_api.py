
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from main import app


client = TestClient(app)


# Helper function to generate a test image
def create_test_image():
    image = Image.new("L", (28, 28), color=0)

    draw = ImageDraw.Draw(image)

    draw.line(
        [(7, 5), (21, 5), (11, 24)],
        fill=255,
        width=3
    )

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


# Test 1: Root endpoint
def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


# Test 2: Health endpoint
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True
    assert response.json()["device"] == "cpu"


# Test 3: Valid image prediction
def test_valid_prediction():
    response = client.post(
        "/predict/",
        files={
            "file": (
                "digit.png",
                create_test_image(),
                "image/png"
            )
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert isinstance(result["prediction"], int)
    assert 0 <= result["prediction"] <= 9
    assert 0 <= result["confidence"] <= 1
    assert result["filename"] == "digit.png"


# Test 4: Prediction probabilities
def test_prediction_probabilities():
    response = client.post(
        "/predict/",
        files={
            "file": (
                "digit.png",
                create_test_image(),
                "image/png"
            )
        }
    )

    assert response.status_code == 200

    probabilities = response.json()["probabilities"]

    assert len(probabilities) == 10
    assert set(probabilities) == set(map(str, range(10)))

    for probability in probabilities.values():
        assert 0 <= probability <= 1

    assert sum(probabilities.values()) == pytest.approx(
        1.0, abs=0.001
    )


# Test 5: Missing file
def test_missing_file():
    response = client.post("/predict/")

    assert response.status_code == 422


# Test 6: Unsupported file type
def test_unsupported_file_type():
    response = client.post(
        "/predict/",
        files={
            "file": (
                "test.txt",
                b"Invalid file type",
                "text/plain"
            )
        }
    )

    assert response.status_code == 415


# Test 7: Corrupted image
def test_corrupted_image():
    response = client.post(
        "/predict/",
        files={
            "file": (
                "corrupted.png",
                b"This is not an image",
                "image/png"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Invalid or corrupted image."
    )


# Test 8: Empty image
def test_empty_image():
    response = client.post(
        "/predict/",
        files={
            "file": (
                "empty.png",
                b"",
                "image/png"
            )
        }
    )

    assert response.status_code == 400


# Test 9: File size limit
def test_large_file():
    large_file = b"0" * (5 * 1024 * 1024 + 1)

    response = client.post(
        "/predict/",
        files={
            "file": (
                "large.png",
                large_file,
                "image/png"
            )
        }
    )

    assert response.status_code == 413


# Test 10: RGB image preprocessing
def test_rgb_image():
    image = Image.new("RGB", (56, 56), color="black")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    response = client.post(
        "/predict/",
        files={
            "file": (
                "rgb.png",
                buffer.getvalue(),
                "image/png"
            )
        }
    )

    assert response.status_code == 200
    assert 0 <= response.json()["prediction"] <= 9

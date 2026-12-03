import numpy as np

from src.vision import VisionProcessor
from src.state_detection import StateDetector
from src.decision_engine import DecisionEngine
from src.action_engine import ActionEngine


def test_vision_processor():

    processor = VisionProcessor()

    image = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    result = processor.preprocess(image)

    assert result.shape == (128, 128)


def test_state_detector():

    detector = StateDetector()

    frame = np.zeros((128, 128))

    result = detector.detect(frame)

    assert "mean" in result
    assert "std" in result


def test_decision_engine():

    engine = DecisionEngine(
        input_size=4,
        output_size=5
    )

    action = engine.predict(
        [0.5, 0.2, 0.0, 1.0]
    )

    assert 0 <= action < 5


def test_action_engine():

    engine = ActionEngine(
        ["left", "right", "jump"]
    )

    assert engine.select_action(0) == "left"

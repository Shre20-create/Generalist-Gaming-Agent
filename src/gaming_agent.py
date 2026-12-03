from src.vision import VisionProcessor
from src.state_detection import StateDetector
from src.decision_engine import DecisionEngine
from src.action_engine import ActionEngine


class GeneralistGamingAgent:

    def __init__(self, available_actions):

        self.vision = VisionProcessor()

        self.state_detector = StateDetector()

        self.decision_engine = DecisionEngine(
            input_size=4,
            output_size=len(available_actions)
        )

        self.action_engine = ActionEngine(
            available_actions
        )

    def predict(self, game_screen):

        processed = self.vision.preprocess(
            game_screen
        )

        state = self.state_detector.detect(
            processed
        )

        features = [
            state["mean"],
            state["std"],
            state["min"],
            state["max"]
        ]

        action_id = self.decision_engine.predict(
            features
        )

        action = self.action_engine.select_action(
            action_id
        )

        return action

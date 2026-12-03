import numpy as np


class StateDetector:

    def __init__(self):

        self.previous_frame = None

    def detect(self, frame):

        if frame is None:
            raise ValueError("Frame cannot be None")

        frame = np.asarray(
            frame,
            dtype=np.float32
        )

        state = {
            "mean": float(np.mean(frame)),
            "std": float(np.std(frame)),
            "min": float(np.min(frame)),
            "max": float(np.max(frame))
        }

        if self.previous_frame is not None:

            difference = np.mean(
                np.abs(
                    frame - self.previous_frame
                )
            )

            state["frame_difference"] = float(
                difference
            )

        else:

            state["frame_difference"] = 0.0

        self.previous_frame = frame.copy()

        return state

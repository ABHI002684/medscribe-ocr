
import re
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd


ACTIONS = ("accept", "lexicon", "review")


def normalize(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def similarity(left, right):
    left_norm = normalize(left)
    right_norm = normalize(right)

    if not left_norm or not right_norm:
        return 0.0

    return SequenceMatcher(None, left_norm, right_norm).ratio()


class OCREnvironment:
    def __init__(
        self,
        predictions_path,
        ground_truth_path,
        lexicon_path,
        correction_threshold=0.75,
        review_cost=0.20,
    ):
        predictions = pd.read_csv(predictions_path)
        ground_truth = pd.read_csv(ground_truth_path)

        data = ground_truth.merge(
            predictions,
            left_on="Images",
            right_on="filename",
            validate="one_to_one",
        )

        if len(data) != len(ground_truth):
            raise ValueError("Some ground-truth rows have no prediction.")

        self.lexicon = [
            line.strip()
            for line in Path(lexicon_path).read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if not self.lexicon:
            raise ValueError("Lexicon is empty.")

        self.data = data.reset_index(drop=True)
        self.correction_threshold = correction_threshold
        self.review_cost = review_cost
        self.index = 0

    def __len__(self):
        return len(self.data)

    def reset(self):
        self.index = 0
        return self.get_state()

    def get_candidate(self, prediction):
        best_candidate = prediction
        best_score = 0.0

        for candidate in self.lexicon:
            score = similarity(prediction, candidate)

            if score > best_score:
                best_score = score
                best_candidate = candidate

        if best_score < self.correction_threshold:
            return prediction, best_score

        return best_candidate, best_score

    def get_state(self):
        if self.index >= len(self.data):
            return None

        row = self.data.iloc[self.index]
        prediction = str(row["prediction"])
        candidate, score = self.get_candidate(prediction)

        # Discretized state for tabular policy learning.
        similarity_bucket = min(int(score * 5), 4)
        length_bucket = min(len(prediction) // 5, 3)
        candidate_differs = int(candidate != prediction)

        return (
            similarity_bucket,
            length_bucket,
            candidate_differs,
        )

    def step(self, action):
        if action not in ACTIONS:
            raise ValueError(f"Unknown action: {action}")

        if self.index >= len(self.data):
            raise RuntimeError("Episode has ended. Call reset().")

        row = self.data.iloc[self.index]

        prediction = str(row["prediction"])
        actual = str(row["Text"])

        candidate, score = self.get_candidate(prediction)

        if action == "accept":
            output = prediction
            reward = 1.0 if output == actual else -1.0

        elif action == "lexicon":
            output = candidate
            reward = 1.0 if output == actual else -1.25

        else:
            # Offline simulation: a human reviewer supplies the
            # correct transcription, with an explicit review cost.
            output = actual
            reward = 1.0 - self.review_cost

        correct = output == actual

        self.index += 1
        done = self.index >= len(self.data)

        info = {
            "action": action,
            "prediction": prediction,
            "candidate": candidate,
            "ground_truth": actual,
            "output": output,
            "correct": correct,
            "similarity": score,
            "reviewed": action == "review",
        }

        return self.get_state(), reward, done, info

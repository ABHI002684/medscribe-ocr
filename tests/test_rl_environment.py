
import pandas as pd

from medscribe.rl.environment import OCREnvironment


def test_environment_actions(tmp_path):
    predictions = tmp_path / "predictions.csv"
    truth = tmp_path / "truth.csv"
    lexicon = tmp_path / "lexicon.txt"

    pd.DataFrame({
        "filename": ["a.jpg"],
        "prediction": ["Ceftriaxone"],
    }).to_csv(predictions, index=False)

    pd.DataFrame({
        "Images": ["a.jpg"],
        "Text": ["Ceftriaxone"],
    }).to_csv(truth, index=False)

    lexicon.write_text("Ceftriaxone\nParacetamol", encoding="utf-8")

    env = OCREnvironment(
        predictions, truth, lexicon, review_cost=0.75
    )

    state = env.reset()
    assert state is not None

    next_state, reward, done, info = env.step("accept")

    assert reward == 1.0
    assert info["correct"] is True
    assert done is True
    assert next_state is None


def test_review_has_cost(tmp_path):
    predictions = tmp_path / "predictions.csv"
    truth = tmp_path / "truth.csv"
    lexicon = tmp_path / "lexicon.txt"

    pd.DataFrame({
        "filename": ["a.jpg"],
        "prediction": ["WrongName"],
    }).to_csv(predictions, index=False)

    pd.DataFrame({
        "Images": ["a.jpg"],
        "Text": ["CorrectName"],
    }).to_csv(truth, index=False)

    lexicon.write_text("CorrectName", encoding="utf-8")

    env = OCREnvironment(
        predictions, truth, lexicon, review_cost=0.75
    )

    env.reset()
    _, reward, done, info = env.step("review")

    assert reward == 0.25
    assert info["correct"] is True
    assert done is True

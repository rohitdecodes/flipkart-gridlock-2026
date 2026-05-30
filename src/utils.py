# src/utils.py
import os, random, numpy as np

SEED = 42
DATA_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
SUBMISSIONS_DIR = "submissions"
PREDICTIONS_DIR = "predictions"
MODELS_DIR = "models"
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
SUB_PATH = os.path.join(DATA_DIR, "sample_submission.csv")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def r2_score_scaled(actual, predicted):
    from sklearn.metrics import r2_score

    return max(0.0, 100.0 * r2_score(actual, predicted))

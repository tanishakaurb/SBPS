"""
BurnoutPredictor — ML model for student burnout prediction.
Uses Random Forest Classifier with synthetic training data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline


FEATURE_NAMES = [
    "study_hours",
    "assignment_load",
    "attendance",
    "exam_anxiety",
    "sleep_hours",
    "screen_time",
    "exercise_days",
    "social_hours",
    "stress_level",
    "motivation",
    "support_system",
    "hobbies_hours",
]

LABEL_MAP = {0: "Low Risk 🟢", 1: "Moderate Risk 🟡", 2: "High Risk 🔴"}


def _generate_dataset(n=1500, seed=42):
    """Generate realistic synthetic student burnout data."""
    rng = np.random.default_rng(seed)

    study_hours     = rng.uniform(0, 16, n)
    assignment_load = rng.uniform(0, 20, n)
    attendance      = rng.uniform(40, 100, n)
    exam_anxiety    = rng.uniform(1, 10, n)
    sleep_hours     = rng.uniform(3, 11, n)
    screen_time     = rng.uniform(0, 10, n)
    exercise_days   = rng.uniform(0, 7, n)
    social_hours    = rng.uniform(0, 30, n)
    stress_level    = rng.uniform(1, 10, n)
    motivation      = rng.uniform(1, 10, n)
    support_system  = rng.uniform(1, 10, n)
    hobbies_hours   = rng.uniform(0, 20, n)

    # Burnout score formula (0–10 scale)
    burnout_score = (
        0.18 * (study_hours / 16 * 10)           # High study → burnout
        + 0.12 * (assignment_load / 20 * 10)      # High load → burnout
        + 0.15 * exam_anxiety                      # High anxiety → burnout
        + 0.20 * stress_level                      # High stress → burnout
        - 0.18 * (sleep_hours / 11 * 10)          # More sleep → less burnout
        + 0.10 * (screen_time / 10 * 10)           # More screen → burnout
        - 0.08 * (exercise_days / 7 * 10)         # Exercise helps
        - 0.06 * (social_hours / 30 * 10)         # Social helps
        - 0.10 * motivation                        # Motivation helps
        - 0.08 * support_system                    # Support helps
        - 0.05 * (hobbies_hours / 20 * 10)        # Hobbies help
    )

    # Normalize to 0–10
    burnout_score = (burnout_score - burnout_score.min()) / (
        burnout_score.max() - burnout_score.min()
    ) * 10
    burnout_score += rng.normal(0, 0.3, n)  # small noise
    burnout_score = np.clip(burnout_score, 0, 10)

    # Labels
    labels = np.where(burnout_score < 4, 0, np.where(burnout_score < 7, 1, 2))

    df = pd.DataFrame(
        {
            "study_hours": study_hours,
            "assignment_load": assignment_load,
            "attendance": attendance,
            "exam_anxiety": exam_anxiety,
            "sleep_hours": sleep_hours,
            "screen_time": screen_time,
            "exercise_days": exercise_days,
            "social_hours": social_hours,
            "stress_level": stress_level,
            "motivation": motivation,
            "support_system": support_system,
            "hobbies_hours": hobbies_hours,
            "burnout_score": burnout_score,
            "label": labels,
        }
    )
    return df


class BurnoutPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.train_acc = None
        self.test_acc = None
        self.cm = None
        self.feature_importances_ = None
        self.dataset = None

    def train(self):
        df = _generate_dataset()
        self.dataset = df

        X = df[FEATURE_NAMES].values
        y = df["label"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        X_train_s = self.scaler.fit_transform(X_train)
        X_test_s  = self.scaler.transform(X_test)

        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            random_state=42,
            class_weight="balanced",
        )
        rf.fit(X_train_s, y_train)

        self.model = rf
        self.feature_importances_ = rf.feature_importances_
        self.train_acc = accuracy_score(y_train, rf.predict(X_train_s))
        self.test_acc  = accuracy_score(y_test,  rf.predict(X_test_s))
        self.cm = confusion_matrix(y_test, rf.predict(X_test_s)).tolist()

        return self

    def _compute_burnout_score(self, features: dict) -> float:
        """Deterministic burnout score from raw features (0–10)."""
        f = features
        score = (
            0.18 * (f["study_hours"] / 16 * 10)
            + 0.12 * (f["assignment_load"] / 20 * 10)
            + 0.15 * f["exam_anxiety"]
            + 0.20 * f["stress_level"]
            - 0.18 * (f["sleep_hours"] / 11 * 10)
            + 0.10 * (f["screen_time"] / 10 * 10)
            - 0.08 * (f["exercise_days"] / 7 * 10)
            - 0.06 * (f["social_hours"] / 30 * 10)
            - 0.10 * f["motivation"]
            - 0.08 * f["support_system"]
            - 0.05 * (f["hobbies_hours"] / 20 * 10)
        )
        # Stretch to 0–10 using the dataset range
        ds_scores = (
            0.18 * (self.dataset["study_hours"] / 16 * 10)
            + 0.12 * (self.dataset["assignment_load"] / 20 * 10)
            + 0.15 * self.dataset["exam_anxiety"]
            + 0.20 * self.dataset["stress_level"]
            - 0.18 * (self.dataset["sleep_hours"] / 11 * 10)
            + 0.10 * (self.dataset["screen_time"] / 10 * 10)
            - 0.08 * (self.dataset["exercise_days"] / 7 * 10)
            - 0.06 * (self.dataset["social_hours"] / 30 * 10)
            - 0.10 * self.dataset["motivation"]
            - 0.08 * self.dataset["support_system"]
            - 0.05 * (self.dataset["hobbies_hours"] / 20 * 10)
        )
        normalized = (score - ds_scores.min()) / (ds_scores.max() - ds_scores.min()) * 10
        return float(np.clip(normalized, 0, 10))

    def predict(self, features: dict) -> dict:
        assert self.model is not None, "Call .train() first."

        X = np.array([[features[f] for f in FEATURE_NAMES]])
        X_s = self.scaler.transform(X)

        pred_class = int(self.model.predict(X_s)[0])
        proba = self.model.predict_proba(X_s)[0]
        burnout_score = self._compute_burnout_score(features)

        # Feature importances
        imp = [
            {"feature": name.replace("_", " ").title(), "importance": float(val)}
            for name, val in zip(FEATURE_NAMES, self.feature_importances_)
        ]

        return {
            "label": LABEL_MAP[pred_class],
            "burnout_score": burnout_score,
            "probabilities": {
                "Low Risk": float(proba[0]),
                "Moderate Risk": float(proba[1]),
                "High Risk": float(proba[2]),
            },
            "feature_importances": imp,
        }

    def get_feature_risks(self, features: dict) -> dict:
        """Return per-feature risk contribution (0–10 scale)."""
        weights = {
            "study_hours":     (features["study_hours"] / 16 * 10),
            "assignment_load": (features["assignment_load"] / 20 * 10),
            "exam_anxiety":    features["exam_anxiety"],
            "stress_level":    features["stress_level"],
            "sleep_hours":     max(0, 10 - features["sleep_hours"] / 11 * 10),
            "screen_time":     features["screen_time"] / 10 * 10,
            "exercise_days":   max(0, 10 - features["exercise_days"] / 7 * 10),
            "social_hours":    max(0, 10 - features["social_hours"] / 30 * 10),
            "motivation":      max(0, 10 - features["motivation"]),
            "support_system":  max(0, 10 - features["support_system"]),
        }
        return {k.replace("_", " ").title(): round(v, 2) for k, v in weights.items()}

    def get_model_info(self) -> dict:
        return {
            "model_type": "Random Forest",
            "train_accuracy": self.train_acc,
            "test_accuracy":  self.test_acc,
            "confusion_matrix": self.cm,
        }

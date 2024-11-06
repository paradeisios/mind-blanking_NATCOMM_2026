# %%
from sklearn.model_selection._split import _RepeatedSplits
from sklearn.model_selection import StratifiedGroupKFold
from imblearn.ensemble import BalancedRandomForestClassifier
from julearn.pipeline import PipelineCreator
from xgboost import XGBClassifier
from skopt.space import Real, Integer, Categorical

# %%
STATE = 2024
N_SPLITS = 5
N_REPEATS = 10
METRICS = ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]


# %%
class RepeatedStratifiedGroupKFold(_RepeatedSplits):
    def __init__(self, *, n_splits=5, n_repeats=10, random_state=2024):
        super().__init__(
            StratifiedGroupKFold,
            n_repeats=n_repeats,
            random_state=random_state,
            n_splits=n_splits,
        )


def get_creator(model, random_state=2024):
    creator = PipelineCreator(problem_type="classification", apply_to="*")
    creator.add("zscore")
    match model:
        case "svm":
            creator.add(
                "svm",
                C=Real(1e-5, 1e3, prior="log-uniform"),
                gamma=Real(1e-5, 1, prior="log-uniform"),
                kernel=Categorical(["sigmoid", "poly"]),
                name=model,
            )
        case "rf":
            creator.add(
                "rf",
                n_estimators=100,
                criterion=Categorical(["entropy", "gini"]),
                max_depth=Integer(5, 100),
                max_features=Real(0.1, 0.9),
                random_state=random_state,
                name=model,
            )

        case "et":
            creator.add(
                "et",
                n_estimators=100,
                criterion=Categorical(["entropy", "gini"]),
                max_depth=Integer(5, 100),
                max_features=Real(0.1, 0.9),
                random_state=random_state,
                name=model,
            )
        case "ada":
            creator.add(
                "adaboost",
                n_estimators=100,
                learning_rate=Real(1e-3, 1, prior="log-uniform"),
                random_state=random_state,
                name=model,
            )
        case "xgb":
            creator.add(
                XGBClassifier(),
                n_estimators=100,
                learning_rate=Real(1e-3, 1, prior="log-uniform"),
                min_child_weight=Integer(1, 10),
                random_state=random_state,
                name=model,
            )
        case "brf":
            creator.add(
                BalancedRandomForestClassifier(),
                criterion=Categorical(["entropy", "gini"]),
                max_depth=Integer(5, 100),
                max_features=Real(0.1, 0.9),
                name=model,
            )
        case "dummy":
            creator.add(
                "dummy",
                strategy="stratified",
                name="dummy",
            )
        case "test":
            creator.add(
                "rf",
                name="test",
            )

    return creator

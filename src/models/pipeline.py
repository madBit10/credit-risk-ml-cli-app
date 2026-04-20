from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from src.utils.logger import get_logger

logger = get_logger(__name__)

def build_and_train_pipeline(X_train, y_train, params: dict):

    logger.info("Starting the build and train pipeline...")

    
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("model", RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            random_state=params["random_state"],
            class_weight=params["class_weight"]
        ))
    ]).fit(X_train, y_train)
    
    
    logger.info("The build and train pipeline executed.....")
    
    return pipeline

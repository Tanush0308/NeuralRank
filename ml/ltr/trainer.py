import numpy as np
import json
from pathlib import Path
from ml.ltr.ltr_model import LambdaMARTRanker
from ml.ltr.features import FEATURE_NAMES
from ml.ltr.preprocessing import FeatureProcessor
from backend.core.config import PROJECT_ROOT

def main():
    data_dir = PROJECT_ROOT / "data" / "ltr"
    
    print("Loading datasets...")
    X_train = np.load(data_dir / "train_features.npy")
    y_train = np.load(data_dir / "train_labels.npy")
    groups_train = np.load(data_dir / "train_groups.npy")
    
    try:
        X_val = np.load(data_dir / "val_features.npy")
        y_val = np.load(data_dir / "val_labels.npy")
        groups_val = np.load(data_dir / "val_groups.npy")
    except FileNotFoundError:
        X_val, y_val, groups_val = None, None, None
    
    print(f"Train size: {X_train.shape[0]}, Val size: {X_val.shape[0] if X_val is not None else 0}")
    
    processor = FeatureProcessor()
    processor.fit(X_train)
    X_train = processor.transform(X_train)
    if X_val is not None:
        X_val = processor.transform(X_val)
    processor.save(PROJECT_ROOT / "models" / "ltr" / "feature_processor.pkl")
    
    print("Initializing LambdaMART...")
    ranker = LambdaMARTRanker()
    
    print("Training...")
    ranker.train(X_train, y_train, groups_train, X_val, y_val, groups_val)
    
    print("Training complete.")
    importance = ranker.get_feature_importance(FEATURE_NAMES)
    
    print("\nImportant features:")
    for k, v in sorted(importance.items(), key=lambda x: x[1], reverse=True):
        print(f"{k}")
        
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "ltr_feature_importance.json", "w") as f:
        json.dump(importance, f, indent=4)
        
    ranker.save(
        filepath=str(PROJECT_ROOT / "models" / "ltr" / "lambdamart.pkl"),
        feature_names=FEATURE_NAMES,
        metadata={
            "dataset_size": {"train": int(X_train.shape[0]), "val": int(X_val.shape[0]) if X_val is not None else 0}
        }
    )
    print("Model saved to models/ltr/")

if __name__ == "__main__":
    main()

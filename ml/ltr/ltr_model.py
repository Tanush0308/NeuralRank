import lightgbm as lgb
import pickle
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


class LambdaMARTRanker:
    """
    Production LambdaMART Learning-To-Rank model wrapper.
    """

    def __init__(self):

        self.model = None

        self.feature_names = None

        self.params = {

            "objective": "lambdarank",

            "metric": "ndcg",

            "boosting_type": "gbdt",

            "num_leaves": 63,

            "learning_rate": 0.03,

            "n_estimators": 1000,

            "min_child_samples": 30,

            "subsample": 0.8,

            "colsample_bytree": 0.8,

            "random_state": 42,

            "n_jobs": -1

        }


    # ==================================================
    # Prepare Features
    # ==================================================

    def _prepare_features(self, X):

        """
        Ensures training and inference feature format match.
        Prevents LightGBM feature-name warnings.
        """

        if isinstance(X, pd.DataFrame):

            return X


        if self.feature_names is not None:

            return pd.DataFrame(
                X,
                columns=self.feature_names
            )


        return X



    # ==================================================
    # Train LambdaMART
    # ==================================================

    def train(
        self,
        X_train,
        y_train,
        groups_train,
        X_val=None,
        y_val=None,
        groups_val=None,
        feature_names=None
    ):


        self.feature_names = feature_names


        X_train = self._prepare_features(
            X_train
        )


        if X_val is not None:

            X_val = self._prepare_features(
                X_val
            )


        self.model = lgb.LGBMRanker(
            **self.params
        )


        eval_set = None

        eval_group = None

        callbacks = []


        if X_val is not None and len(X_val) > 0:


            eval_set = [

                (
                    X_train,
                    y_train
                ),

                (
                    X_val,
                    y_val
                )

            ]


            eval_group = [

                groups_train,

                groups_val

            ]


            callbacks.append(

                lgb.early_stopping(
                    stopping_rounds=100
                )

            )



        self.model.fit(

            X_train,

            y_train,


            group=groups_train,


            eval_set=eval_set,


            eval_group=eval_group,


            eval_at=[

                1,

                3,

                5,

                10

            ],


            callbacks=callbacks

        )


    # ==================================================
    # Predict
    # ==================================================

    def predict(
        self,
        X
    ):


        if self.model is None:

            raise ValueError(
                "LambdaMART model is not trained or loaded."
            )


        X = self._prepare_features(
            X
        )


        return self.model.predict(
            X
        )



    # ==================================================
    # Feature Importance
    # ==================================================

    def get_feature_importance(
        self,
        feature_names=None
    ):


        if self.model is None:

            return {}


        names = (

            feature_names

            or

            self.feature_names

        )


        if names is None:

            names = [

                f"feature_{i}"

                for i in range(
                    len(
                        self.model.feature_importances_
                    )
                )

            ]



        importance = (

            self.model.feature_importances_

        )


        total = np.sum(
            importance
        )


        if total > 0:


            importance = (

                importance

                /

                total

                *

                100

            )



        return {

            name: float(score)

            for name, score

            in zip(
                names,
                importance
            )

        }



    # ==================================================
    # Explain Prediction
    # ==================================================

    def explain(
        self,
        features,
        feature_names=None
    ):


        if len(features.shape) == 1:

            features = features.reshape(
                1,
                -1
            )


        score = self.predict(
            features
        )[0]


        importance = self.get_feature_importance(
            feature_names
        )


        top_features = sorted(

            importance.items(),

            key=lambda x: x[1],

            reverse=True

        )[:3]



        return {


            "final_score": float(
                score
            ),


            "important_features": [

                feature

                for feature, _

                in top_features

            ]

        }



    # ==================================================
    # Save Model
    # ==================================================

    def save(
        self,
        filepath,
        feature_names,
        metadata=None
    ):


        path = Path(
            filepath
        )


        path.parent.mkdir(

            parents=True,

            exist_ok=True

        )


        self.feature_names = feature_names



        with open(
            path,
            "wb"
        ) as f:


            pickle.dump(
                self.model,
                f
            )



        with open(

            path.parent / "features.json",

            "w"

        ) as f:


            json.dump(

                feature_names,

                f,

                indent=4

            )



        if metadata is None:

            metadata = {}



        metadata.update(

            {

                "training_date":

                    datetime.now().isoformat(),


                "feature_count":

                    len(
                        feature_names
                    ),


                "feature_names":

                    feature_names,


                "model_version":

                    metadata.get(

                        "model_version",

                        "1.0"

                    )

            }

        )



        with open(

            path.parent / "metadata.json",

            "w"

        ) as f:


            json.dump(

                metadata,

                f,

                indent=4

            )



    # ==================================================
    # Load Model
    # ==================================================

    def load(
        self,
        filepath
    ):


        path = Path(
            filepath
        )


        with open(
            path,
            "rb"
        ) as f:


            self.model = pickle.load(
                f
            )



        feature_file = (

            path.parent

            /

            "features.json"

        )


        if feature_file.exists():


            with open(
                feature_file,
                "r"
            ) as f:


                self.feature_names = json.load(
                    f
                )


        else:


            self.feature_names = None
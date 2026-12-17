import pickle
import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, DoubleType
from sklearn.ensemble import RandomForestClassifier


def load_higgs_df(spark, data_path, n_train, n_test, k):

    schema = StructType(
        [StructField("label", DoubleType(), False)]
        + [StructField(f"f{i}", DoubleType(), False) for i in range(1, 29)]
    )

    # Read only the first n_train + n_test rows and assign a sequential index
    indexed_df = (
        spark.read.csv(data_path, header=False, schema=schema)
        .limit(n_train + n_test)
        .coalesce(1)
        .withColumn("idx", F.monotonically_increasing_id())
        .cache()
    )

    train_df = (
        indexed_df
        .filter(F.col("idx") < n_train)
        .drop("idx")
        .repartition(k)
        .cache()
    )

    test_df = (
        indexed_df
        .filter((F.col("idx") >= n_train) & (F.col("idx") < n_train + n_test))
        .drop("idx")
        .repartition(k)
        .cache()
    )

    return train_df, test_df


def train_local_rf_df(train_df, k, n_trees=100, max_depth=10, seed=42):
    """Train a local Random Forest per partition using Spark DataFrames (mapInPandas) and sklearn."""
    if train_df.rdd.getNumPartitions() != k:
        train_df = train_df.repartition(k)

    # Split the total number of trees across the K partitions
    trees_per_part = max(1, n_trees // k)

    def train_partition(iterator):
        batches = list(iterator)
        if not batches:
            return

        pdf = pd.concat(batches, ignore_index=True)
        y = pdf["label"].to_numpy(dtype=np.int32)
        X = pdf.drop(columns=["label"]).to_numpy(dtype=np.float32)

        clf = RandomForestClassifier(
            n_estimators=trees_per_part,
            max_depth=max_depth,
            n_jobs=1,  # Sklearn dont take spark cores
            random_state=seed,
        )
        clf.fit(X, y)

        # Serialize model as bytes to return it in a Spark DataFrame
        yield pd.DataFrame({"model": [pickle.dumps(clf)]})

    model_rows = train_df.mapInPandas(train_partition, schema="model BINARY").collect()
    local_models = [pickle.loads(r["model"]) for r in model_rows]
    return local_models


def predict_local_rf_df(sc, test_df, local_models):

    # Send the trained sub-forests to all workers once
    models_bc = sc.broadcast(local_models)

    def predict_partition(iterator):
        for pdf in iterator:
            y_true = pdf["label"].to_numpy(dtype=np.int32)
            X_test = pdf.drop(columns=["label"]).to_numpy(dtype=np.float32)

            # Average probs
            probs_sum = np.zeros(len(pdf), dtype=np.float64)
            for model in models_bc.value:
                probs_sum += model.predict_proba(X_test)[:, 1]

            probs_avg = probs_sum / len(models_bc.value)
            preds = (probs_avg >= 0.5).astype(np.int32)

            yield pd.DataFrame({"y_true": y_true, "y_pred": preds, "y_prob": probs_avg})

    results_pdf = test_df.mapInPandas(
        predict_partition, schema="y_true INT, y_pred INT, y_prob DOUBLE"
    ).toPandas()
    return results_pdf

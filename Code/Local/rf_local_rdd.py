import numpy as np
from sklearn.ensemble import RandomForestClassifier


def load_higgs_rdd(spark, data_path, n_train, n_test, k):#Usar esta o luego la que sea peor caragr los experiemtos de igual manera
    raw_rdd = (
        spark.read.csv(data_path, header=False, inferSchema=False)
        .limit(n_train + n_test)
        .rdd
        .map(lambda row: ([float(x) for x in row[1:]], int(float(row[0]))))
        .cache()
    )

    indexed_rdd = raw_rdd.zipWithIndex()

    train_rdd = (
        indexed_rdd
        .filter(lambda x: x[1] < n_train)
        .map(lambda x: x[0])
        .repartition(k)
        .cache()
    )

    test_rdd = (
        indexed_rdd
        .filter(lambda x: n_train <= x[1] < n_train + n_test)
        .map(lambda x: x[0])
        .repartition(k)
        .cache()
    )

    return train_rdd, test_rdd


def train_local_rf_rdd(train_rdd, k, n_trees=100, max_depth=10, seed=42):

    if train_rdd.getNumPartitions() != k:
        train_rdd = train_rdd.repartition(k)

    # Split the total number of trees across the K partitions
    trees_per_part = max(1, n_trees // k)

    def train_partition(part_idx, iterator):
        rows = list(iterator)
        if not rows:
            return

        X = np.array([r[0] for r in rows], dtype=np.float32)
        y = np.array([r[1] for r in rows], dtype=np.int32)

        clf = RandomForestClassifier(
            n_estimators=trees_per_part,
            max_depth=max_depth,
            n_jobs=1,  # Sklearn dont take spark cores
            random_state=seed + part_idx,
        )
        clf.fit(X, y)
        yield clf

    local_models = train_rdd.mapPartitionsWithIndex(train_partition).collect()
    return local_models


def predict_local_rf_rdd(sc, test_rdd, local_models):

    # Send the trained sub-forests to all workers once
    models_bc = sc.broadcast(local_models)

    def predict_partition(iterator):
        rows = list(iterator)
        if not rows:
            return

        X_test = np.array([r[0] for r in rows], dtype=np.float32)
        y_true = [int(r[1]) for r in rows]

        # Average probs
        probs_sum = np.zeros(len(rows), dtype=np.float64)
        for model in models_bc.value:
            probs_sum += model.predict_proba(X_test)[:, 1]

        probs_avg = probs_sum / len(models_bc.value)
        preds = (probs_avg >= 0.5).astype(int)

        for yt, yp, prob in zip(y_true, preds, probs_avg):
            yield (yt, int(yp), float(prob))

    results = test_rdd.mapPartitions(predict_partition).collect()
    return results

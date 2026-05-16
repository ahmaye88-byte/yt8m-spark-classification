"""Train LR or RF using local[N] mode — single JVM, N parallel threads."""
import sys, json, time
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import array_to_vector
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.mllib.evaluation import MulticlassMetrics
from pyspark import StorageLevel

DATA_PATH = 'data/parquet/half-train-final'
SAMPLE_FRACTION = 0.10
RANDOM_SEED = 42


def build_spark(num_threads):
    spark = (SparkSession.builder
             .appName(f'yt8m_train_{num_threads}t')
             .master(f'local[{num_threads}]')
             .config('spark.driver.memory', '8g')
             .config('spark.driver.maxResultSize', '2g')
             .config('spark.driver.host', '127.0.0.1')
             .config('spark.sql.shuffle.partitions', str(max(num_threads * 2, 8)))
             .config('spark.sql.adaptive.enabled', 'false')
             .config('spark.memory.fraction', '0.6')
             .config('spark.memory.storageFraction', '0.3')
             .getOrCreate())
    spark.sparkContext.setLogLevel('ERROR')
    return spark


def assemble_features(df):
    df = (df.withColumn('rgb_vec', array_to_vector(col('mean_rgb')))
            .withColumn('audio_vec', array_to_vector(col('mean_audio'))))
    return (VectorAssembler(inputCols=['rgb_vec', 'audio_vec'],
                            outputCol='features')
            .transform(df)
            .select('features', col('vertical_label').alias('label')))


def macro_f1(predictions):
    rdd = predictions.select('prediction', 'label').rdd.map(
        lambda r: (float(r[0]), float(r[1])))
    mm = MulticlassMetrics(rdd)
    labels = sorted(set(predictions.select('label').rdd.flatMap(lambda x: x).collect()))
    f1s = [mm.fMeasure(float(lbl), 1.0) for lbl in labels]
    return sum(f1s) / len(f1s) if f1s else 0.0


def main():
    if len(sys.argv) != 4:
        print("Usage: train_and_evaluate.py <algorithm> <num_threads> <output_json>")
        sys.exit(1)
    algorithm = sys.argv[1]
    num_threads = int(sys.argv[2])
    output_json = sys.argv[3]

    spark = build_spark(num_threads)
    print(f"\n[{algorithm.upper()} | {num_threads} threads] starting")
    print(f"Master: {spark.sparkContext.master}")
    print(f"Default parallelism: {spark.sparkContext.defaultParallelism}")

    df = spark.read.parquet(DATA_PATH).sample(fraction=SAMPLE_FRACTION, seed=RANDOM_SEED)
    df = assemble_features(df).repartition(num_threads * 2)

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=RANDOM_SEED)
    train_df = train_df.persist(StorageLevel.MEMORY_AND_DISK)
    train_count = train_df.count()
    test_count = test_df.count()
    print(f"train={train_count:,}  test={test_count:,}")

    if algorithm == 'lr':
        clf = LogisticRegression(maxIter=20, regParam=0.01,
                                 featuresCol='features', labelCol='label')
    elif algorithm == 'rf':
        clf = RandomForestClassifier(numTrees=20, maxDepth=6,
                                     subsamplingRate=0.7, seed=RANDOM_SEED,
                                     featuresCol='features', labelCol='label')
    else:
        raise SystemExit(f"Unknown algorithm: {algorithm}")

    print(f"Training {algorithm}...")
    t0 = time.time()
    model = clf.fit(train_df)
    train_time = time.time() - t0
    print(f"Train time: {train_time:.2f}s")
    train_df.unpersist()

    print("Evaluating...")
    predictions = model.transform(test_df).select('prediction', 'label').persist(StorageLevel.MEMORY_AND_DISK)
    predictions.count()

    def m(name):
        return MulticlassClassificationEvaluator(
            labelCol='label', predictionCol='prediction', metricName=name
        ).evaluate(predictions)

    result = {
        'algorithm': algorithm,
        'master': spark.sparkContext.master,
        'num_threads': num_threads,
        'sample_fraction': SAMPLE_FRACTION,
        'train_records': train_count,
        'test_records': test_count,
        'train_time_sec': round(train_time, 3),
        'accuracy': round(m('accuracy'), 5),
        'weighted_f1': round(m('f1'), 5),
        'macro_f1': round(macro_f1(predictions), 5),
    }
    predictions.unpersist()

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    spark.stop()


if __name__ == '__main__':
    main()

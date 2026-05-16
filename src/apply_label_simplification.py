"""
Map each video's multi-label list to its dominant top-level vertical.

Usage:
    python src/apply_label_simplification.py \
        <input_parquet_dir> <output_parquet_dir> <vocabulary.csv>

Strategy:
    For each video, count the Vertical1 of each of its labels.
    Pick the vertical with the most votes. Drop videos where the
    dominant vertical is "(Unknown)". Encode verticals as 0-23.
"""
import sys
import time
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, explode, broadcast, count, desc, row_number
)
from pyspark.sql.window import Window
from pyspark.sql.types import IntegerType, StringType, StructType, StructField


def main(input_dir, output_dir, vocab_path):
    # --- 1. Load vocabulary in the driver ---
    vocab_df = pd.read_csv(vocab_path)
    vocab_df['Vertical1'] = vocab_df['Vertical1'].fillna('(Unknown)')

    # Encode real verticals (exclude (Unknown)) as integers 0..N-1
    real_verticals = sorted(
        v for v in vocab_df['Vertical1'].unique() if v != '(Unknown)'
    )
    vertical_to_idx = {v: i for i, v in enumerate(real_verticals)}

    print(f"\nReal verticals: {len(real_verticals)}")
    for i, v in enumerate(real_verticals):
        print(f"  {i:2d}  {v}")

    # Build vocab records: (label_idx, vertical_idx). Mark (Unknown) as -1.
    vocab_records = [
        (int(row['Index']), vertical_to_idx.get(row['Vertical1'], -1))
        for _, row in vocab_df.iterrows()
    ]

    # --- 2. Spark setup ---
    spark = (SparkSession.builder
             .appName('label_simplification')
             .master('local[8]')
             .config('spark.driver.memory', '8g')
             .config('spark.sql.shuffle.partitions', '64')
             .getOrCreate())
    spark.sparkContext.setLogLevel('ERROR')

    vocab_schema = StructType([
        StructField('label_idx',    IntegerType()),
        StructField('vertical_idx', IntegerType()),
    ])
    vocab_sdf = spark.createDataFrame(vocab_records, schema=vocab_schema)
    print(f"Vocab Spark DF: {vocab_sdf.count()} rows")

    # --- 3. Read input ---
    print(f"\nReading input Parquet from {input_dir} ...")
    df = spark.read.parquet(input_dir)
    initial_count = df.count()
    print(f"Input videos: {initial_count:,}")

    # --- 4. Explode labels (lightweight - id only, no features) ---
    exploded = df.select(col('id'), explode(col('labels')).alias('label_idx'))

    # Join exploded labels with vocab to get vertical_idx for each (video, label)
    joined = exploded.join(broadcast(vocab_sdf), on='label_idx', how='inner')

    # Drop labels whose vertical is (Unknown)
    joined_clean = joined.filter(col('vertical_idx') != -1)

    # --- 5. Per video, count vertical votes; pick dominant vertical ---
    vote_counts = (joined_clean
        .groupBy('id', 'vertical_idx')
        .agg(count('*').alias('votes')))

    # Window: highest votes wins. Tie-break: lower vertical_idx (deterministic)
    w = Window.partitionBy('id').orderBy(desc('votes'), col('vertical_idx').asc())
    top_vertical = (vote_counts
        .withColumn('rank', row_number().over(w))
        .filter(col('rank') == 1)
        .select('id', col('vertical_idx').alias('vertical_label')))

    # --- 6. Join back to original (small-large join, top_vertical is small) ---
    final_df = (df
        .join(broadcast(top_vertical), on='id', how='inner')
        .select('id', 'mean_rgb', 'mean_audio', 'vertical_label'))

    # --- 7. Write ---
    print(f"\nWriting final Parquet to {output_dir} ...")
    start = time.time()
    final_df.write.mode('overwrite').parquet(output_dir)
    elapsed = time.time() - start
    print(f"Write took {elapsed:.1f}s")

    # --- 8. Verify ---
    out_df = spark.read.parquet(output_dir)
    final_count = out_df.count()
    print(f"\nOutput videos:  {final_count:,}")
    print(f"Dropped:        {initial_count - final_count:,} "
          f"(videos with all-Unknown labels)")

    print("\n=== Vertical distribution ===")
    out_df.groupBy('vertical_label').count().orderBy(desc('count')).show(30)

    spark.stop()
    print('LABEL SIMPLIFICATION OK')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])

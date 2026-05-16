# YouTube-8M Multimedia Classification with Apache Spark

Big Data course project (ICTS 6339) — Faculty of Information Technology,
The Islamic University of Gaza (IUG).
**Supervised by:** Dr. Rebhi S. Baraka.
**Author:** Mahmoud Ahmed Ayesh.

## Overview

End-to-end Apache Spark pipeline for parallel classification of YouTube-8M
video-level features. Compares **Logistic Regression** and **Random Forest**
across multiple parallel-worker configurations (1, 2, 4, 8 threads) and
analyzes the speedup and parallel-efficiency characteristics of each algorithm.

## Dataset

- **YouTube-8M video-level features** (Google Research) — public:
  <https://research.google.com/youtube8m/>
- The `shard=1,2` partition was used: ~1.9 million videos, each represented by
  a 1024-dimensional visual embedding and a 128-dimensional audio embedding
  pre-extracted from a deep CNN by Google.
- The 3,862 fine-grained labels were collapsed to **24 top-level vertical
  categories** using the official vocabulary:
  <https://research.google.com/youtube8m/csv/2/vocabulary.csv>

The dataset is not included in this repository; the pipeline below regenerates
the processed Parquet files from the public TFRecord source.

## Repository Layout
src/
convert_tfrecord_to_parquet.py   TFRecord -> Parquet conversion
apply_label_simplification.py    3862 labels -> 24 top-level verticals
train_and_evaluate.py            Single training/eval run (LR or RF)
run_experiments.py               Full speedup matrix (4 thread counts x 2 algos x 3 trials)
analyze_results.py               Aggregate JSONs into CSV tables + plot
scripts/
cluster.sh                       Spark Standalone helper (kept for reference)
results/
raw/                             24 per-trial JSON outputs
summary.csv                      Aggregated speedup + efficiency table
algorithm_comparison.csv         LR vs RF at 1-thread baseline
speedup_efficiency.png           Figure 1 in the paper
requirements.txt                   Python dependencies (pip freeze)

## Software Environment

- macOS / Linux
- Python 3.11
- Apache Spark 3.5.4
- OpenJDK 17
- Key libraries: PySpark, TensorFlow (for reading TFRecord), pandas, matplotlib, seaborn

## Reproducing the Experiments

1. Create a Python 3.11 environment and install dependencies:
pip install -r requirements.txt
2. Install Apache Spark 3.5.4 and ensure `JAVA_HOME` points to OpenJDK 17.
3. Download the YouTube-8M `shard=1,2` video-level TFRecord files (~9 GB) to
   `data/raw/half-train/`. Refer to the official download instructions on the
   dataset homepage.
4. Convert TFRecord to Parquet:
python src/convert_tfrecord_to_parquet.py
5. Apply label simplification (3,862 → 24 verticals):
python src/apply_label_simplification.py
6. Run the full experiment matrix (24 trials, ~22 minutes):
python src/run_experiments.py
7. Aggregate and plot:
python src/analyze_results.py

## Results

After running `analyze_results.py`, key outputs in `results/`:

- **`summary.csv`** — per (algorithm, thread-count) median training time,
  speedup (T₁/Tₙ), and parallel efficiency.
- **`algorithm_comparison.csv`** — LR vs RF at the 1-thread baseline:
  training time, accuracy, weighted F1, macro F1.
- **`speedup_efficiency.png`** — speedup and parallel-efficiency curves
  for both algorithms.

Headline numbers (10% sample, ~191K records, 1152-d features, 24 classes):

| Algorithm | 1-thread time | 8-thread time | Max speedup | Accuracy | Macro F1 |
|---|---|---|---|---|---|
| Logistic Regression | 27.83 s | 7.98 s | 3.49× | 0.784 | 0.457 |
| Random Forest       | 21.21 s | 8.68 s | 2.44× | 0.490 | 0.085 |

See the accompanying paper for full analysis.

## License

Academic project. Use, adaptation, and citation welcome.

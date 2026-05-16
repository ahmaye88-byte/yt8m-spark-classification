"""
Convert YouTube-8M video-level TFRecord shards to Parquet.

Usage:
    python src/convert_tfrecord_to_parquet.py <input_dir> <output_dir>

Reads every *.tfrecord file in <input_dir>, parses the YT-8M video-level
schema (id, labels, mean_rgb[1024], mean_audio[128]), and writes one
Parquet file per shard to <output_dir>.

Output schema:
    id          : string
    labels      : list<int32>                       (multi-label)
    mean_rgb    : fixed_size_list<float32, 1024>
    mean_audio  : fixed_size_list<float32, 128>
"""
import os
import sys
import time
from pathlib import Path

# Quiet TF info logs - must come before importing tf
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


FEATURE_DESCRIPTION = {
    'id':         tf.io.FixedLenFeature([], tf.string),
    'labels':     tf.io.VarLenFeature(tf.int64),
    'mean_rgb':   tf.io.FixedLenFeature([1024], tf.float32),
    'mean_audio': tf.io.FixedLenFeature([128],  tf.float32),
}


def convert_shard(tfrecord_path, parquet_path):
    ids, labels_list, rgb_arrays, audio_arrays = [], [], [], []

    for serialized in tf.data.TFRecordDataset(str(tfrecord_path)):
        parsed = tf.io.parse_single_example(serialized, FEATURE_DESCRIPTION)
        ids.append(parsed['id'].numpy().decode('utf-8'))
        labels_list.append(
            tf.sparse.to_dense(parsed['labels']).numpy().astype(np.int32).tolist()
        )
        rgb_arrays.append(parsed['mean_rgb'].numpy())
        audio_arrays.append(parsed['mean_audio'].numpy())

    if not ids:
        return 0

    rgb_matrix = np.stack(rgb_arrays).astype(np.float32)
    audio_matrix = np.stack(audio_arrays).astype(np.float32)

    table = pa.table({
        'id':         pa.array(ids, type=pa.string()),
        'labels':     pa.array(labels_list, type=pa.list_(pa.int32())),
        'mean_rgb':   pa.FixedSizeListArray.from_arrays(
                          pa.array(rgb_matrix.flatten(), type=pa.float32()),
                          1024),
        'mean_audio': pa.FixedSizeListArray.from_arrays(
                          pa.array(audio_matrix.flatten(), type=pa.float32()),
                          128),
    })

    pq.write_table(table, str(parquet_path), compression='snappy')
    return len(ids)


def main(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(input_dir.glob('*.tfrecord'))
    if not shards:
        print(f"ERROR: no .tfrecord files in {input_dir}")
        sys.exit(1)

    print(f"Input  : {input_dir}")
    print(f"Output : {output_dir}")
    print(f"Shards : {len(shards)}")
    print()

    total = 0
    start = time.time()
    for shard in tqdm(shards, desc="Converting"):
        out_path = output_dir / (shard.stem + '.parquet')
        n = convert_shard(shard, out_path)
        total += n

    elapsed = time.time() - start
    print()
    print(f"Done. {total:,} records in {elapsed:.1f}s ({total / elapsed:.0f} rec/s)")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])

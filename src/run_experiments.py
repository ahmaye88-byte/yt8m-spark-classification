"""Run speedup matrix in local[N] mode: 4 thread counts x 2 algos x 3 trials = 24 runs."""
import time, subprocess
from pathlib import Path

THREAD_COUNTS = [1, 2, 4, 8]
ALGORITHMS    = ['lr', 'rf']
TRIALS        = 3
RESULTS_DIR   = Path('results/raw')
TRAIN_PY      = 'src/train_and_evaluate.py'


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    overall = time.time()
    for n in THREAD_COUNTS:
        for algo in ALGORITHMS:
            for trial in range(1, TRIALS + 1):
                output = RESULTS_DIR / f'{algo}_w{n}_t{trial}.json'
                if output.exists():
                    print(f"[SKIP] {output}"); continue
                print(f"\n[RUN] {algo} | {n}t | trial {trial}")
                subprocess.run(['python', TRAIN_PY, algo, str(n), str(output)])
                time.sleep(3)
    print(f"\nDone in {(time.time()-overall)/60:.1f} min")


if __name__ == '__main__':
    main()

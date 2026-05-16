#!/bin/bash
# Manage local Spark Standalone cluster: master + N workers, each in own JVM.
# Usage: ./scripts/cluster.sh {start <N>|stop|status}

set -e

ACTION=$1
NUM_WORKERS=${2:-8}

if [ -z "$SPARK_HOME" ]; then
    echo "ERROR: SPARK_HOME not set. Activate the yt8m conda env first."
    exit 1
fi

PROJECT_DIR=$(cd "$(dirname "$0")/.." && pwd)
export SPARK_LOG_DIR=$PROJECT_DIR/logs/spark
export SPARK_PID_DIR=$PROJECT_DIR/logs/spark
export SPARK_MASTER_HOST=127.0.0.1
export SPARK_WORKER_CORES=1
export SPARK_WORKER_MEMORY=1500M

mkdir -p $SPARK_LOG_DIR

case $ACTION in
    start)
        export SPARK_WORKER_INSTANCES=$NUM_WORKERS
        echo "Starting master + $NUM_WORKERS workers..."
        $SPARK_HOME/sbin/start-master.sh > /dev/null
        sleep 3
        $SPARK_HOME/sbin/start-worker.sh spark://127.0.0.1:7077 > /dev/null
        sleep 5
        echo "Master UI: http://127.0.0.1:8080"
        echo "Workers running:"
        ps aux | grep 'org.apache.spark.deploy.worker.Worker' | grep -v grep | wc -l
        ;;
    stop)
        echo "Stopping cluster..."
        $SPARK_HOME/sbin/stop-all.sh > /dev/null 2>&1 || true
        pkill -f 'org.apache.spark.deploy.worker.Worker' 2>/dev/null || true
        pkill -f 'org.apache.spark.deploy.master.Master' 2>/dev/null || true
        sleep 2
        echo "Stopped."
        ;;
    status)
        echo "Master:  $(ps aux | grep 'org.apache.spark.deploy.master.Master' | grep -v grep | wc -l | tr -d ' ') process(es)"
        echo "Workers: $(ps aux | grep 'org.apache.spark.deploy.worker.Worker' | grep -v grep | wc -l | tr -d ' ') process(es)"
        ;;
    *)
        echo "Usage: $0 {start <N>|stop|status}"
        exit 1
        ;;
esac

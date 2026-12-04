exec > /var/log/cs230.log 2>&1
set -x
shutdown -h +1800

upload_logs() {
  aws s3 sync /opt/run/logs "s3://$BUCKET/logs/$GROUP" --quiet
  aws s3 cp /var/log/cs230.log "s3://$BUCKET/logs/$GROUP/boot.log" --quiet
}

fail() {
  echo "SETUP FAILED: $1"
  upload_logs
  echo "$1" | aws s3 cp - "s3://$BUCKET/logs/$GROUP/FAILED"
  shutdown -h now
  exit 1
}

export DEBIAN_FRONTEND=noninteractive
apt-get update -q || fail "apt-get update"
apt-get install -y -q python3.12-venv unzip curl || fail "apt-get install"
curl -sS https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscli.zip || fail "download aws cli"
unzip -q /tmp/awscli.zip -d /tmp || fail "unzip aws cli"
/tmp/aws/install || fail "install aws cli"

mkdir -p /opt/run/logs /opt/run/results
cd /opt/run
aws s3 cp "s3://$BUCKET/code/code.tgz" code.tgz || fail "download code"
tar xzf code.tgz || fail "unpack code"
aws s3 cp "s3://$BUCKET/code/requirements.txt" requirements.txt || fail "download requirements"
python3 -m venv /opt/env || fail "make venv"
/opt/env/bin/pip install -q --upgrade pip || fail "upgrade pip"
/opt/env/bin/pip install -q -r requirements.txt || fail "pip install"
/opt/env/bin/python -c "import tensorflow as tf, pyspiel; print('versions', tf.__version__, pyspiel.__file__)" || fail "import check"
upload_logs

(while true; do sleep 300; upload_logs; done) &

run_one() {
  name=$1
  shift
  echo "$(date -u +%FT%TZ) start $name" >> /opt/run/logs/queue.log
  TF_NUM_INTRAOP_THREADS=$THREADS TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=$THREADS \
    /opt/env/bin/python -u "$@" > "/opt/run/logs/$name.log" 2>&1
  code=$?
  echo "$(date -u +%FT%TZ) end $name exit $code" >> /opt/run/logs/queue.log
  aws s3 sync /opt/run/results "s3://$BUCKET/results" --quiet
  aws s3 sync /opt/run/logs "s3://$BUCKET/logs/$GROUP" --quiet
}
export -f run_one
export BUCKET GROUP THREADS

xargs -P "$PARALLEL" -L 1 bash -c 'run_one "$@"' _ < /opt/run/runs.txt

aws s3 sync /opt/run/results "s3://$BUCKET/results"
upload_logs
echo finished | aws s3 cp - "s3://$BUCKET/logs/$GROUP/FINISHED"
shutdown -h now

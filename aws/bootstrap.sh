# Runs once as root on a fresh GPU instance (EC2 user data): installs the pinned software, runs one
# benchmark plan, copies everything to S3 and powers off. The instance is launched with
# "shutdown behaviour = terminate", so powering off ends the billing.
# launch.sh writes the settings above this block: RUN GPU PLAN CODE BUCKET REGION MAX_MINUTES
# No credentials are stored anywhere: S3 access comes from the instance profile, models download anonymously.
set -u
LOG=/var/log/gpubench.log
exec >>"$LOG" 2>&1
shutdown -h +"$MAX_MINUTES"     # hard stop whatever happens below
export HOME=/root AWS_DEFAULT_REGION=$REGION PYTHONUNBUFFERED=1 DEBIAN_FRONTEND=noninteractive
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
S3=s3://$BUCKET/gpu-bench
NAME=$RUN-$GPU
WORK=/opt/gpubench
mkdir -p $WORK/out; cd $WORK

push() {
  sed -E 's/(^|[^0-9])[0-9]{12}([^0-9]|$)/\1<account>\2/g' "$LOG" | aws s3 cp - "$S3/logs/$NAME.log" --only-show-errors
  aws s3 sync $WORK/out "$S3/runs/$RUN/$GPU" --only-show-errors --exclude "*/server.log"
}
finish() {
  echo "== finish: $1 | $(date -u)"
  push
  echo "$1 $(date -u +%FT%TZ)" | aws s3 cp - "$S3/logs/$NAME.state" --only-show-errors
  shutdown -h now
  exit 0
}

TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
echo "== $NAME plan=$PLAN code=$CODE | $(date -u) | $(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-type)"
command -v aws >/dev/null || { snap install aws-cli --classic || { apt-get -o DPkg::Lock::Timeout=600 update -qq; apt-get -o DPkg::Lock::Timeout=600 install -y -qq awscli; }; }
echo "STARTED $(date -u +%FT%TZ)" | aws s3 cp - "$S3/logs/$NAME.state" --only-show-errors
( while sleep 120; do push; done ) &

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || finish "FAILED no GPU driver"
nvidia-smi -pm 1 >/dev/null

# Model files go to the instance's local NVMe disk when the image has mounted it.
if mountpoint -q /opt/dlami/nvme; then export HF_HOME=/opt/dlami/nvme/hf; else export HF_HOME=$WORK/hf; fi
mkdir -p "$HF_HOME"; df -h "$HF_HOME" | tail -1

curl -LsSf https://astral.sh/uv/0.12.5/install.sh | sh || finish "FAILED uv install"
export PATH=/root/.local/bin:$PATH
uv venv -q --python 3.12 --seed $WORK/venv || finish "FAILED venv"
uv pip install -q --python $WORK/venv/bin/python --torch-backend=auto \
  vllm==0.34.0 transformers==5.22.2 accelerate==1.16.0 pyyaml || finish "FAILED package install"
$WORK/venv/bin/vllm download-kernels || echo "warning: download-kernels failed, vLLM will compile at start-up"
uv pip freeze --python $WORK/venv/bin/python > $WORK/out/pip_freeze.txt
$WORK/venv/bin/python -c "import torch, vllm, transformers; assert torch.cuda.is_available(); print('check ok:', torch.__version__, vllm.__version__, transformers.__version__, torch.cuda.get_device_name(0))" || finish "FAILED environment check"

aws s3 cp "$S3/code/$CODE.tar.gz" code.tar.gz --only-show-errors || finish "FAILED code download"
mkdir -p src && tar xzf code.tar.gz -C src || finish "FAILED code unpack"
# A relaunch with the same RUN continues after the stages an earlier instance finished.
aws s3 sync "$S3/runs/$RUN/$GPU" $WORK/out --only-show-errors

cd src
$WORK/venv/bin/python -m gpubench.runner --plan "configs/plan_$PLAN.yaml" --gpu "$GPU" --out $WORK/out || finish "FAILED runner"
finish "COMPLETED"

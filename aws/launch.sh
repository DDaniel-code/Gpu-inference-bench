#!/bin/bash
# Run the benchmark on EC2. Needs a configured AWS CLI.
#
#   launch.sh upload                        pack the committed code (git HEAD) and copy it to the bucket
#   launch.sh run <l4|a10g|l40s> <plan>     start one instance that runs configs/plan_<plan>.yaml and powers off
#   launch.sh status                        instances, run states, last log lines
#   launch.sh fetch <plan-run> <dir>        copy results of a run (e.g. full-20261203) from S3 into <dir>/<gpu>/
#   launch.sh stop                          terminate every instance started by this script
#
# Settings (environment or aws/local.env, which is not committed):
#   GPUBENCH_BUCKET    private S3 bucket for code, logs and results (required)
#   GPUBENCH_PROFILE   instance profile that may read and write that bucket and nothing else (required)
#   GPUBENCH_QUOTA_VCPUS optional: the account's on-demand G/VT vCPU quota; refuse to launch when the
#                      live GPU instances of all projects leave fewer than 4 vCPUs of it
#   RUN                name of the run in S3 (default <plan>-<UTC date>); reuse it to resume
#   MAX_VCPUS          refuse to launch above this many benchmark vCPUs (default 12)
#   MAX_MINUTES        hard time limit after which the instance powers itself off (defaults below)
#   DRY_RUN=1          run every check and ask EC2 to validate the launch request without starting anything
#
# Every instance terminates itself when the plan ends, when a step fails, and after MAX_MINUTES.
# No key pair and no inbound port is used: results come back through S3 only.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$HERE")
[ -f "$HERE/local.env" ] && source "$HERE/local.env"
REGION=${REGION:-us-east-1}
export AWS_DEFAULT_REGION=$REGION AWS_PAGER=""
BUCKET=${GPUBENCH_BUCKET:?set GPUBENCH_BUCKET (see README.md, Reproduce)}
PROFILE=${GPUBENCH_PROFILE:?set GPUBENCH_PROFILE (see README.md, Reproduce)}
S3=s3://$BUCKET/gpu-bench
MAX_VCPUS=${MAX_VCPUS:-12}
AMI_NAME=${AMI_NAME:-Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) 20261120}
# In a dry run a failed guard is reported and the remaining checks still run.
refuse() { echo "refusing to launch: $1" >&2; [ -n "${DRY_RUN:-}" ] || exit 1; }
LIVE="Name=tag:Project,Values=gpu-bench Name=instance-state-name,Values=pending,running,stopping,stopped"

case "${1:-}" in
upload)
  cd "$ROOT"
  [ -z "$(git status --porcelain -- gpubench configs data aws)" ] || { echo "commit your changes first: the instance runs git HEAD" >&2; exit 1; }
  CODE=$(git rev-parse --short=12 HEAD)
  TMP=$(mktemp -d)
  git archive --format=tar HEAD gpubench configs data > "$TMP/code.tar"
  git rev-parse HEAD > "$TMP/VERSION"; tar -rf "$TMP/code.tar" -C "$TMP" VERSION; gzip "$TMP/code.tar"
  aws s3 cp "$TMP/code.tar.gz" "$S3/code/$CODE.tar.gz" --only-show-errors
  rm -rf "$TMP"; echo "uploaded code $CODE"
  ;;
run)
  GPU=${2:?gpu: l4, a10g or l40s}; PLAN=${3:?plan name, e.g. smoke or full}
  case "$GPU" in
    l4)   TYPE=g6.xlarge;  DEFAULT_MIN=360 ;;
    a10g) TYPE=g5.xlarge;  DEFAULT_MIN=270 ;;
    l40s) TYPE=g6e.xlarge; DEFAULT_MIN=210 ;;
    *) echo "unknown gpu $GPU" >&2; exit 1 ;;
  esac
  [ "$PLAN" = smoke ] && DEFAULT_MIN=75
  MAX_MINUTES=${MAX_MINUTES:-$DEFAULT_MIN}
  RUN=${RUN:-$PLAN-$(date -u +%Y%m%d)}
  [[ $RUN =~ ^[A-Za-z0-9_.-]+$ && $PLAN =~ ^[a-z0-9_]+$ && $MAX_MINUTES =~ ^[0-9]+$ ]] || { echo "bad RUN, PLAN or MAX_MINUTES" >&2; exit 1; }
  [ -f "$ROOT/configs/plan_$PLAN.yaml" ] || { echo "no configs/plan_$PLAN.yaml" >&2; exit 1; }
  # Room in the account's on-demand G/VT vCPU quota, counting the instances of every project. An instance
  # that is still shutting down counts too: EC2 holds its vCPUs until it is gone.
  if [ -n "${GPUBENCH_QUOTA_VCPUS:-}" ]; then
    USED=$(aws ec2 describe-instances --filters "Name=instance-type,Values=g*,vt*" Name=instance-state-name,Values=pending,running,stopping,shutting-down \
           --query 'Reservations[].Instances[].[CpuOptions.CoreCount,CpuOptions.ThreadsPerCore]' --output text | awk '{s+=$1*$2} END{print s+0}')
    [ $((USED + 4)) -le "$GPUBENCH_QUOTA_VCPUS" ] || refuse "$USED of $GPUBENCH_QUOTA_VCPUS G/VT vCPUs in the account are in use"
  fi
  N=$(aws ec2 describe-instances --filters $LIVE --query 'length(Reservations[].Instances[])' --output text)
  [ $((N * 4 + 4)) -le "$MAX_VCPUS" ] || refuse "$N benchmark instance(s) already live, limit is $MAX_VCPUS vCPUs"
  CODE=$(git -C "$ROOT" rev-parse --short=12 HEAD)
  aws s3 ls "$S3/code/$CODE.tar.gz" >/dev/null || { echo "code $CODE is not in the bucket, run: launch.sh upload" >&2; exit 1; }
  AMI=$(aws ec2 describe-images --owners amazon --filters "Name=name,Values=$AMI_NAME" "Name=state,Values=available" \
        --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
  [ "$AMI" != None ] || { echo "AMI not found: $AMI_NAME" >&2; exit 1; }
  ROOTDEV=$(aws ec2 describe-images --image-ids "$AMI" --query 'Images[0].RootDeviceName' --output text)
  UD=$(mktemp)
  { echo '#!/bin/bash'
    echo "RUN=$RUN GPU=$GPU PLAN=$PLAN CODE=$CODE BUCKET=$BUCKET REGION=$REGION MAX_MINUTES=$MAX_MINUTES"
    cat "$HERE/bootstrap.sh"; } > "$UD"
  # Not every availability zone offers every GPU type or has capacity: try the default subnets one by one.
  ZONES=$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
          --filters "Name=instance-type,Values=$TYPE" --query 'InstanceTypeOfferings[].Location' --output text)
  OK=""
  for Z in $ZONES; do
    SUBNET=$(aws ec2 describe-subnets --filters "Name=availability-zone,Values=$Z" "Name=default-for-az,Values=true" \
             --query 'Subnets[0].SubnetId' --output text)
    [ "$SUBNET" != None ] || continue
    if aws ec2 run-instances ${DRY_RUN:+--dry-run} --image-id "$AMI" --instance-type "$TYPE" --count 1 --subnet-id "$SUBNET" \
        --iam-instance-profile "Name=$PROFILE" --instance-initiated-shutdown-behavior terminate \
        --metadata-options "HttpTokens=required,HttpEndpoint=enabled" \
        --block-device-mappings "[{\"DeviceName\":\"$ROOTDEV\",\"Ebs\":{\"VolumeSize\":150,\"VolumeType\":\"gp3\",\"Iops\":6000,\"Throughput\":500,\"DeleteOnTermination\":true}}]" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=gpu-bench},{Key=Name,Value=gpu-bench-$RUN-$GPU}]" "ResourceType=volume,Tags=[{Key=Project,Value=gpu-bench}]" \
        --user-data "file://$UD" --query 'Instances[0].[InstanceId,InstanceType,Placement.AvailabilityZone,ImageId]' --output text; then
      OK=1; break
    fi
    echo "launch in $Z failed, trying the next zone" >&2
  done
  rm -f "$UD"
  [ -n "$OK" ] || { echo "could not launch $TYPE in any zone" >&2; exit 1; }
  echo "run $RUN / $GPU: plan $PLAN, code $CODE, hard limit $MAX_MINUTES min"
  ;;
status)
  aws ec2 describe-instances --filters Name=tag:Project,Values=gpu-bench \
    --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,InstanceId,InstanceType,State.Name,LaunchTime]' --output text
  for s in $(aws s3 ls "$S3/logs/" | awk '$4 ~ /\.state$/ {print $4}'); do
    r=${s%.state}; echo "--- $r: $(aws s3 cp "$S3/logs/$s" -)"
    aws s3 cp "$S3/logs/$r.log" - 2>/dev/null | tail -n "${LINES_SHOWN:-4}"
  done
  ;;
fetch)
  RUN=${2:?run name}; DEST=${3:?target dir}
  aws s3 sync "$S3/runs/$RUN/" "$DEST/" --only-show-errors
  mkdir -p "$DEST/_logs"; aws s3 sync "$S3/logs/" "$DEST/_logs/" --exclude "*" --include "$RUN-*" --only-show-errors
  ls "$DEST"
  ;;
stop)
  IDS=$(aws ec2 describe-instances --filters $LIVE --query 'Reservations[].Instances[].InstanceId' --output text)
  [ -n "$IDS" ] && aws ec2 terminate-instances --instance-ids $IDS --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text || echo "nothing running"
  ;;
*) sed -n 2,20p "$0" ;;
esac

#!/bin/bash
cd "$(dirname "$0")/.."
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/expat/lib
REGION=us-east-2
ROLE=cs230-runner
TYPE="${TYPE:-c7a.4xlarge}"
PARALLEL="${PARALLEL:-4}"
THREADS="${THREADS:-4}"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text) || exit 1
BUCKET="cs230-runs-$ACCOUNT"

case "$1" in
  setup)
    if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
      aws s3api create-bucket --bucket "$BUCKET" --region $REGION \
        --create-bucket-configuration LocationConstraint=$REGION || exit 1
    fi
    aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
      BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
    if ! aws iam get-role --role-name $ROLE >/dev/null 2>&1; then
      aws iam create-role --role-name $ROLE --assume-role-policy-document \
        '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null || exit 1
      aws iam put-role-policy --role-name $ROLE --policy-name s3-runs --policy-document \
        "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:PutObject\",\"s3:ListBucket\"],\"Resource\":[\"arn:aws:s3:::$BUCKET\",\"arn:aws:s3:::$BUCKET/*\"]}]}" || exit 1
      aws iam create-instance-profile --instance-profile-name $ROLE >/dev/null || exit 1
      aws iam add-role-to-instance-profile --instance-profile-name $ROLE --role-name $ROLE || exit 1
    fi
    echo "bucket $BUCKET and role $ROLE ready"
    ;;
  upload)
    aws s3 cp "$2" "s3://$BUCKET/code/code.tgz" || exit 1
    aws s3 cp aws/requirements.txt "s3://$BUCKET/code/requirements.txt" || exit 1
    ;;
  prices)
    aws ec2 describe-spot-price-history --region $REGION --product-descriptions "Linux/UNIX" \
      --instance-types c7a.4xlarge c6a.4xlarge m7a.4xlarge c7i.4xlarge c6i.4xlarge \
      --start-time "$(date -u +%Y-%m-%dT%H:%M:%S)" \
      --query 'SpotPriceHistory[].[InstanceType,AvailabilityZone,SpotPrice]' --output text | sort
    ;;
  start)
    GROUP=$2
    if [ ! -f "aws/runs/$GROUP.txt" ]; then
      echo "no run list aws/runs/$GROUP.txt"
      exit 1
    fi
    AMI=$(aws ssm get-parameter --region $REGION \
      --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
      --query Parameter.Value --output text) || exit 1
    USERDATA=$(mktemp)
    {
      echo '#!/bin/bash'
      echo "BUCKET=$BUCKET"
      echo "GROUP=$GROUP"
      echo "PARALLEL=$PARALLEL"
      echo "THREADS=$THREADS"
      echo "mkdir -p /opt/run"
      echo "cat > /opt/run/runs.txt <<'RUNS'"
      cat "aws/runs/$GROUP.txt"
      echo "RUNS"
      cat aws/node.sh
    } > "$USERDATA"
    aws ec2 run-instances --region $REGION --image-id "$AMI" --instance-type "$TYPE" --count 1 \
      --iam-instance-profile Name=$ROLE \
      --instance-initiated-shutdown-behavior terminate \
      --instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}' \
      --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3,DeleteOnTermination=true}' \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=cs230-$GROUP},{Key=project,Value=cs230}]" \
      --user-data "file://$USERDATA" \
      --query 'Instances[0].[InstanceId,InstanceType,Placement.AvailabilityZone]' --output text
    rm -f "$USERDATA"
    ;;
  start-ondemand)
    GROUP=$2
    if [ ! -f "aws/runs/$GROUP.txt" ]; then
      echo "no run list aws/runs/$GROUP.txt"
      exit 1
    fi
    AMI=$(aws ssm get-parameter --region $REGION \
      --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
      --query Parameter.Value --output text) || exit 1
    USERDATA=$(mktemp)
    {
      echo '#!/bin/bash'
      echo "BUCKET=$BUCKET"
      echo "GROUP=$GROUP"
      echo "PARALLEL=$PARALLEL"
      echo "THREADS=$THREADS"
      echo "mkdir -p /opt/run"
      echo "cat > /opt/run/runs.txt <<'RUNS'"
      cat "aws/runs/$GROUP.txt"
      echo "RUNS"
      cat aws/node.sh
    } > "$USERDATA"
    aws ec2 run-instances --region $REGION --image-id "$AMI" --instance-type "$TYPE" --count 1 \
      --iam-instance-profile Name=$ROLE \
      --instance-initiated-shutdown-behavior terminate \
      --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=60,VolumeType=gp3,DeleteOnTermination=true}' \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=cs230-$GROUP},{Key=project,Value=cs230}]" \
      --user-data "file://$USERDATA" \
      --query 'Instances[0].[InstanceId,InstanceType,Placement.AvailabilityZone]' --output text
    rm -f "$USERDATA"
    ;;
  status)
    aws ec2 describe-instances --region $REGION \
      --filters Name=tag:project,Values=cs230 Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped \
      --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,InstanceId,InstanceType,State.Name,LaunchTime]' \
      --output text | sort
    ;;
  logs)
    mkdir -p logs/aws
    aws s3 sync "s3://$BUCKET/logs" logs/aws --quiet
    echo "logs downloaded to logs/aws/ (one folder per machine, one .log file per run)"
    ;;
  progress)
    mkdir -p logs/aws
    aws s3 sync "s3://$BUCKET/logs" logs/aws --quiet
    echo "Machines:"
    aws ec2 describe-instances --region $REGION \
      --filters Name=tag:project,Values=cs230 Name=instance-state-name,Values=pending,running,shutting-down \
      --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,InstanceType,State.Name,LaunchTime]' \
      --output text | sort
    python3 aws/progress.py logs/aws
    ;;
  pull)
    mkdir -p results/from_aws
    aws s3 sync "s3://$BUCKET/results" results/from_aws --quiet
    rsync -a --ignore-existing results/from_aws/ results/
    ;;
  stop)
    IDS=$(aws ec2 describe-instances --region $REGION \
      --filters Name=tag:project,Values=cs230 Name=instance-state-name,Values=pending,running \
      --query 'Reservations[].Instances[].InstanceId' --output text)
    if [ -n "$IDS" ]; then
      aws ec2 terminate-instances --region $REGION --instance-ids $IDS --query 'TerminatingInstances[].InstanceId' --output text
    fi
    ;;
  *)
    echo "usage: aws/launch.sh progress | status | logs | pull | stop | setup | upload <code.tgz> | prices | start <group> | start-ondemand <group>"
    ;;
esac

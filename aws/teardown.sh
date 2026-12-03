#!/usr/bin/env bash
# Delete every AWS resource created by aws/deploy.sh (run after grading to guarantee $0 cost).
# The S3 bucket is emptied (all object versions) and deleted – download anything you need first.
set -euo pipefail
REGION="${AWS_REGION:-us-east-1}"
APP="supportpilot"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="${APP}-artifacts-${ACCOUNT_ID}"

read -r -p "This permanently deletes the Lambda function, ECR images, IAM role and s3://${BUCKET}. Type 'yes': " ok
[ "$ok" = "yes" ] || exit 1

aws lambda delete-function-url-config --function-name "${APP}-intent" --region "$REGION" 2>/dev/null || true
aws lambda delete-function --function-name "${APP}-intent" --region "$REGION" 2>/dev/null || true
aws ecr delete-repository --repository-name "${APP}-intent" --force --region "$REGION" 2>/dev/null || true
aws iam detach-role-policy --role-name "${APP}-lambda-role" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole 2>/dev/null || true
aws iam delete-role --role-name "${APP}-lambda-role" 2>/dev/null || true
aws s3 rm "s3://${BUCKET}" --recursive 2>/dev/null || true
python3 - "$BUCKET" <<'EOF' 2>/dev/null || true
import sys, boto3
b = boto3.resource("s3").Bucket(sys.argv[1]); b.object_versions.delete(); b.delete()
EOF
aws s3api delete-bucket --bucket "$BUCKET" --region "$REGION" 2>/dev/null || true
echo "Teardown complete."

#!/usr/bin/env bash
# Deploy SupportPilot to AWS (free-tier friendly):
#   1. S3 bucket  – versioned storage of data, model and evaluation artefacts
#   2. ECR repo   – container image of the intent classifier
#   3. Lambda     – serverless inference (container image, 3 GB RAM)
#   4. Function URL – public HTTPS endpoint used by the Streamlit app
#
# Prerequisites: AWS CLI v2 configured (`aws configure`), Docker running,
#                models/intent_classifier produced by `python -m supportpilot train`.
# Usage:         bash aws/deploy.sh            (re-run to update the model)
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
APP="supportpilot"
ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="${APP}-artifacts-${ACCOUNT_ID}"
REPO="${APP}-intent"
FUNC="${APP}-intent"
ROLE="${APP}-lambda-role"
IMAGE="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/${REPO}:latest"
VERSION="$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M)"

cd "$(dirname "$0")/.."
test -f models/intent_classifier/config.json || { echo "Train the model first: python -m supportpilot train"; exit 1; }

echo "==> 1/5 S3 artefact store: s3://${BUCKET}"
aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null || {
  if [ "$REGION" = "us-east-1" ]; then aws s3api create-bucket --bucket "$BUCKET" --region "$REGION";
  else aws s3api create-bucket --bucket "$BUCKET" --region "$REGION" --create-bucket-configuration LocationConstraint="$REGION"; fi
  aws s3api put-bucket-versioning --bucket "$BUCKET" --versioning-configuration Status=Enabled
  aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
}
aws s3 sync data/processed "s3://${BUCKET}/data/processed/" --region "$REGION"
aws s3 sync models/intent_classifier "s3://${BUCKET}/models/intent_classifier/${VERSION}/" --region "$REGION"
aws s3 sync reports/metrics "s3://${BUCKET}/reports/${VERSION}/metrics/" --region "$REGION"
aws s3 sync reports/figures "s3://${BUCKET}/reports/${VERSION}/figures/" --region "$REGION"

echo "==> 2/5 ECR repository + image"
aws ecr describe-repositories --repository-names "$REPO" --region "$REGION" >/dev/null 2>&1 || \
  aws ecr create-repository --repository-name "$REPO" --region "$REGION" >/dev/null
# keep only the 2 newest images (ECR storage is the only part that can cost money)
aws ecr put-lifecycle-policy --repository-name "$REPO" --region "$REGION" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":2},"action":{"type":"expire"}}]}' >/dev/null
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"
docker build --platform linux/amd64 --provenance=false -f aws/lambda/Dockerfile -t "$REPO" .
docker tag "$REPO" "$IMAGE"
docker push "$IMAGE"

echo "==> 3/5 IAM role"
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name "$ROLE" --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
  echo "   waiting for IAM role to propagate..."; sleep 15
fi
ROLE_ARN="$(aws iam get-role --role-name "$ROLE" --query Role.Arn --output text)"

echo "==> 4/5 Lambda function"
if aws lambda get-function --function-name "$FUNC" --region "$REGION" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name "$FUNC" --image-uri "$IMAGE" --region "$REGION" >/dev/null
  aws lambda wait function-updated --function-name "$FUNC" --region "$REGION"
  aws lambda update-function-configuration --function-name "$FUNC" --region "$REGION" \
    --environment "Variables={MODEL_VERSION=${VERSION}}" >/dev/null
else
  aws lambda create-function --function-name "$FUNC" --package-type Image --code ImageUri="$IMAGE" \
    --role "$ROLE_ARN" --memory-size 3008 --timeout 60 --region "$REGION" \
    --environment "Variables={MODEL_VERSION=${VERSION}}" >/dev/null
  aws lambda wait function-active --function-name "$FUNC" --region "$REGION"
fi

echo "==> 5/5 Public Function URL"
if ! aws lambda get-function-url-config --function-name "$FUNC" --region "$REGION" >/dev/null 2>&1; then
  aws lambda create-function-url-config --function-name "$FUNC" --auth-type NONE --region "$REGION" >/dev/null
  aws lambda add-permission --function-name "$FUNC" --region "$REGION" --statement-id public-url \
    --action lambda:InvokeFunctionUrl --principal "*" --function-url-auth-type NONE >/dev/null
  # Newer AWS accounts also require lambda:InvokeFunction for public function URLs
  aws lambda add-permission --function-name "$FUNC" --region "$REGION" --statement-id public-url-invoke \
    --action lambda:InvokeFunction --principal "*" --invoked-via-function-url >/dev/null 2>&1 || \
    echo "   (note: if the URL returns 403, add the InvokeFunction permission in the Lambda console > Configuration > Function URL)"
fi
URL="$(aws lambda get-function-url-config --function-name "$FUNC" --region "$REGION" --query FunctionUrl --output text)"

echo ""
echo "Deployed model version ${VERSION}"
echo "Endpoint: ${URL}"
echo "Test it:  curl -s -X POST '${URL}' -H 'Content-Type: application/json' -d '{\"text\":\"my card has not arrived\"}'"
echo "Use it in the app:  INTENT_SOURCE=lambda INTENT_API_URL='${URL}' python -m streamlit run app/streamlit_app.py"

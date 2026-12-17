data "aws_caller_identity" "current" {}
data "aws_partition" "current" {}
data "aws_region" "current" {}

locals {
  functions = toset(["ingest", "gate", "score", "finalize", "mark_failed"])
  partition = data.aws_partition.current.partition
  region    = data.aws_region.current.region
  account   = data.aws_caller_identity.current.account_id
}

resource "aws_s3_bucket" "runs" {
  bucket_prefix = "${var.name_prefix}-runs-"
  force_destroy = false
}

resource "aws_s3_bucket_versioning" "runs" {
  bucket = aws_s3_bucket.runs.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "runs" {
  bucket = aws_s3_bucket.runs.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "runs" {
  bucket                  = aws_s3_bucket.runs.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "runs" {
  bucket = aws_s3_bucket.runs.id

  rule {
    id     = "expire-runs"
    status = "Enabled"
    filter {
      prefix = "runs/"
    }
    expiration {
      days = 90
    }
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }
}

resource "aws_cloudwatch_log_group" "fn" {
  for_each          = local.functions
  name              = "/aws/lambda/${var.name_prefix}-${each.key}"
  retention_in_days = 14
}

resource "aws_lambda_function" "fn" {
  for_each         = local.functions
  function_name    = "${var.name_prefix}-${each.key}"
  role             = aws_iam_role.lambda.arn
  runtime          = "python3.12"
  architectures    = ["arm64"]
  handler          = "newsrel.aws_handlers.${each.key}"
  filename         = var.lambda_zip_path
  source_code_hash = filebase64sha256(var.lambda_zip_path)
  timeout          = each.key == "score" ? 900 : 300
  memory_size      = 512

  environment {
    variables = {
      RUNS_BUCKET  = aws_s3_bucket.runs.bucket
      MODEL_ALIAS  = var.model_alias
      NRE_LLM_MODE = "live"
      # The zip unpacks to /var/task with config/ and prompts/ beside the package; the default
      # (two levels above the module) would resolve to "/". Only /tmp is writable.
      NRE_ROOT        = "/var/task"
      NRE_LEDGER_PATH = "/tmp/ledger.jsonl"
    }
  }

  depends_on = [aws_cloudwatch_log_group.fn]
}

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "${var.name_prefix}-lambda"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

locals {
  inference_profile_arns = [
    for p in var.model_inference_profiles :
    "arn:${local.partition}:bedrock:${local.region}:${local.account}:inference-profile/${p}"
  ]
  foundation_model_arns = [
    for m in var.foundation_model_ids :
    "arn:${local.partition}:bedrock:*::foundation-model/${m}"
  ]
}

data "aws_iam_policy_document" "lambda" {
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = [for g in aws_cloudwatch_log_group.fn : "${g.arn}:*"]
  }

  statement {
    sid       = "RunsObjects"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${aws_s3_bucket.runs.arn}/runs/*"]
  }

  statement {
    sid       = "RunsList"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.runs.arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["runs/*"]
    }
  }

  statement {
    sid       = "Heartbeat"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"] # PutMetricData does not support resource-level scoping; the namespace is conditioned.
    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = ["NewsRelevance"]
    }
  }

  # Converse uses the InvokeModel action. Only the listed inference profiles and the
  # foundation models behind them, and the foundation-model grant is valid only when
  # the call arrives through one of those profiles.
  statement {
    sid       = "BedrockInferenceProfiles"
    actions   = ["bedrock:InvokeModel"]
    resources = local.inference_profile_arns
  }

  statement {
    sid       = "BedrockFoundationModelsViaProfiles"
    actions   = ["bedrock:InvokeModel"]
    resources = local.foundation_model_arns
    condition {
      test     = "ArnLike"
      variable = "bedrock:InferenceProfileArn"
      values   = local.inference_profile_arns
    }
  }
}

resource "aws_iam_role_policy" "lambda" {
  name   = "runtime"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda.json
}

# ---- Step Functions ----
data "aws_iam_policy_document" "sfn_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["states.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sfn" {
  name               = "${var.name_prefix}-sfn"
  assume_role_policy = data.aws_iam_policy_document.sfn_assume.json
}

data "aws_iam_policy_document" "sfn" {
  statement {
    actions   = ["lambda:InvokeFunction"]
    resources = [for f in aws_lambda_function.fn : f.arn]
  }
}

resource "aws_iam_role_policy" "sfn" {
  name   = "invoke-lambdas"
  role   = aws_iam_role.sfn.id
  policy = data.aws_iam_policy_document.sfn.json
}

# ---- Scheduler ----
data "aws_iam_policy_document" "scheduler_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "scheduler" {
  name               = "${var.name_prefix}-scheduler"
  assume_role_policy = data.aws_iam_policy_document.scheduler_assume.json
}

data "aws_iam_policy_document" "scheduler" {
  statement {
    actions   = ["states:StartExecution"]
    resources = [aws_sfn_state_machine.pipeline.arn]
  }
}

resource "aws_iam_role_policy" "scheduler" {
  name   = "start-execution"
  role   = aws_iam_role.scheduler.id
  policy = data.aws_iam_policy_document.scheduler.json
}

variable "name_prefix" {
  description = "Prefix for every resource name (for example news-relevance-dev)."
  type        = string
}

variable "lambda_zip_path" {
  description = "Path to the built Lambda deployment package."
  type        = string
}

variable "model_alias" {
  description = "Model alias the score Lambda uses (resolved by config/models.yaml)."
  type        = string
  default     = "haiku-4-5"
}

variable "model_inference_profiles" {
  description = "Bedrock inference profile ids the score Lambda may invoke. Nothing else is allowed."
  type        = list(string)
  default = [
    "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "us.anthropic.claude-sonnet-4-6",
  ]
}

variable "foundation_model_ids" {
  description = "Foundation model ids behind the inference profiles."
  type        = list(string)
  default = [
    "anthropic.claude-haiku-4-5-20251001-v1:0",
    "anthropic.claude-sonnet-4-6",
  ]
}

variable "alarm_email" {
  description = "Optional email address subscribed to the alarm topic."
  type        = string
  default     = null
  nullable    = true
}

variable "schedule_expression" {
  description = "EventBridge Scheduler expression for the daily run."
  type        = string
  default     = "cron(0 6 * * ? *)"
}

variable "schedule_enabled" {
  description = "Set false to create the schedule disabled."
  type        = bool
  default     = true
}

variable "name_prefix" {
  type = string
}

variable "create_provider" {
  description = "The GitHub OIDC provider is an account singleton. Set false if it already exists."
  type        = bool
  default     = true
}

variable "github_repo" {
  description = "owner/name allowed to assume the role."
  type        = string
  default     = "flxglt/news-relevance-evals"
}

variable "github_environment" {
  description = "GitHub environment name in the token subject."
  type        = string
  default     = "prod"
}

variable "function_arns" {
  description = "Lambda functions the deploy role may update."
  type        = list(string)
}

variable "artifacts_bucket_arn" {
  description = "Bucket that receives the zip under artifacts/."
  type        = string
}

variable "account_id" {
  description = "Target AWS account. No default on purpose: nothing account-specific is committed."
  type        = string
}

variable "terraform_role_arn" {
  description = "Role Terraform assumes in the target account. No default on purpose."
  type        = string
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "lambda_zip_path" {
  type    = string
  default = "../../../dist/lambda.zip"
}

variable "alarm_email" {
  type     = string
  default  = null
  nullable = true
}

variable "create_oidc_provider" {
  type    = bool
  default = true
}

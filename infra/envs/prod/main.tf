provider "aws" {
  region              = var.region
  allowed_account_ids = [var.account_id]

  assume_role {
    role_arn = var.terraform_role_arn
  }
}

module "pipeline" {
  source = "../../modules/pipeline"

  name_prefix     = "news-relevance-prod"
  lambda_zip_path = var.lambda_zip_path
  alarm_email     = var.alarm_email
}

module "github_oidc" {
  source = "../../modules/github_oidc"

  name_prefix          = "news-relevance-prod"
  create_provider      = var.create_oidc_provider
  function_arns        = module.pipeline.function_arns
  artifacts_bucket_arn = module.pipeline.runs_bucket_arn
}

output "github_deploy_role_arn" {
  value = module.github_oidc.role_arn
}

output "state_machine_arn" {
  value = module.pipeline.state_machine_arn
}

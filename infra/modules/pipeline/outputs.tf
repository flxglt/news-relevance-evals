output "runs_bucket" {
  value = aws_s3_bucket.runs.bucket
}

output "state_machine_arn" {
  value = aws_sfn_state_machine.pipeline.arn
}

output "function_names" {
  value = [for f in aws_lambda_function.fn : f.function_name]
}

output "function_arns" {
  value = [for f in aws_lambda_function.fn : f.arn]
}

output "alarm_topic_arn" {
  value = aws_sns_topic.alarms.arn
}

output "runs_bucket_arn" {
  value = aws_s3_bucket.runs.arn
}

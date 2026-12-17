resource "aws_sfn_state_machine" "pipeline" {
  name     = "${var.name_prefix}-pipeline"
  role_arn = aws_iam_role.sfn.arn
  type     = "STANDARD"

  definition = templatefile("${path.module}/state_machine.asl.json", {
    ingest_arn      = aws_lambda_function.fn["ingest"].arn
    gate_arn        = aws_lambda_function.fn["gate"].arn
    score_arn       = aws_lambda_function.fn["score"].arn
    finalize_arn    = aws_lambda_function.fn["finalize"].arn
    mark_failed_arn = aws_lambda_function.fn["mark_failed"].arn
  })
}

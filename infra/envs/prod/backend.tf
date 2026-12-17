# Partial configuration: supply bucket/key/region with -backend-config at init time.
# CI and `make tf-validate` use `init -backend=false`.
terraform {
  backend "s3" {}
}

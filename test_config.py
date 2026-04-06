#!/usr/bin/env python
import load_env
load_env.load_env()

from app.config import config

print(f"Bucket: {config.S3_BUCKET}")
print(f"Region: {config.AWS_REGION}")
print(f"AccessKey: {config.AWS_ACCESS_KEY_ID[:20] if config.AWS_ACCESS_KEY_ID else 'NOT SET'}")
print(f"Endpoint: {config.S3_ENDPOINT_URL or 'default AWS'}")

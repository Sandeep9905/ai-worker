#!/usr/bin/env python
import load_env
load_env.load_env()

import logging
logging.basicConfig(level=logging.INFO)

print("🧪 Testing S3 Client Initialization...")
from app.s3.client import S3Client
s3 = S3Client()
print(f"✅ S3 Client Ready")
print(f"   Bucket: {s3.bucket}")

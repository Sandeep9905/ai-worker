import boto3
import logging
from botocore.exceptions import ClientError
from botocore.config import Config as BotoConfig
from app.config import config

logger = logging.getLogger(__name__)

class S3Client:
    def __init__(self):
        try:
            # Initialize with explicit credentials and AWS Signature Version 4
            botocore_config = BotoConfig(
                signature_version='s3v4',
                retries={'max_attempts': 3, 'mode': 'standard'}
            )
            
            # Prepare boto3 client arguments
            client_kwargs = {
                "region_name": config.AWS_REGION,
                "aws_access_key_id": config.AWS_ACCESS_KEY_ID,
                "aws_secret_access_key": config.AWS_SECRET_ACCESS_KEY,
                "config": botocore_config
            }
            
            # Add endpoint URL if provided (for MinIO or custom S3)
            if config.S3_ENDPOINT_URL:
                client_kwargs["endpoint_url"] = config.S3_ENDPOINT_URL
                logger.info(f"🔧 Using custom S3 endpoint: {config.S3_ENDPOINT_URL}")
            
            self.client = boto3.client("s3", **client_kwargs)
            self.bucket = config.S3_BUCKET
            
            logger.info(f"✅ S3 client initialized for bucket: {self.bucket} in region {config.AWS_REGION}")
            
            # Optional: Test connection with head_bucket (not critical)
            try:
                self.client.head_bucket(Bucket=self.bucket)
                logger.info(f"✅ Connected to S3 bucket: {self.bucket}")
            except ClientError as e:
                error_code = e.response['Error']['Code']
                if error_code == '404':
                    logger.warning(f"⚠️ S3 bucket '{self.bucket}' not found - will test on first operation")
                elif error_code == '403':
                    logger.warning(f"⚠️ Access denied to S3 bucket '{self.bucket}' - check permissions")
                else:
                    logger.warning(f"⚠️ S3 connection check failed (code {error_code}) - will test on first operation")
            except Exception as e:
                logger.warning(f"⚠️ S3 connection test skipped: {e}")
                
        except Exception as e:
            logger.error(f"❌ Failed to initialize S3 client: {e}")
            raise

    def download(self, key, dest):
        try:
            logger.info(f"📥 Downloading from S3: {key}")
            self.client.download_file(self.bucket, key, dest)
            logger.info(f"✅ Downloaded: {key}")
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == '403':
                logger.error(f"❌ Access denied downloading {key}. Check bucket permissions and credentials")
            elif error_code == '404':
                logger.error(f"❌ File not found: {key}")
            else:
                logger.error(f"❌ Download error (code {error_code}): {e}")
            raise
        except Exception as e:
            logger.error(f"❌ Failed to download {key}: {e}")
            raise

    def upload(self, key, file_path):
        try:
            logger.info(f"📤 Uploading to S3: {key}")
            self.client.upload_file(
                file_path,
                self.bucket,
                key,
                ExtraArgs={"ContentType": "image/jpeg"}
            )
            logger.info(f"✅ Uploaded: {key}")
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == '403':
                logger.error(f"❌ Access denied uploading {key}. Check bucket permissions and credentials")
            else:
                logger.error(f"❌ Upload error (code {error_code}): {e}")
            raise
        except Exception as e:
            logger.error(f"❌ Failed to upload {key}: {e}")
            raise
"""Load environment variables from .env file"""
import os
from pathlib import Path

def load_env():
    """Load .env file from the project root"""
    env_path = Path(__file__).parent / '.env'
    
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                
                # Parse KEY=VALUE format
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    
                    # Only set if not already in environment
                    if key not in os.environ:
                        os.environ[key] = value

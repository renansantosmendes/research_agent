"""Environment defaults for the test suite, so no real key is needed."""
import os

os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key")
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
os.environ.setdefault("LANGFUSE_SECRET_KEY", "sk-lf-test")
os.environ.setdefault("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")

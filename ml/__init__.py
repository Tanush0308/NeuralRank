import os

# Disable TensorFlow backend for transformers globally for this project
# This ensures transformers uses PyTorch exclusively, avoiding keras 3 import errors
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TRANSFORMERS_NO_TF"] = "1"

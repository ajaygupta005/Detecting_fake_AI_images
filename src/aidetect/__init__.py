"""aidetect: detecting AI-generated and manipulated images with CNN, ViT and hybrid models."""

__version__ = "0.1.0"

# Label convention used everywhere: the positive class is FAKE.
REAL = 0
FAKE = 1
LABEL_NAMES = {REAL: "real", FAKE: "fake"}

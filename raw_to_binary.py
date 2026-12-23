import gzip, pickle
import numpy as np

with gzip.open("mnist.pkl.gz", "rb") as f:
    train, val, test = pickle.load(f, encoding="latin1")

# Save training images (50000 x 784 float32) and labels (50000 uint8)
train[0].astype(np.float32).tofile("train_images.bin")
train[1].astype(np.uint8).tofile("train_labels.bin")

# Save test images (10000 x 784 float32) and labels (10000 uint8)
test[0].astype(np.float32).tofile("test_images.bin")
test[1].astype(np.uint8).tofile("test_labels.bin")
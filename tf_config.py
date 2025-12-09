"""
TensorFlow Configuration for macOS
==================================
Handles all the environment variables and imports to prevent mutex deadlocks.
MUST be imported BEFORE any other heavy libraries if used in MAC
"""

import os
import sys

# =============================================================================
# CRITICAL: Set environment variables BEFORE importing TensorFlow
# =============================================================================

# 1. Allow multiple OpenMP libraries. This for example prevents conflict with XGBoost on Mac computers 
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 2. Limitting OpenMP threads in a bid to prevent deadlock with TensorFlow
os.environ['OMP_NUM_THREADS'] = '1'

# 3. Suppress TensorFlow verbose logging in the console ro reduce a mess 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# 4. disabbling  oneDNN custom operations which can indeed cause problems in MAC 
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# 5. For Apple Silicon: ensuring that Metal plugin works fine
os.environ['METAL_DEVICE_WRAPPER_TYPE'] = '1'


import tensorflow as tf

# Set random seeds for so results can be reproduced 
tf.random.set_seed(42)

# ignore additional warnings
tf.get_logger().setLevel('ERROR')


def verify_tensorflow():
    """Verify TensorFlow installation and show device info."""
    print("TensorFlow Configuration")

    print(f"TensorFlow Version: {tf.__version__}")
    print(f"Python Version: {sys.version.split()[0]}")
    
    # Check for GPU (Metal on Mac)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"GPU is Available: ({len(gpus)} device(s))")
        for gpu in gpus:
            print(f"  - {gpu.name}")
    else:
        print("GPU is not Available: Now (using CPU)")
    
    # the scripts below run Quick computation test to see if tf is working 
    print("\n Running quick computation test...")
    try:
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
        c = tf.matmul(a, b)
        print(f"Result shape: {c.shape}")
    except Exception as e:
        print(f"Matrix multiplication test FAILED")
        print(f"Error: {e}")
        return False
    
    print("=" * 60)
    print("TensorFlow is set up and correctly!")
    return True


if __name__ == "__main__":
    verify_tensorflow()

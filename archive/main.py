import sys

import matplotlib
import numpy as np
import pandas as pd


if __name__ == "__main__":
    values = np.array([1, 2, 3, 4, 5])
    print(f"Python {sys.version.split()[0]}")
    print(f"Interpreter: {sys.executable}")
    print(f"NumPy {np.__version__}")
    print(f"pandas {pd.__version__}")
    print(f"Matplotlib {matplotlib.__version__}")
    print(f"Sum: {values.sum()}")
    print(f"Mean: {values.mean()}")

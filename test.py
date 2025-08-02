try:
    import yfinance
    import pandas
    import numpy
    import matplotlib
    import sklearn
    import tensorflow
    print("✅ All packages imported successfully.")
except ImportError as e:
    print("❌ Missing package:", e.name)

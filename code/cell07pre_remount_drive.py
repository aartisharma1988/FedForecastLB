# Source: Colab notebook used for every result in the manuscript; this file is that cell unchanged
# except that notebook shell commands (lines starting with "!") are commented out.
# Run in Google Colab, in the order of the file numbers. Results go to /content/drive/MyDrive/FedForecastLB.

# Cell 7-pre — remount Drive after disconnect and check Cell 7 inputs (v1)
import os
from google.colab import drive
drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/FedForecastLB'
need = [f'{ROOT}/forecasts/cell4_v1/s{s}_test_forecasts.npz' for s in (0, 1, 2)] + \
       [f'{ROOT}/sim/cell5_v1/s{s}.json' for s in (0, 1, 2)]
missing = [p for p in need if not os.path.exists(p)]
print('All Cell 7 inputs present' if not missing else f'MISSING: {missing}')

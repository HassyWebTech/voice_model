from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import tempfile
import time
import numpy as np
from scipy.io import wavfile

# 1. Setup: Create a temporary dataset of synthetic audio files
NUM_FILES = 100
SAMPLE_RATE = 16000
DURATION_SEC = 5


def create_dummy_dataset(directory):
  os.makedirs(directory, exist_ok=True)
  file_paths = []
  # Generate random white noise
  rng = np.random.default_rng(42)
  data = rng.integers(
      -32768, 32767, size=(SAMPLE_RATE * DURATION_SEC,), dtype=np.int16
  )

  for i in range(NUM_FILES):
    path = os.path.join(directory, f"audio_{i:03d}.wav")
    wavfile.write(path, SAMPLE_RATE, data)
    file_paths.append(path)
  return file_paths


# 2. Core Preprocessing Function (I/O + NumPy DSP)
def preprocess_audio(file_path):
  # I/O Bound: Reading from disk
  rate, data = wavfile.read(file_path)

  # Convert to float32
  audio = data.astype(np.float32)

  # CPU Bound (C-backed NumPy releases GIL): Peak normalization
  max_val = np.max(np.abs(audio))
  if max_val > 0:
    audio /= max_val

  # Pre-emphasis filter: y[n] = x[n] - 0.97 * x[n-1]
  pre_emphasized = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

  # Return a lightweight summary (e.g., RMS energy) to simulate feature extraction
  return float(np.sqrt(np.mean(pre_emphasized**2)))


# 3. Sequential Execution
def run_sequential(file_paths):
  results = []
  for path in file_paths:
    results.append(preprocess_audio(path))
  return results


# 4. Threaded Execution
def run_threaded(file_paths, max_workers=8):
  with ThreadPoolExecutor(max_workers=max_workers) as executor:
    # executor.map preserves the original order of file_paths
    results = list(executor.map(preprocess_audio, file_paths))
  return results


# 5. Benchmark Execution
if __name__ == "__main__":
  temp_dir = tempfile.mkdtemp()
  try:
    print(f"Generating {NUM_FILES} dummy audio files...")
    files = create_dummy_dataset(temp_dir)

    # Benchmark Sequential
    start_seq = time.perf_counter()
    seq_results = run_sequential(files)
    end_seq = time.perf_counter()
    seq_time = end_seq - start_seq

    # Benchmark Threaded
    start_thr = time.perf_counter()
    thr_results = run_threaded(files, max_workers=8)
    end_thr = time.perf_counter()
    thr_time = end_thr - start_thr

    # Verify outputs match
    assert np.allclose(seq_results, thr_results), "Results do not match!"

    print(f"\n--- Results ({NUM_FILES} files) ---")
    print(f"Sequential Time: {seq_time:.4f} seconds")
    print(f"Threaded Time:   {thr_time:.4f} seconds")
    print(f"Speedup:         {seq_time / thr_time:.2f}x")

  finally:
    shutil.rmtree(temp_dir)

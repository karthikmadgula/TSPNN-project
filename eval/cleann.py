import os
import glob

# Set this to your dataset directory where mic and clean files are stored
dataset_dir = r"D:\majorproject\TSPNN-main (1)\TSPNN-main\results\blind_test_set_interspeech2021"   # <-- Update this path

missing_clean = []

# Find all mic files
mic_files = glob.glob(os.path.join(dataset_dir, "**", "*_mic.wav"), recursive=True)

for mic_path in mic_files:
    clean_path = mic_path.replace('_mic.wav', '_ipb.wav')
    if not os.path.exists(clean_path):
        missing_clean.append(clean_path)

# Print results
if missing_clean:
    print("Missing clean.wav files:")
    for path in missing_clean:
        print(" -", path)
else:
    print("✅ All clean.wav files are present.")
     
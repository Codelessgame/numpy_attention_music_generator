import kagglehub
import os
import shutil

# 1. Define your permanent save folder (this creates a folder in your current directory)
save_directory = "./maestro_midi_data"

print("Downloading the dataset...")
# Kagglehub pulls it to a temporary cache first
cache_path = kagglehub.dataset_download("kritanjalijain/maestropianomidi")

print(f"\nMoving files from hidden cache to your project folder:\n{os.path.abspath(save_directory)}")
# 2. Copy the entire dataset from the cache to your permanent folder
# dirs_exist_ok=True prevents the script from crashing if you run it more than once
shutil.copytree(cache_path, save_directory, dirs_exist_ok=True)

# 3. Now, we search your NEW permanent directory for the files
midi_absolute_paths = []
for root, dirs, files in os.walk(save_directory):
    for file in files:
        if file.endswith(".midi") or file.endswith(".mid"):
            midi_absolute_paths.append(os.path.join(root, file))

print(f"\nSuccess! Found {len(midi_absolute_paths)} total MIDI files.")
print(f"First file is safely stored at: {midi_absolute_paths[0]}\n")

# Grab the first 50 songs to start feeding into your network:
training_batch = midi_absolute_paths[:50]
print(f"Ready to train on {len(training_batch)} songs.")
import wfdb
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import biosppy

# ----------
# 0. Download the Database (NEW SECTION)
# ----------
db_name = 'mitdb'
db_dir = 'mitdb' # The folder where data will be stored

print(f"Checking for MIT-BIH database in '{db_dir}' folder...")
# Download the database if the folder doesn't exist
if not os.path.exists(db_dir):
    print(f"No local database found. Creating '{db_dir}' folder.")
    os.makedirs(db_dir)
    try:
        print("Downloading MIT-BIH Arrhythmia database... This may take several minutes.")
        wfdb.dl_database(db_name, db_dir)
        print("Database download complete.")
    except Exception as e:
        print(f"Error downloading database: {e}")
        print("Please check your internet connection and try again.")
        exit() # Exit if download fails
else:
    print("Local database found. Skipping download.")


# ----------
# 1. Configuration
# ----------

# Directory to save the images
output_dir = 'data_image' 

# MIT-BIH record names to process
records = [
    '100', '101', '102', '103', '104', '105', '106', '107', '108', '109', 
    '111', '112'
]

# Beat types to process
beat_types = {
    'N': 'N', 'L': 'L', 'R': 'R', 'A': 'A', 'a': 'A', 'J': 'A', 'S': 'A',
    'V': 'V', 'F': 'F',
    '/': '~', 'f': '~', 'Q': '~', 'p': '~'
}

# Image size and kernel for processing
img_size = (128, 128)
kernel = np.ones((4, 4), np.uint8)

# ----------
# 2. Create Output Directories
# ----------

# Create the main directory
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# Create sub-directories for each class
class_dirs = set(beat_types.values())
for class_name in class_dirs:
    class_path = os.path.join(output_dir, class_name)
    if not os.path.exists(class_path):
        os.makedirs(class_path)
        print(f"Created directory: {class_path}")

# ----------
# 3. Main Processing Loop
# ----------

print("Starting to process records...")
total_beats = 0

for rec_name in records:
    print(f"\nProcessing record: {rec_name}")
    try:
        # Read the record and annotation from the local 'mitdb' folder
        record = wfdb.rdrecord(f'{db_dir}/{rec_name}', sampto=300000)
        annotation = wfdb.rdann(f'{db_dir}/{rec_name}', 'atr', sampto=300000)

        # Use the first signal channel (MLII)
        data = record.p_signal[:, 0]
        
        # Get R-peak locations and annotation symbols
        peaks = annotation.sample
        symbols = annotation.symbol

        # Center beats around R-peaks
        for i in range(1, len(peaks) - 1):
            symbol = symbols[i]
            if symbol in beat_types:
                # Get the class name (e.g., 'N', 'V', 'R')
                class_name = beat_types[symbol]
                
                # Define the window for the beat
                start = peaks[i] - 90
                end = peaks[i] + 110
                
                if start < 0 or end > len(data):
                    continue
                
                # Extract the beat signal
                signal = data[start:end]
                
                # --- Convert 1D signal to 2D image ---
                fig = plt.figure(frameon=False)
                plt.plot(signal)
                plt.xticks([]), plt.yticks([])
                for spine in plt.gca().spines.values():
                    spine.set_visible(False)

                # Save to a temporary file
                temp_filename = 'temp_beat.png'
                fig.savefig(temp_filename)
                plt.close(fig) # Close the figure to free memory

                # Read as grayscale, process, and resize
                im_gray = cv2.imread(temp_filename, cv2.IMREAD_GRAYSCALE)
                im_gray = cv2.erode(im_gray, kernel, iterations=1)
                im_gray = cv2.resize(im_gray, img_size, interpolation=cv2.INTER_LANCZOS4)
                
                # --- Save the final image to the correct class folder ---
                output_filename = os.path.join(output_dir, class_name, f'{rec_name}_{total_beats}.png')
                cv2.imwrite(output_filename, im_gray)
                
                total_beats += 1

        print(f"Finished record {rec_name}. Total beats so far: {total_beats}")

    except Exception as e:
        print(f"Error processing record {rec_name}: {e}")

# Clean up the temporary file
if os.path.exists('temp_beat.png'):
    os.remove('temp_beat.png')

print(f"\n--- Processing Complete! ---")
print(f"Total beats processed: {total_beats}")
print(f"Images saved in: {output_dir}")
import os
import numpy as np
import parselmouth
import librosa
import librosa.display
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# SETTINGS
# ============================================================
DATA_PATH = "Data/"                 #
OUTPUT_FOLDER = "Pitch_Output/"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("="*70)
print("        PART B — PITCH ANALYSIS (F0)")
print("="*70)

# ============================================================
# FUNCTION 1 — Extract Pitch Using PRAAT (parselmouth)
# ============================================================
def extract_pitch_praat(file_path):
    snd = parselmouth.Sound(file_path)
    
    pitch_obj = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=500)

    f0_values = pitch_obj.selected_array["frequency"]
    times = pitch_obj.xs()

    valid_f0 = f0_values[f0_values > 0]

    if len(valid_f0) == 0:
        return None, None, None, None, None
    
    return (
        times,
        f0_values,
        np.min(valid_f0),
        np.max(valid_f0),
        np.mean(valid_f0)
    )

# ============================================================
# FUNCTION 2 — Extract Pitch Using Python (librosa)
# ============================================================
def extract_pitch_librosa(file_path):
    y, sr = librosa.load(file_path)

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=75,
        fmax=500,
        sr=sr
    )
    
    times = librosa.times_like(f0)

    valid_f0 = f0[~np.isnan(f0)]

    if len(valid_f0) == 0:
        return None, None, None, None, None

    return (
        times,
        f0,
        np.min(valid_f0),
        np.max(valid_f0),
        np.mean(valid_f0)
    )

# ============================================================
# MAIN PROCESSING LOOP
# ============================================================
wav_files = [f for f in os.listdir(DATA_PATH) if f.endswith(".wav")]
results = []

print(f"📂 Found {len(wav_files)} WAV files")
print()

for idx, filename in enumerate(wav_files, 1):

    full_path = os.path.join(DATA_PATH, filename)
    print(f"[{idx}/{len(wav_files)}] Processing: {filename}")

    # PRAAT METHOD
    t_praat, f0_praat, min_praat, max_praat, mean_praat = extract_pitch_praat(full_path)

    # librosa METHOD
    t_lib, f0_lib, min_lib, max_lib, mean_lib = extract_pitch_librosa(full_path)

    # Save results in list
    results.append({
        "filename": filename,
        "F0_min_praat": min_praat,
        "F0_max_praat": max_praat,
        "F0_mean_praat": mean_praat,
        "F0_min_librosa": min_lib,
        "F0_max_librosa": max_lib,
        "F0_mean_librosa": mean_lib
    })

    # -----------------------------------------------------------
    # PLOT PITCH CONTOUR COMPARISON
    # -----------------------------------------------------------
    plt.figure(figsize=(10, 5))

    if t_praat is not None:
        plt.plot(t_praat, f0_praat, label="Praat (parselmouth)", linewidth=2)

    if t_lib is not None:
        plt.plot(t_lib, f0_lib, label="Python (librosa)", alpha=0.7)

    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title(f"Pitch Contour Comparison - {filename}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}{filename}_pitch.png")
    plt.close()

print()
print("✓ Pitch plots saved for all files")

# ============================================================
# SAVE RESULTS TO CSV
# ============================================================
df = pd.DataFrame(results)
df.to_csv(f"{OUTPUT_FOLDER}pitch_results.csv", index=False)

print("✓ pitch_results.csv saved")
print()

# ============================================================
# FINAL SUMMARY
# ============================================================
print("="*70)
print("           PART B COMPLETED SUCCESSFULLY!")
print("="*70)
print(f"📁 Output folder: {OUTPUT_FOLDER}")
print("Generated files:")
print("  • pitch_results.csv")
print("  • *_pitch.png (per file)")
print("="*70)

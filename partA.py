import os
import parselmouth
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
import librosa.display

# ============================================================
# SETTINGS
# ============================================================
DATA_PATH = "Data/"      
SAVE_SPECTROGRAMS = True 
OUTPUT_FOLDER = "Analysis_Output/"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# FUNCTION: Extract Formants & Duration
# ============================================================
def extract_formants(file_path):
    snd = parselmouth.Sound(file_path)
    duration = snd.get_total_duration()
    mid_time = duration / 2

    formants = snd.to_formant_burg()
    f1 = formants.get_value_at_time(1, mid_time)
    f2 = formants.get_value_at_time(2, mid_time)

    return f1, f2, duration

# ============================================================
# MAIN PIPELINE
# ============================================================
print("="*70)
print("  VOWEL ANALYSIS - PART A")
print("  Spoken Language Processing - Fall 2025/2026")
print("="*70)
print()

results = []

wav_files = [f for f in os.listdir(DATA_PATH) if f.endswith(".wav")]
total_files = len(wav_files)

print(f"📂 Data Path: {DATA_PATH}")
print(f"📊 Found {total_files} WAV files to process")
print(f"💾 Output Folder: {OUTPUT_FOLDER}")
print()
print("-"*70)
print("PROCESSING FILES:")
print("-"*70)

for idx, filename in enumerate(wav_files, 1):
    full_path = os.path.join(DATA_PATH, filename)

    parts = filename.split("_")
    speaker = parts[0]
    vowel = parts[2]
    token = parts[3].replace(".wav", "")

    # ---------------------------------------
    # Extract F1 F2 Duration
    # ---------------------------------------
    f1, f2, dur = extract_formants(full_path)

    results.append({
        "speaker": speaker,
        "vowel": vowel,
        "token": token,
        "F1": f1,
        "F2": f2,
        "duration_sec": dur
    })

    print(f"[{idx}/{total_files}] ✓ {filename}")
    print(f"        Speaker: {speaker} | Vowel: /{vowel}/ | F1={f1:.1f} Hz | F2={f2:.1f} Hz | Duration={dur:.3f}s")

    # ---------------------------------------
    # Waveform + Spectrogram
    # ---------------------------------------
    if SAVE_SPECTROGRAMS:
        y, sr = librosa.load(full_path)

        # Waveform
        plt.figure(figsize=(10, 4))
        librosa.display.waveshow(y, sr=sr)
        plt.title(f"Waveform - {filename}")
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_FOLDER}{filename}_waveform.png")
        plt.close()

        # Spectrogram
        plt.figure(figsize=(10, 4))
        spec = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        librosa.display.specshow(spec, sr=sr, x_axis='time', y_axis='hz')
        plt.title(f"Spectrogram - {filename}")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_FOLDER}{filename}_spectrogram.png")
        plt.close()

print()
print("-"*70)

# ============================================================
# SAVE TABLE OF MEASUREMENTS
# ============================================================
df = pd.DataFrame(results)
df.to_csv(f"{OUTPUT_FOLDER}vowel_measurements.csv", index=False)

print()
print("="*70)
print("  RESULTS SUMMARY")
print("="*70)
print()
print(f"Total recordings processed: {len(df)}")
print(f"Number of speakers: {df['speaker'].nunique()}")
print(f"Vowels analyzed: {', '.join(['/' + v + '/' for v in sorted(df['vowel'].unique())])}")
print()
print("--- Sample Data (First 10 rows) ---")
print(df.head(10).to_string(index=False))
print()
print("--- Statistical Summary by Vowel ---")
summary = df.groupby("vowel")[["F1", "F2", "duration_sec"]].agg(['mean', 'std'])
print(summary.to_string())
print()

# ============================================================
# VOWEL SPACE PLOT (F1 vs F2)
# ============================================================
print("-"*70)
print("Generating vowel space plot...")

plt.figure(figsize=(7, 6))

for vowel in df["vowel"].unique():
    sub = df[df["vowel"] == vowel]
    plt.scatter(sub["F2"], sub["F1"], label=vowel)

plt.gca().invert_yaxis()  
plt.xlabel("F2 (Hz)")
plt.ylabel("F1 (Hz)")
plt.title("Vowel Space (F1 vs F2)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}vowel_space_plot.png")
plt.show()

print("✓ Vowel space plot saved")
print()

# ============================================================
# FINAL OUTPUT
# ============================================================
print("="*70)
print("  ✅ ANALYSIS COMPLETE!")
print("="*70)
print()
print("📁 Output files saved in:", OUTPUT_FOLDER)
print()
print("Generated files:")
print(f"  • vowel_measurements.csv ({len(df)} measurements)")
print(f"  • vowel_space_plot.png")
if SAVE_SPECTROGRAMS:
    print(f"  • {total_files * 2} waveform and spectrogram images")
print()
print("="*70)
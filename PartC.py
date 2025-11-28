import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import iirpeak, lfilter, butter, filtfilt
import soundfile as sf
import parselmouth
import os

# ==================== Configuration ====================
fs = 16000  # Sampling rate (Hz)
duration = 1.0  # Duration (seconds)
OUTPUT_DIR = "Synthesis_Output/"  
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"\nSampling Rate: {fs} Hz")
print(f"Duration: {duration} s")
# ============== Generate Glottal Source ================
def generate_impulse_train(F0, fs, duration):

    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    source = np.zeros_like(t)
    period = int(fs / F0)
    
    # Create impulse train
    source[::period] = 1.0
    
    # Apply stronger lowpass filter to smooth the glottal pulse
    # This makes it sound more natural
    b, a = butter(4, 800 / (fs / 2))  # Changed from order 2 to 4, and 400 to 800 Hz
    source = filtfilt(b, a, source)
    
    # Add slight amplitude envelope to make it more natural
    envelope = np.sin(np.pi * t / duration) ** 0.3
    source = source * envelope
    
    return source, t

# =============== Implement Resonators ==============
def resonator(center_freq, bandwidth, fs):
   
    Q = center_freq / bandwidth
    b, a = iirpeak(center_freq / (fs / 2), Q)
    return b, a

def apply_resonators(x, formants, fs):
   
    y = x.copy()
    for (f, bw) in formants:
        b, a = resonator(f, bw, fs)
        y = lfilter(b, a, y)
    return y

# Vowel Formant Definitions 
# Format: (F1, BW1), (F2, BW2), (F3, BW3)
# Adjusted bandwidths to sound more natural
vowel_formants = {
    'i': [(300, 50), (2400, 100), (3000, 150)],      
    'ɪ': [(400, 60), (2000, 110), (2550, 160)],      
    'ɛ': [(550, 70), (1750, 120), (2500, 170)],      
    'ɑ': [(750, 80), (1200, 130), (2600, 180)],      
    'u': [(350, 50), (700, 100), (2400, 150)]       
}

# =============== Synthesis Pipeline =================
def synthesize_vowel(vowel, F0, fs, duration, formants_dict):

    # Generate source
    source, t = generate_impulse_train(F0, fs, duration)
    
    # Apply formant filters
    formants = formants_dict[vowel]
    y = apply_resonators(source, formants, fs)
    
    # Normalize amplitude
    y = y / np.max(np.abs(y)) * 0.9
    
    return y, t, source

# ==================== Synthesize All Vowels ====================

F0_male = 120  # Hz
synthesized_vowels = {}

for vowel in vowel_formants.keys():
    
    # Synthesize
    y, t, source = synthesize_vowel(vowel, F0_male, fs, duration, vowel_formants)
    synthesized_vowels[vowel] = {'signal': y, 'time': t, 'source': source}
    
    # Save audio file
    filename = f"{OUTPUT_DIR}/synth_{vowel}.wav"
    sf.write(filename, y, fs)

# ==================== Visualization ====================

# Plot 1: Waveforms for all vowels
fig, axes = plt.subplots(5, 1, figsize=(12, 10))
for idx, (vowel, data) in enumerate(synthesized_vowels.items()):
    axes[idx].plot(data['time'], data['signal'], linewidth=0.5)
    axes[idx].set_title(f"Synthesized Vowel /{vowel}/")
    axes[idx].set_ylabel("Amplitude")
    axes[idx].grid(True, alpha=0.3)
    if idx == 4:
        axes[idx].set_xlabel("Time (s)")
    axes[idx].set_xlim([0, duration])

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/waveforms_comparison.png", dpi=150)

# Plot 2: Spectrograms
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for idx, (vowel, data) in enumerate(synthesized_vowels.items()):
    axes[idx].specgram(data['signal'], NFFT=1024, Fs=fs, noverlap=512, cmap='viridis')
    axes[idx].set_title(f"Spectrogram - /{vowel}/")
    axes[idx].set_ylabel("Frequency (Hz)")
    axes[idx].set_xlabel("Time (s)")
    axes[idx].set_ylim([0, 4000])

axes[5].axis('off')  # Hide extra subplot
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/spectrograms_comparison.png", dpi=150)

# ==================== Extract Formants from Synthesized Vowels ====================
print("[4/4] Extracting formants from synthesized vowels...")

synth_formant_data = []

for vowel in vowel_formants.keys():
    filename = f"{OUTPUT_DIR}/synth_{vowel}.wav"
    
    # Load synthesized sound
    snd = parselmouth.Sound(filename)
    
    # Extract formants
    formants = snd.to_formant_burg()
    mid = snd.get_total_duration() / 2
    
    f1 = formants.get_value_at_time(1, mid)
    f2 = formants.get_value_at_time(2, mid)
    f3 = formants.get_value_at_time(3, mid)
    
    synth_formant_data.append({
        'vowel': vowel,
        'F1_measured': f1,
        'F2_measured': f2,
        'F3_measured': f3,
        'F1_target': vowel_formants[vowel][0][0],
        'F2_target': vowel_formants[vowel][1][0],
        'F3_target': vowel_formants[vowel][2][0]
    })
# ==================== Compare Target vs Measured Formants ====================
print("\n" + "="*70)
print("FORMANT COMPARISON (Target vs Measured):")
print("="*70)
print(f"{'Vowel':<8} {'F1 Target':<12} {'F1 Measured':<12} {'Error':<10}")
print(f"         {'F2 Target':<12} {'F2 Measured':<12} {'Error':<10}")
print(f"         {'F3 Target':<12} {'F3 Measured':<12} {'Error':<10}")
print("-"*70)

for data in synth_formant_data:
    f1_error = abs(data['F1_target'] - data['F1_measured'])
    f2_error = abs(data['F2_target'] - data['F2_measured'])
    f3_error = abs(data['F3_target'] - data['F3_measured'])
    
    print(f"/{data['vowel']}/")
    print(f"  F1:    {data['F1_target']:<12.0f} {data['F1_measured']:<12.1f} {f1_error:<10.1f} Hz")
    print(f"  F2:    {data['F2_target']:<12.0f} {data['F2_measured']:<12.1f} {f2_error:<10.1f} Hz")
    print(f"  F3:    {data['F3_target']:<12.0f} {data['F3_measured']:<12.1f} {f3_error:<10.1f} Hz")
    print()

# ==================== Compare with Natural Vowels from Part A ====================
print("\n" + "="*70)
print("COMPARING WITH NATURAL VOWELS (Part A):")
print("="*70)

# Path to natural recordings from Part A
# IMPORTANT: Update this path to where your Part A data is located
NATURAL_DATA_PATH = "Data/"  # Adjust this path if needed

# Check if natural data exists
if os.path.exists(NATURAL_DATA_PATH):
    
    # Get all wav files
    natural_files = [f for f in os.listdir(NATURAL_DATA_PATH) if f.endswith(".wav")]
    
    # Extract formants from natural vowels
    natural_formant_data = []
    
    for filename in natural_files:
        filepath = os.path.join(NATURAL_DATA_PATH, filename)
        
        try:
            # Parse filename to get vowel type
            # Expected format: speakerXX_vowel_X_tokXX.wav
            parts = filename.replace('.wav', '').split('_')
            
            if len(parts) >= 3:
                vowel = parts[2]  # Extract vowel symbol
                
                # Only process vowels that we synthesized
                if vowel in vowel_formants.keys():
                    # Load sound
                    snd = parselmouth.Sound(filepath)
                    
                    # Extract formants
                    formants = snd.to_formant_burg()
                    mid = snd.get_total_duration() / 2
                    
                    f1 = formants.get_value_at_time(1, mid)
                    f2 = formants.get_value_at_time(2, mid)
                    f3 = formants.get_value_at_time(3, mid)
                    
                    if f1 and f2:  # Only add if formants were successfully extracted
                        natural_formant_data.append({
                            'vowel': vowel,
                            'filename': filename,
                            'F1': f1,
                            'F2': f2,
                            'F3': f3 if f3 else 0
                        })
                        print(f"F1={f1:.1f} Hz, F2={f2:.1f} Hz")
        except Exception as e:
            print(f"  ⚠ Error processing {filename}: {e}")
    
    if natural_formant_data:
        # Calculate mean formants for each vowel (natural)
        import pandas as pd
        df_natural = pd.DataFrame(natural_formant_data)
        natural_means = df_natural.groupby('vowel')[['F1', 'F2', 'F3']].mean().to_dict('index')
        
        print("\n" + "-"*70)
        print("Natural Vowels - Mean Formants:")
        print("-"*70)
        for vowel in sorted(natural_means.keys()):
            data = natural_means[vowel]
            print(f"/{vowel}/: F1={data['F1']:.1f} Hz, F2={data['F2']:.1f} Hz, F3={data['F3']:.1f} Hz")
        
        # ==================== Formant Error Calculation ====================
        print("\n" + "="*70)
        print("FORMANT ERROR ANALYSIS (Synthetic vs Natural):")
        print("="*70)
        print(f"{'Vowel':<8} {'F1 Error':<15} {'F2 Error':<15} {'F3 Error':<15}")
        print("-"*70)
        
        total_f1_error = 0
        total_f2_error = 0
        total_f3_error = 0
        count = 0
        
        for synth_data in synth_formant_data:
            vowel = synth_data['vowel']
            if vowel in natural_means:
                f1_error = abs(synth_data['F1_measured'] - natural_means[vowel]['F1'])
                f2_error = abs(synth_data['F2_measured'] - natural_means[vowel]['F2'])
                f3_error = abs(synth_data['F3_measured'] - natural_means[vowel]['F3'])
                
                print(f"/{vowel}/     {f1_error:<15.1f} {f2_error:<15.1f} {f3_error:<15.1f}")
                
                total_f1_error += f1_error
                total_f2_error += f2_error
                total_f3_error += f3_error
                count += 1
        
        if count > 0:
            print("-"*70)
            print(f"Mean:    {total_f1_error/count:<15.1f} {total_f2_error/count:<15.1f} {total_f3_error/count:<15.1f}")
        
        # ==================== Combined Vowel Space Plot ====================
        plt.figure(figsize=(12, 9))
        colors = {'i': 'blue', 'ɪ': 'cyan', 'ɛ': 'green', 'ɑ': 'red', 'u': 'purple'}
        
        # Plot natural vowels (lighter, smaller points)
        for _, row in df_natural.iterrows():
            vowel = row['vowel']
            if vowel in colors:
                plt.scatter(row['F2'], row['F1'], 
                           c=colors[vowel], s=80, alpha=0.3, 
                           marker='o', edgecolors='none')
        
        # Plot natural means (with X marker)
        for vowel, data in natural_means.items():
            if vowel in colors:
                plt.scatter(data['F2'], data['F1'], 
                           c=colors[vowel], s=250, alpha=0.8,
                           marker='X', edgecolors='black', linewidths=2,
                           label=f"Natural /{vowel}/ (mean)")
        
        # Plot synthesized vowels (circles with thick borders)
        for synth_data in synth_formant_data:
            vowel = synth_data['vowel']
            if vowel in colors and vowel in natural_means:
                plt.scatter(synth_data['F2_measured'], synth_data['F1_measured'], 
                           c=colors[vowel], s=250, alpha=0.9,
                           marker='o', edgecolors='black', linewidths=3,
                           label=f"Synth /{vowel}/")
        
        plt.xlabel('F2 (Hz)', fontsize=14, fontweight='bold')
        plt.ylabel('F1 (Hz)', fontsize=14, fontweight='bold')
        plt.title('Vowel Space Comparison: Natural vs Synthetic', fontsize=16, fontweight='bold')
        plt.gca().invert_xaxis()
        plt.gca().invert_yaxis()
        
        # Create custom legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
                   markersize=8, alpha=0.3, label='Natural (individual)', linestyle='None'),
            Line2D([0], [0], marker='X', color='w', markerfacecolor='gray', 
                   markersize=12, markeredgecolor='black', markeredgewidth=2,
                   label='Natural (mean)', linestyle='None'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
                   markersize=12, markeredgecolor='black', markeredgewidth=3,
                   label='Synthetic', linestyle='None')
        ]
        plt.legend(handles=legend_elements, fontsize=11, loc='best')
        
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{OUTPUT_DIR}/vowel_space_comparison.png", dpi=150)

import os
import pandas as pd
import matplotlib.pyplot as plt

# Input folder containing all TableOfReal files
input_folder = "praat_manual_method"

# Output folder for pitch contour images
output_folder = "pitch_plots"
os.makedirs(output_folder, exist_ok=True)

results = []

for filename in os.listdir(input_folder):
    if filename.endswith(".TableOfReal"):
        filepath = os.path.join(input_folder, filename)

        with open(filepath, "r") as f:
            lines = f.readlines()

        time_vals = []
        F0_vals = []

        # Extract Time and F0 values
        for line in lines:
            if line.strip().startswith("row"):
                parts = line.split("\t")
                if len(parts) == 3:
                    time_vals.append(float(parts[1]))
                    F0_vals.append(float(parts[2]))

        if len(F0_vals) > 0:

            # Compute statistics
            results.append({
                "file": filename,
                "min_F0": min(F0_vals),
                "max_F0": max(F0_vals),
                "mean_F0": sum(F0_vals) / len(F0_vals)
            })

            # ===== Plot Pitch Contour =====
            plt.figure(figsize=(8, 4))
            plt.plot(time_vals, F0_vals)
            plt.xlabel("Time (s)")
            plt.ylabel("F0 (Hz)")
            plt.title(f"Pitch Contour - {filename}")
            plt.tight_layout()

            # Save image in pitch_plots folder
            img_name = filename.replace(".TableOfReal", "_pitch.png")
            img_path = os.path.join(output_folder, img_name)
            plt.savefig(img_path)
            plt.close()

            print(f"✔️ Saved: {img_path}")

# Create a summary table
df = pd.DataFrame(results)
print(df)

# Save summary as CSV
df.to_csv("F0_results_summary.csv", index=False)
print("\n✔️ Summary saved to F0_results_summary.csv")

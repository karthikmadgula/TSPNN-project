import os
import glob
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

def plot_spectrogram(y, sr, title, out_path):
    S = librosa.stft(y)
    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)
    plt.figure(figsize=(10, 4))
    # 'magma' is the colormap used in your screenshots
    librosa.display.specshow(S_db, sr=sr, x_axis='time', y_axis='linear', cmap='magma')
    plt.colorbar(format="%+2.0f dB")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def main():
    # Directories where audio outputs are stored
    dataset_dir = "../results/blind_test_set_interspeech2021"
    coarse_dir = "../results/output/coarse_stage"
    fine_dir = "../results/output/ours"
    
    # Output plotting directories
    out_spec = "spec_plots"
    out_coarse = "coarsestage_plots"
    out_fine = "finestage_plots"
    os.makedirs(out_spec, exist_ok=True)
    os.makedirs(out_coarse, exist_ok=True)
    os.makedirs(out_fine, exist_ok=True)
    
    # Find all mic test files
    mic_files = glob.glob(os.path.join(dataset_dir, "**/*_mic.wav"), recursive=True)
    
    # We will pick a subset of files to graph (generating 800*3 graphs takes hours!)
    # I am targeting the Double-Talk and Far-End scenarios like your requested images
    selected_files = []
    scenarios_needed = ['doubletalk', 'farend_singletalk']
    
    for s in scenarios_needed:
        for f in mic_files:
            # We will grab 2 files from each scenario to generate sample graphs
            if s in os.path.basename(f) and len([x for x in selected_files if s in os.path.basename(x)]) < 2:
                selected_files.append(f)
                
    if not selected_files:
        selected_files = mic_files[:4]
        
    for mic_path in selected_files:
        sub_dir = os.path.basename(os.path.dirname(mic_path))
        base_name = os.path.basename(mic_path).replace('_mic.wav', '')
        
        # Paths for the generated enhanced audios
        coarse_path = os.path.join(coarse_dir, sub_dir, f"{base_name}_mic.wav")
        fine_path = os.path.join(fine_dir, sub_dir, f"{base_name}_mic.wav")
        
        # 1. Spec Plots (Mic Input)
        print(f"Generating Mic Graph for: {base_name}")
        y_mic, sr = librosa.load(mic_path, sr=16000)
        plot_spectrogram(y_mic, sr, f"{base_name}_mic - Mic", os.path.join(out_spec, f"{base_name}_mic.png"))
        
        # 2. Coarse Output
        if os.path.exists(coarse_path):
            print(f"Generating Coarse Graph for: {base_name}")
            y_coarse, _ = librosa.load(coarse_path, sr=16000)
            plot_spectrogram(y_coarse, sr, f"{base_name}_mic - Enhanced", os.path.join(out_coarse, f"{base_name}_coarse_enhanced.png"))
            
        # 3. Fine Output
        if os.path.exists(fine_path):
            print(f"Generating Fine Graph for: {base_name}")
            y_fine, _ = librosa.load(fine_path, sr=16000)
            plot_spectrogram(y_fine, sr, f"{base_name}_mic - Enhanced", os.path.join(out_fine, f"{base_name}_fine_enhanced.png"))
            
    print("\n✅ Successfully recreated the spectrogram plots in the spec_plots, coarsestage_plots, and finestage_plots folders!")

if __name__ == "__main__":
    main()

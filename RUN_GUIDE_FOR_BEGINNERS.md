# TSPNN Running Guide for Beginners

This guide is designed for individuals with limited or no programming background. It provides step-by-step instructions to download, set up, and run the Acoustic Echo Cancellation (TSPNN) evaluation script on a standard laptop.

---

## 1. Prerequisites (What you need installed)

### Python
If you don't have Python installed, you need to download and install it.
1. Go to the [official Python Website](https://www.python.org/downloads/) and download the latest installer (Python 3.9, 3.10, or 3.11 are recommended).
2. **CRITICAL STEP**: When you run the Python installer, make sure to check the box for **"Add Python to PATH"** at the bottom of the installation window before clicking "Install Now". 

### Git (Optional but Recommended)
If you haven't brought the code to your machine yet:
1. Download Git from [git-scm.com](https://git-scm.com/downloads) and install it using the default settings.
2. Open your terminal (Command Prompt or PowerShell on Windows, Terminal on Mac) and run:
   ```bash
   git clone <YOUR_REPOSITORY_URL_HERE>
   ```

---

## 2. Setting Up the Environment

It's highly recommended to set up a "Virtual Environment." This is an isolated space on your computer that holds all the code packages needed for this project without messing up your main computer settings.

1. **Open your Terminal** (Search for "PowerShell" or "Command Prompt" on Windows, or "Terminal" on Mac).
2. **Navigate to the downloaded repository folder**:
   ```bash
   cd path/to/the/folder/TSPNN-main
   ```
   *(Hint: You can type `cd ` and then drag and drop the `TSPNN-main` folder from your file explorer into the terminal window to auto-fill the path)*
3. **Navigate into the `eval` folder**:
   ```bash
   cd eval
   ```
4. **Create a virtual environment** (this may take a few seconds):
   ```bash
   python -m venv .venv
   ```
5. **Activate the virtual environment**:
   - **On Windows (PowerShell)**:
     ```powershell
     .\.venv\Scripts\activate
     ```
   - **On Windows (Command Prompt)**:
     ```cmd
     .venv\Scripts\activate.bat
     ```
   - **On Mac/Linux**:
     ```bash
     source .venv/bin/activate
     ```
   *(You should now see `(.venv)` at the beginning of your terminal prompt line)*

6. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   *(This will download necessary packages like PyTorch and ONNX. It might take a few minutes depending on your internet speed).*

---

## 3. Running the Code (Evaluating the Model)

The codebase comes with a pre-trained model and test datasets. Because the file paths in the code use **relative paths** (like `../results`), **you MUST be inside the `eval` folder** when you run the commands. 

There are no code-level paths you need to manually update inside the `.py` files, as long as you execute the scripts exactly as shown below:

### Command 1: Run Final Results
To evaluate the final results of the TSPNN model, copy and paste this command into your terminal:

```bash
python eval.py --input ../results/output/ours --dataset ../results/blind_test_set_interspeech2021 --model_path Run_1657188842_Stage_0.onnx --score_file result.csv --worker 4 --plot
```

### Command 2: Run Coarse-Stage Results
To evaluate the intermediate (coarse) stage of the model:

```bash
python eval.py --input ../results/output/coarse_stage --dataset ../results/blind_test_set_interspeech2021 --model_path Run_1657188842_Stage_0.onnx --score_file result_coarse_stage.csv --worker 4 --plot
```

### Important Command Arguments Explained:
- `--input`: Where the model's processed audio outputs are located.
- `--dataset`: Where the original pristine/unprocessed audio test cases are located.
- `--model_path`: The pre-trained AI brain (`Run_1657188842_Stage_0.onnx`).
- `--score_file`: The name of the Excel/CSV file where your final grades (metrics) will be saved.
- `--worker 4`: This tells your computer how many files to process at exactly the same time. If you have a very powerful desktop, you can increase this to `20` or `40` to make it finish faster. For standard laptops, `4` is a very safe number that won't freeze your computer.
- `--plot`: Tells the script to automatically draw and save the dB-scale Spectrogram plots of the audio signals as it calculates the scores.

---

## 4. What do you do if you want to test your own custom audio?

If you decide to run this model to evaluate your **own custom audio files** instead of the provided test dataset, you do not need to rewrite the code. You simply change the terminal command.

1. Place your original test audio files inside a folder (e.g., `../results/my_custom_dataset`)
2. Place the audio outputs to test inside another folder (e.g., `../results/output/my_custom_outputs`)
3. Change the command arguments:

```bash
python eval.py --input ../results/output/my_custom_outputs --dataset ../results/my_custom_dataset --model_path Run_1657188842_Stage_0.onnx --score_file my_custom_results.csv --worker 4
```

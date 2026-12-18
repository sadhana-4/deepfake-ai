# Deepfake Detection Tool

Reference copy of the original CodTech project prepared with AI assistance. Third-party sources and their terms remain credited below.
- **Name:** Sadhana B M
- **Intern ID:** CIS817
- **Internship duration:** `4 weeks`
- **Project name:** Deepfake Detection Tool

**CodTech Data Science Internship · Task 1**

## Objective

Build and demonstrate a simple image screening tool for potential face-swap manipulation. The project implements face detection, preprocessing, local CPU inference, an abstention rule, a Streamlit interface and automated tests. It integrates a published pretrained checkpoint; it does **not** retrain that model.

## Run on Windows

1. Install 64-bit Python 3.11 or 3.12 if you do not already have it. Extract the project folder. Open it in PowerShell (type `powershell` in the folder address bar and press Enter).
2. Run each line:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe detector.py --download
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If you installed Python 3.11, use `py -3.11` in the first line. If the launcher `py` is unavailable, try `python` instead of `py -3.12`. The first setup requires internet access to download dependencies and the ~16 MB checkpoint. The app opens at `http://127.0.0.1:8501`. If the browser does not open on its own, paste the address shown in the terminal. Stop the app with Ctrl+C.

Linux/macOS: replace the first line with `python3 -m venv .venv`, and the other lines' Python executable with `.venv/bin/python`.

## Demo and tests

- Switch on **Use the included sample photo**, then click **Analyze image**. Show the crop, result, complementary scores, and the limitations panel.
- Turn off the sample to try a permitted JPEG, PNG, or WebP (up to 10 MiB and 20 megapixels). An image without a detected face gets no score.
- From an activated environment, the command-line equivalent is `python detector.py assets/astronaut.png`. To run tests, use `python -m unittest -v`. On Windows, if you followed the commands above instead of activating the environment, use `.\.venv\Scripts\python.exe` in place of `python`.
- To capture evidence of running the project, save a screenshot of the sample result and keep it with the code. Do not include private uploads in a published repository.

## Method

1. Validate the file and convert to red-green-blue (RGB), honoring orientation metadata.
2. Use an OpenCV Haar cascade to find frontal faces; take the largest detection and add a margin.
3. Resize the crop to 224 × 224 and pass float32 RGB values in the original 0–255 range to EfficientNetB0 using ONNX Runtime. The exported graph handles its own rescaling.
4. The model outputs the unmanipulated-class score; the face-swap score is its complement. A face-swap score of at least 65% yields **Possible face swap**; at most 35% yields **Leans toward unmanipulated**. Otherwise, the result is **Inconclusive**. These are demo thresholds, not thresholds separately calibrated on validation data.
5. Display both scores and the face crop for human review. A score is not proof of origin or authenticity.

## Evaluation and limitations

The [model card](https://huggingface.co/Samson5827/deepfakeguard-v2) reports 80% accuracy and 0.78 fake recall on 2,416 held-out Celeb-DF v2 images. Those metrics are from the model author, not an independent benchmark for this project. In the tested sample run, the app found one face and returned a 22.7% face-swap score. The included sample is a smoke test, not a measure of generalization. No fakes are included in this package.

The model was trained for face swaps and is not a general AI-image detector. It can misclassify real photos, miss unfamiliar manipulations, or fail on side profiles, occlusions, and short or low-quality faces. It evaluates a single image, not video, audio, or identity. Do not use it to make real-world decisions about people.

## Viva: 30-second explanation

“This tool takes a face image, uses OpenCV to crop the largest frontal face, then passes the crop to a pretrained EfficientNetB0 classifier using ONNX Runtime. I built the preprocessing, score display and a middle zone where the app abstains, so an uncertain score isn't shown as a definite answer. It screens for face-swap patterns on individual images and cannot establish whether media is authentic.”

- **Why crop first?** The model was trained on face crops; the wrong input can degrade inference.
- **Why ONNX?** Its portable model format lets the project run with a lightweight CPU inference runtime.
- **Does 80% mean it works on any social-media image?** No; that is model-author performance on one dataset.
- **What would improve it?** An independent evaluation across manipulation techniques, devices, and compression levels, with validation-based threshold calibration.

## Credits and terms

- Checkpoint: [DeepfakeGuard V2, Samson Siby](https://huggingface.co/Samson5827/deepfakeguard-v2), research/non-commercial use only. [License](https://huggingface.co/Samson5827/deepfakeguard-v2/blob/1ad78199be614e8aa1a3c32535127f246eaaf250/LICENSE). The checkpoint is not bundled. The explicit download pins the source revision and verifies SHA-256. Read and follow the model and original dataset terms.
- Data used by the model author: [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics).
- Demo photo: NASA photograph of astronaut Eileen Collins, distributed by [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) in the public domain.


## Output evidence

See [outputs/](outputs/) for captures and visual results. Run the project yourself and make sure you can explain the output before submitting.

![Output from running the demo](outputs/sample-result.png)

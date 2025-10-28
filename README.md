# Personalized Adrenal Gland Volume Reference Ranges and Development of a Fully Automated Deep Learning Screening Tool

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![Python Version](https://img.shields.io/badge/Python-3.8+-brightgreen.svg)](https://www.python.org/) [![nnUNet](https://img.shields.io/badge/Framework-nnU--Net%20v2-orange.svg)](https://github.com/MIC-DKFZ/nnUNet)

An open-source pipeline for fully automated adrenal gland segmentation, volume quantification, and personalized reference range calculation from low-dose non-contrast chest CT scans.

This repository provides the pre-trained model and analysis scripts for the paper:

> **Personalized Adrenal Gland Volume Reference Ranges and Development of a Fully Automated Deep Learning Screening Tool**

---

## 📖 Introduction

This repository offers a complete, modular solution for automated adrenal volume assessment in opportunistic screening scenarios. It addresses the bottleneck of manual measurements and, for the first time, introduces personalized reference standards.

* **Stage 1 (Segmentation):** Automatically segment the adrenal glands from CT images using our adrenal segmentation model trained on **nnU-Net v2**. Two models are provided for thick- and thin-slice scans.
* **Stage 2 (Quantification):** Use the `calculate_volume.py` script to compute left, right, and total adrenal volumes precisely from the segmentation.
* **Stage 3 (Evaluation):** Use the `check_reference_range.py` script to combine patient clinical information with the computed volumes, generate a personalized reference range, and produce an assessment.

## ⚙️ Core Workflow
![Core Workflow](workflow.png)
## 🛠️ Installation

This project depends on the **nnU-Net v2** framework. Please follow the steps below carefully.

1. **Clone this repository:**

   ```bash
   https://github.com/XmySz/Auto-Adrenal-Screen-Tool.git
   cd Auto-Adrenal-Screen-Tool
   ```

2. **Install nnU-Net v2:**
   We strongly recommend following the **official nnU-Net v2 GitHub** instructions to ensure a correct environment (including specific PyTorch and CUDA versions).

   Quick steps:

   ```bash
   git clone https://github.com/MIC-DKFZ/nnUNet.git
   cd nnUNet
   pip install -e .
   ```

   **👉 Detailed guide:** [nnU-Net Official Installation Guide](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/installation_instructions.md)

3. **Install this project’s extra dependencies:**
   The analysis scripts require a few additional libraries.

   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage: Step-by-Step

Follow these **4** steps to analyze a new dataset.

### **Step 1: Prepare Data**

#### 1.1 Clinical data required by the models

Before creating the clinical data file, please review the two evaluation models and the data they require. This is designed to accommodate common patterns of completeness in clinical practice.

##### **Full-Indicator Model**

This is the most accurate model and requires the following **9** items:

* **Age:** years
* **Sex:** defined as Male = 1, Female = 0 (as per the paper)
* **Waist circumference (WC):** cm
* **Body surface area (BSA):** m² (usually calculated from height and weight; e.g., the Mosteller formula)
* **Diastolic blood pressure (DBP):** mmHg
* **Triglycerides (TG):** mmol/L
* **High-density lipoprotein cholesterol (HDL):** mmol/L
* **Fasting plasma glucose (FPG):** mmol/L

##### **Simplified Indicator Model**

Use this when some biochemical indicators (e.g., lipids, glucose) are missing. It requires only **4** basic items:

* **Age:** years
* **Sex:** same definition (Male = 1, Female = 0)
* **Body Mass Index (BMI):** kg/m² (calculated from height and weight)
* **Body surface area (BSA):** m²

#### 1.2 Create the data files

* **CT images:**

  * Convert your `DICOM` series to `NIfTI` (`.nii.gz`). Tools like `dcm2niix` can be used.
  * Follow nnU-Net naming: rename files to `CASE-ID_0000.nii.gz`, e.g., `Patient001_0000.nii.gz`.
  * Place all NIfTI files to be processed in an input folder, e.g., `input_ct/`.

* **Clinical information:**

  * Create a `CSV` file (e.g., `clinical_data.csv`). For convenience, **the header must contain all 10 columns required by the full model**, even if you plan to use the simplified model (you may leave unused columns empty).
  * **Header order and names must be:**
    `patient_id,age,sex,wc,bsa,dbp,tg,hdl,fpg,bmi`
  * > **Note:** `patient_id` must match the `CASE-ID` (e.g., `Patient001`).

### **Step 2: Download and Use the Pre-trained Model**

1. **Download the model:**
   Download the pre-trained adrenal segmentation model `nnUNet_trained_models.rar` **[here](https://pan.baidu.com/s/1paPVsIZyBGsZ7JEvVh3Tew?pwd=4hrq)**.

2. **Set nnU-Net environment variables:**
   This is required for nnU-Net to run. Point `nnUNet_results` to the directory where you want models and results stored.

   ```bash
   export nnUNet_results="/path/to/your/nnunet/results"
   ```

Now run segmentation on the CT images in your input folder:

```bash
nnUNetv2_predict \
    -i /path/to/input_ct/ \
    -o /path/to/output_masks/ \
    -d DatasetXXX_Adrenal  \
    -c 3d_fullres \
    -f all
```

* Replace `-i` and `-o` with your actual input/output paths.
* Replace `DatasetXXX_Adrenal` with the dataset name/ID assigned by nnU-Net after installing the model.

After completion, you will find the predicted segmentation masks (`.nii.gz`) in `output_masks/`, with filenames matching the inputs.

### **Step 4: Compute Volumes and Generate the Final Report**

We provide two standalone scripts for the remaining computation and evaluation.

1. **Compute volumes:**
   This script reads the nnU-Net output mask and computes volumes.

   ```bash
   python calculate_volume.py \
       --mask_path /path/to/output_masks/Patient001.nii.gz \
       --output_json /path/to/volumes/Patient001_volumes.json
   ```

   * `--mask_path`: the path to the single mask file generated in the previous step.
   * `--output_json`: path to save the resulting `JSON` with volumes.

2. **Check the reference range:**
   This script combines clinical information with the volumes and outputs the final assessment report.

   ```bash
   python check_reference_range.py \
       --clinical_data_path /path/to/clinical_data.csv \
       --patient_id 'Patient001' \
       --volumes_json_path /path/to/volumes/Patient001_volumes.json \
       --model_type 'full' \
       --output_report_path /path/to/reports/Patient001_report.json
   ```

   * `--clinical_data_path`: the CSV prepared in Step 1.
   * `--patient_id`: the patient ID to analyze.
   * `--volumes_json_path`: the volume `JSON` produced above.
   * `--model_type`: `'full'` or `'simplified'`.
   * `--output_report_path`: path to save the final report.

**Example final report (`.json`):**

```json
{
  "patient_id": "Patient001",
  "actual_volumes_cm3": {
    "right": 3.51,
    "left": 4.82,
    "total": 8.33
  },
  "personalized_reference_range_cm3": {
    "model_type": "full",
    "total_volume_lower": 4.56,
    "total_volume_upper": 9.21
  },
  "assessment": "Total adrenal volume is within the personalized reference range."
}
```

## 📄 License

This project is licensed under the [MIT License](LICENSE).

## 📧 Contact

* [maoyun1979@163.com](mailto:your-email@example.com)

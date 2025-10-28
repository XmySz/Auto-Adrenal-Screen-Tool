"""
    PAV-Net: Personalized Adrenal Volume Reference Range Checker
    Based on clinical data and computed volumes, generate a personalized reference range and perform an evaluation
"""

import argparse
import json
import pandas as pd
import sys
from pathlib import Path


def calculate_full_model_range(clinical_data):
    """
    Compute personalized reference range using the full model

    Parameters:
        clinical_data: dict, dictionary containing all required clinical indicators

    Returns:
        tuple: (lower limit, upper limit)
    """
    # Full model equation (based on regression coefficients from the paper)
    # Lower limit = -2.739 + 0.016×Age + 0.431×Sex + 0.032×WC + 0.874×BSA + 0.007×DBP + 0.081×TG - 0.445×HDL + 0.306×FPG
    lower_limit = (
            -2.739
            + 0.016 * clinical_data['age']
            + 0.431 * clinical_data['sex']
            + 0.032 * clinical_data['wc']
            + 0.874 * clinical_data['bsa']
            + 0.007 * clinical_data['dbp']
            + 0.081 * clinical_data['tg']
            - 0.445 * clinical_data['hdl']
            + 0.306 * clinical_data['fpg']
    )

    # Upper limit = -3.549 + 0.031×Age + 0.339×Sex + 0.030×WC + 2.721×BSA + 0.020×DBP + 0.004×TG - 1.244×HDL + 0.447×FPG
    upper_limit = (
            -3.549
            + 0.031 * clinical_data['age']
            + 0.339 * clinical_data['sex']
            + 0.030 * clinical_data['wc']
            + 2.721 * clinical_data['bsa']
            + 0.020 * clinical_data['dbp']
            + 0.004 * clinical_data['tg']
            - 1.244 * clinical_data['hdl']
            + 0.447 * clinical_data['fpg']
    )

    return lower_limit, upper_limit


def calculate_simplified_model_range(clinical_data):
    """
    Compute personalized reference range using the simplified model

    Parameters:
        clinical_data: dict, dictionary containing basic clinical indicators

    Returns:
        tuple: (lower limit, upper limit)
    """
    # Simplified model equation
    # Lower limit = -1.575 + 0.022×Age + 0.629×Sex + 0.103×BMI + 0.957×BSA
    lower_limit = (
            -1.575
            + 0.022 * clinical_data['age']
            + 0.629 * clinical_data['sex']
            + 0.103 * clinical_data['bmi']
            + 0.957 * clinical_data['bsa']
    )

    # Upper limit = -3.894 + 0.035×Age + 1.039×Sex + 0.225×BMI + 2.444×BSA
    upper_limit = (
            -3.894
            + 0.035 * clinical_data['age']
            + 1.039 * clinical_data['sex']
            + 0.225 * clinical_data['bmi']
            + 2.444 * clinical_data['bsa']
    )

    return lower_limit, upper_limit


def load_clinical_data(csv_path, patient_id):
    """
    Load the clinical data of the specified patient from a CSV file

    Parameters:
        csv_path: str, path to the CSV file
        patient_id: str, patient ID

    Returns:
        dict: clinical data dictionary
    """
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error: Failed to read clinical data file {csv_path}")
        print(f"Details: {str(e)}")
        sys.exit(1)

    # Locate patient record
    patient_data = df[df['patient_id'] == patient_id]

    if patient_data.empty:
        print(f"Error: Patient ID not found in clinical data '{patient_id}'")
        sys.exit(1)

    # Convert to dict (take the first row)
    clinical_data = patient_data.iloc[0].to_dict()

    return clinical_data


def load_volumes(json_path):
    """
    Load volume data from a JSON file

    Parameters:
        json_path: str, path to the JSON file

    Returns:
        dict: volumes dictionary
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            volumes = json.load(f)
        return volumes
    except Exception as e:
        print(f"Error: Failed to read volumes data file {json_path}")
        print(f"Details: {str(e)}")
        sys.exit(1)


def validate_clinical_data_full(clinical_data):
    """
    Validate that clinical data required by the full model are present

    Parameters:
        clinical_data: dict, clinical data字典

    Returns:
        bool: whether the data are valid
    """
    required_fields = ['age', 'sex', 'wc', 'bsa', 'dbp', 'tg', 'hdl', 'fpg']

    for field in required_fields:
        if field not in clinical_data:
            print(f"Error: Missing field in clinical data '{field}'")
            return False

        value = clinical_data[field]
        if pd.isna(value) or value == '':
            print(f"Error: Field '{field}' is empty")
            return False

    return True


def validate_clinical_data_simplified(clinical_data):
    """
    Validate that clinical data required by the simplified model are present

    Parameters:
        clinical_data: dict, clinical data字典

    Returns:
        bool: whether the data are valid
    """
    required_fields = ['age', 'sex', 'bmi', 'bsa']

    for field in required_fields:
        if field not in clinical_data:
            print(f"Error: Missing field in clinical data '{field}'")
            return False

        value = clinical_data[field]
        if pd.isna(value) or value == '':
            print(f"Error: Field '{field}' is empty")
            return False

    return True


def assess_volume(actual_volume, lower_limit, upper_limit):
    """
    Assess whether the actual volume falls within the reference range

    Parameters:
        actual_volume: float, actual total volume
        lower_limit: float, 参考范围lower limit
        upper_limit: float, 参考范围upper limit

    Returns:
        str: assessment summary
    """
    if actual_volume < lower_limit:
        deviation = lower_limit - actual_volume
        percentage = (deviation / lower_limit) * 100
        return f"总肾上腺体积低于个性化参考范围lower limit {deviation:.2f} cm³ ({percentage:.1f}%)"
    elif actual_volume > upper_limit:
        deviation = actual_volume - upper_limit
        percentage = (deviation / upper_limit) * 100
        return f"总肾上腺体积高于个性化参考范围upper limit {deviation:.2f} cm³ ({percentage:.1f}%)"
    else:
        return "Total adrenal volume is within the personalized reference range"


def generate_report(patient_id, volumes, clinical_data, model_type, output_path):
    """
    Generate the final assessment report

    Parameters:
        patient_id: str, patient ID
        volumes: dict, volume data
        clinical_data: dict, clinical data
        model_type: str, model type ('full' or 'simplified')
        output_path: str, output report path
    """
    # Compute reference range based on model type
    if model_type == 'full':
        if not validate_clinical_data_full(clinical_data):
            print("Error: Clinical data required by the full model are incomplete")
            sys.exit(1)

        lower_limit, upper_limit = calculate_full_model_range(clinical_data)
        model_name = "Full-Indicator Model"

    elif model_type == 'simplified':
        if not validate_clinical_data_simplified(clinical_data):
            print("Error: Clinical data required by the simplified model are incomplete")
            sys.exit(1)

        lower_limit, upper_limit = calculate_simplified_model_range(clinical_data)
        model_name = "Simplified Indicator Model"

    else:
        print(f"Error: Unknown model type '{model_type}'，Please use 'full' or 'simplified'")
        sys.exit(1)

    # Get actual volume
    actual_total_volume = volumes.get('total_volume_cm3', 0)

    # Assess volume
    assessment = assess_volume(actual_total_volume, lower_limit, upper_limit)

    # Build report
    report = {
        "patient_id": patient_id,
        "actual_volumes_cm3": {
            "right": round(volumes.get('right_volume_cm3', 0), 2),
            "left": round(volumes.get('left_volume_cm3', 0), 2),
            "total": round(actual_total_volume, 2)
        },
        "personalized_reference_range_cm3": {
            "model_type": model_name,
            "total_volume_lower": round(lower_limit, 2),
            "total_volume_upper": round(upper_limit, 2)
        },
        "assessment": assessment,
        "clinical_data_used": {}
    }

    # Add clinical data used
    if model_type == 'full':
        report["clinical_data_used"] = {
            "age": clinical_data['age'],
            "sex": "Male" if clinical_data['sex'] == 1 else "Female",
            "waist_circumference_cm": clinical_data['wc'],
            "body_surface_area_m2": clinical_data['bsa'],
            "diastolic_blood_pressure_mmHg": clinical_data['dbp'],
            "triglycerides_mmol_L": clinical_data['tg'],
            "hdl_cholesterol_mmol_L": clinical_data['hdl'],
            "fasting_plasma_glucose_mmol_L": clinical_data['fpg']
        }
    else:
        report["clinical_data_used"] = {
            "age": clinical_data['age'],
            "sex": "Male" if clinical_data['sex'] == 1 else "Female",
            "bmi_kg_m2": clinical_data['bmi'],
            "body_surface_area_m2": clinical_data['bsa']
        }

    # Save report
    try:
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=4)

        print(f"\n✓ Assessment report generated: {output_path}")
        print(f"\n--- Assessment Summary ---")
        print(f"Patient ID: {patient_id}")
        print(f"Model used: {model_name}")
        print(f"Actual total volume: {actual_total_volume:.2f} cm³")
        print(f"Reference range: {lower_limit:.2f} - {upper_limit:.2f} cm³")
        print(f"Assessment: {assessment}")

    except Exception as e:
        print(f"Error: Failed to save report to {output_path}")
        print(f"Details: {str(e)}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='PAV-Net: Personalized Adrenal Volume Reference Range Checker',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Full model:
    python check_reference_range.py \\
        --clinical_data_path clinical_data.csv \\
        --patient_id Patient001 \\
        --volumes_json_path volumes/Patient001_volumes.json \\
        --model_type full \\
        --output_report_path reports/Patient001_report.json

  Simplified model:
    python check_reference_range.py \\
        --clinical_data_path clinical_data.csv \\
        --patient_id Patient001 \\
        --volumes_json_path volumes/Patient001_volumes.json \\
        --model_type simplified \\
        --output_report_path reports/Patient001_report.json
        """
    )

    parser.add_argument(
        '--clinical_data_path',
        type=str,
        required=True,
        help='Path to clinical data CSV file'
    )

    parser.add_argument(
        '--patient_id',
        type=str,
        required=True,
        help='Patient ID (must match patient_id in the CSV)'
    )

    parser.add_argument(
        '--volumes_json_path',
        type=str,
        required=True,
        help='Path to volumes JSON file (generated by calculate_volume.py)'
    )

    parser.add_argument(
        '--model_type',
        type=str,
        required=True,
        choices=['full', 'simplified'],
        help="Model type: 'full' (完整模型) 或 'simplified' (简化模型)"
    )

    parser.add_argument(
        '--output_report_path',
        type=str,
        required=True,
        help='Path to output report JSON file'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("PAV-Net: Personalized Adrenal Volume Reference Range Assessment")
    print("=" * 60)
    print(f"Patient ID: {args.patient_id}")
    print(f"Model type: {args.model_type}")
    print("-" * 60)

    # 加载临床数据
    print(f"Loading clinical data: {args.clinical_data_path}")
    clinical_data = load_clinical_data(args.clinical_data_path, args.patient_id)

    # 加载体积数据
    print(f"Loading volume data: {args.volumes_json_path}")
    volumes = load_volumes(args.volumes_json_path)

    # 生成报告
    print("Computing personalized reference range and generating report...")
    generate_report(
        args.patient_id,
        volumes,
        clinical_data,
        args.model_type,
        args.output_report_path
    )

    print("\nDone!")


if __name__ == '__main__':
    main()
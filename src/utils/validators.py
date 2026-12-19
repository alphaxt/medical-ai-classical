"""
Week 1: Patient Data Validators
Validates patient metrics (BMI, risk scores, lab values) using basic Python expressions.
"""

from typing import Dict, Union, Tuple


def calculate_bmi(weight_kg: float, height_m: float) -> float:
    """
    Calculate Body Mass Index from weight and height.
    
    Args:
        weight_kg: Patient weight in kilograms
        height_m: Patient height in meters
    
    Returns:
        BMI value (weight_kg / height_m²)
    
    Raises:
        ValueError: If weight or height is non-positive
    """
    if weight_kg <= 0 or height_m <= 0:
        raise ValueError("Weight and height must be positive values")
    
    bmi = weight_kg / (height_m ** 2)
    return bmi


def classify_bmi(bmi: float) -> str:
    """
    Classify BMI into medical categories.
    
    Args:
        bmi: Body Mass Index value
    
    Returns:
        Classification string: "Underweight", "Normal", "Overweight", or "Obese"
    """
    if bmi < 18.5:
        return "Underweight"
    elif 18.5 <= bmi < 25:
        return "Normal"
    elif 25 <= bmi < 30:
        return "Overweight"
    else:
        return "Obese"


def calculate_risk_score(age: int, 
                        systolic_bp: int, 
                        diastolic_bp: int,
                        cholesterol: int) -> float:
    """
    Calculate cardiovascular risk score based on age, BP, and cholesterol.
    Uses basic mathematical operations (operands: age, bp, chol; operators: +, *, /)
    
    Args:
        age: Patient age in years
        systolic_bp: Systolic blood pressure (mmHg)
        diastolic_bp: Diastolic blood pressure (mmHg)
        cholesterol: Total cholesterol (mg/dL)
    
    Returns:
        Risk score (0-100 scale)
    """
    if age < 0 or systolic_bp < 0 or diastolic_bp < 0 or cholesterol < 0:
        raise ValueError("All metrics must be non-negative")
    
    # Framingham-inspired simplified risk calculation
    age_factor = age * 0.1
    bp_factor = ((systolic_bp - 120) + (diastolic_bp - 80)) * 0.5
    chol_factor = (cholesterol - 200) * 0.1 if cholesterol > 200 else 0
    
    risk_score = age_factor + bp_factor + chol_factor
    return max(0, min(100, risk_score))  # Clamp to 0-100


def validate_patient_metrics(patient: Dict[str, Union[int, float, str]]) -> Tuple[bool, str]:
    """
    Validate patient metrics for clinical plausibility.
    
    Args:
        patient: Dictionary with keys {age, weight_kg, height_m, systolic_bp, diastolic_bp, temp_c}
    
    Returns:
        Tuple of (is_valid, message)
    """
    required_fields = ['age', 'weight_kg', 'height_m', 'systolic_bp', 'diastolic_bp', 'temp_c']
    
    # Check required fields
    if not all(field in patient for field in required_fields):
        return False, f"Missing required fields. Need: {required_fields}"
    
    # Validate age (0-150 years reasonable range)
    if not (0 <= patient['age'] <= 150):
        return False, f"Age {patient['age']} out of range [0, 150]"
    
    # Validate weight (0.5-500 kg reasonable range)
    if not (0.5 <= patient['weight_kg'] <= 500):
        return False, f"Weight {patient['weight_kg']} kg out of range [0.5, 500]"
    
    # Validate height (0.3-2.5 m reasonable range)
    if not (0.3 <= patient['height_m'] <= 2.5):
        return False, f"Height {patient['height_m']} m out of range [0.3, 2.5]"
    
    # Validate blood pressure
    if not (40 <= patient['systolic_bp'] <= 250):
        return False, f"Systolic BP {patient['systolic_bp']} out of range [40, 250]"
    
    if not (20 <= patient['diastolic_bp'] <= 150):
        return False, f"Diastolic BP {patient['diastolic_bp']} out of range [20, 150]"
    
    # Systolic should be >= diastolic
    if patient['systolic_bp'] < patient['diastolic_bp']:
        return False, f"Systolic BP ({patient['systolic_bp']}) < Diastolic BP ({patient['diastolic_bp']})"
    
    # Validate temperature (25-45°C reasonable range)
    if not (25 <= patient['temp_c'] <= 45):
        return False, f"Temperature {patient['temp_c']}°C out of range [25, 45]"
    
    return True, "All metrics valid"


def classify_blood_pressure(systolic: int, diastolic: int) -> str:
    """
    Classify blood pressure according to medical guidelines.
    
    Args:
        systolic: Systolic BP in mmHg
        diastolic: Diastolic BP in mmHg
    
    Returns:
        Classification string
    """
    if systolic < 120 and diastolic < 80:
        return "Normal"
    elif systolic < 130 and diastolic < 80:
        return "Elevated"
    elif systolic < 140 or diastolic < 90:
        return "Stage 1 Hypertension"
    elif systolic >= 140 or diastolic >= 90:
        return "Stage 2 Hypertension"
    else:
        return "Hypertensive Crisis"


def classify_fever(temp_c: float) -> str:
    """
    Classify body temperature.
    
    Args:
        temp_c: Temperature in Celsius
    
    Returns:
        Classification string
    """
    if temp_c < 36.1:
        return "Hypothermia"
    elif 36.1 <= temp_c < 37.2:
        return "Normal"
    elif 37.2 <= temp_c < 38.5:
        return "Mild Fever"
    elif 38.5 <= temp_c < 40:
        return "Moderate Fever"
    else:
        return "High Fever"

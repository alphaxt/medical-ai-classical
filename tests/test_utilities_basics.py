"""
Week 1 Basic Unit Tests
Verify validators, parsers, and decorators work correctly.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.validators import (
    calculate_bmi, classify_bmi,
    calculate_risk_score,
    validate_patient_metrics,
    classify_blood_pressure,
    classify_fever
)
from src.utils.parsers import (
    SymptomParser, PatientRecordParser,
    LabResultParser, MedicationParser
)


class TestBMICalculation:
    """Test BMI calculation and classification."""
    
    def test_bmi_normal_weight(self):
        """Test normal BMI calculation."""
        bmi = calculate_bmi(70, 1.75)  # weight=70kg, height=1.75m
        assert 22 < bmi < 23, f"Expected ~22.9, got {bmi}"
        assert classify_bmi(bmi) == "Normal"
    
    def test_bmi_overweight(self):
        """Test overweight classification."""
        bmi = calculate_bmi(85, 1.70)
        assert 29 < bmi < 30, f"Expected ~29.4, got {bmi}"
        assert classify_bmi(bmi) == "Overweight"
    
    def test_bmi_obese(self):
        """Test obese classification."""
        bmi = calculate_bmi(100, 1.70)
        assert bmi > 30
        assert classify_bmi(bmi) == "Obese"
    
    def test_bmi_invalid_input(self):
        """Test error handling for invalid inputs."""
        try:
            calculate_bmi(-70, 1.75)
            assert False, "Should raise ValueError"
        except ValueError:
            pass


class TestRiskScoring:
    """Test cardiovascular risk calculation."""
    
    def test_risk_score_low(self):
        """Test low-risk patient."""
        risk = calculate_risk_score(age=30, systolic_bp=120, diastolic_bp=80, cholesterol=180)
        assert 0 <= risk < 20, f"Expected low risk, got {risk}"
    
    def test_risk_score_high(self):
        """Test high-risk patient."""
        risk = calculate_risk_score(age=65, systolic_bp=160, diastolic_bp=100, cholesterol=280)
        assert risk > 40, f"Expected high risk, got {risk}"  # Actual risk ~44.5 for these params
    
    def test_risk_score_clamped(self):
        """Test that risk score is bounded 0-100."""
        risk = calculate_risk_score(age=100, systolic_bp=250, diastolic_bp=150, cholesterol=500)
        assert 0 <= risk <= 100, f"Risk outside bounds: {risk}"


class TestBloodPressure:
    """Test blood pressure classification."""
    
    def test_bp_normal(self):
        """Test normal BP classification."""
        bp_class = classify_blood_pressure(110, 70)
        assert bp_class == "Normal"
    
    def test_bp_elevated(self):
        """Test elevated BP classification."""
        bp_class = classify_blood_pressure(125, 75)
        assert bp_class == "Elevated"
    
    def test_bp_stage2_hypertension(self):
        """Test Stage 2 Hypertension."""
        bp_class = classify_blood_pressure(150, 95)
        assert bp_class == "Stage 2 Hypertension"


class TestTemperature:
    """Test temperature classification."""
    
    def test_temp_normal(self):
        """Test normal temperature."""
        temp_class = classify_fever(36.8)
        assert temp_class == "Normal"
    
    def test_temp_mild_fever(self):
        """Test mild fever."""
        temp_class = classify_fever(37.8)
        assert temp_class == "Mild Fever"
    
    def test_temp_high_fever(self):
        """Test high fever."""
        temp_class = classify_fever(40.5)
        assert temp_class == "High Fever"


class TestPatientValidation:
    """Test patient metrics validation."""
    
    def test_valid_patient(self):
        """Test valid patient passes validation."""
        patient = {
            'age': 45,
            'weight_kg': 80,
            'height_m': 1.75,
            'systolic_bp': 130,
            'diastolic_bp': 85,
            'temp_c': 37.0
        }
        is_valid, msg = validate_patient_metrics(patient)
        assert is_valid, msg
    
    def test_invalid_age(self):
        """Test invalid age raises error."""
        patient = {
            'age': 200,  # Out of range
            'weight_kg': 80,
            'height_m': 1.75,
            'systolic_bp': 130,
            'diastolic_bp': 85,
            'temp_c': 37.0
        }
        is_valid, msg = validate_patient_metrics(patient)
        assert not is_valid
        assert "Age" in msg
    
    def test_invalid_bp_relationship(self):
        """Test that systolic >= diastolic."""
        patient = {
            'age': 45,
            'weight_kg': 80,
            'height_m': 1.75,
            'systolic_bp': 100,
            'diastolic_bp': 120,  # Systolic < Diastolic (invalid)
            'temp_c': 37.0
        }
        is_valid, msg = validate_patient_metrics(patient)
        assert not is_valid


class TestSymptomParser:
    """Test symptom parsing."""
    
    def test_parse_single_symptom(self):
        """Test parsing single symptom."""
        recognized, unrecognized = SymptomParser.parse_symptom_input("fever")
        assert "fever" in recognized
        assert len(unrecognized) == 0
    
    def test_parse_multiple_symptoms(self):
        """Test parsing multiple comma-separated symptoms."""
        recognized, unrecognized = SymptomParser.parse_symptom_input("fever, cough, fatigue")
        assert len(recognized) == 3
        assert "fever" in recognized
        assert "cough" in recognized
        assert "fatigue" in recognized
    
    def test_parse_with_aliases(self):
        """Test symptom alias matching."""
        recognized, unrecognized = SymptomParser.parse_symptom_input("high temp")
        assert "fever" in recognized  # "high temp" is alias for fever
    
    def test_parse_unrecognized(self):
        """Test unrecognized symptom handling."""
        recognized, unrecognized = SymptomParser.parse_symptom_input("fever, xyz_symptom")
        assert "fever" in recognized
        assert "xyz_symptom" in unrecognized
    
    def test_symptom_code_conversion(self):
        """Test symptom to code conversion."""
        code = SymptomParser.symptom_to_code("fever")
        assert code == "SYM001"


class TestLabResultParser:
    """Test lab result parsing."""
    
    def test_parse_wbc(self):
        """Test white blood cell count parsing."""
        result = LabResultParser.parse_lab_result("WBC", 7.5)
        assert result['test_code'] == "WBC"
        assert result['value'] == 7.5
        assert result['status'] == "NORMAL"
    
    def test_parse_wbc_high(self):
        """Test elevated WBC."""
        result = LabResultParser.parse_lab_result("WBC", 15.0)
        assert result['status'] == "HIGH"
    
    def test_parse_wbc_low(self):
        """Test low WBC."""
        result = LabResultParser.parse_lab_result("WBC", 3.0)
        assert result['status'] == "LOW"
    
    def test_parse_lab_panel(self):
        """Test parsing multiple lab results."""
        panel = "WBC=8.5, RBC=4.8, Hgb=14.0"
        results = LabResultParser.parse_lab_panel(panel)
        assert len(results) == 3
        assert results[0]['test_code'] == "WBC"
        assert results[0]['value'] == 8.5


class TestMedicationParser:
    """Test medication parsing."""
    
    def test_parse_medication(self):
        """Test medication parsing."""
        med = MedicationParser.parse_medication("aspirin", 100)
        assert med['name'] == "aspirin"
        assert med['dose'] == 100
        assert med['code'] == "MED001"
        assert med['category'] == "NSAID"
    
    def test_parse_unknown_medication(self):
        """Test error on unknown medication."""
        try:
            MedicationParser.parse_medication("unknown_drug", 50)
            assert False, "Should raise ValueError"
        except ValueError:
            pass


if __name__ == "__main__":
    # Simple test runner
    import inspect
    
    test_classes = [
        TestBMICalculation,
        TestRiskScoring,
        TestBloodPressure,
        TestTemperature,
        TestPatientValidation,
        TestSymptomParser,
        TestLabResultParser,
        TestMedicationParser
    ]
    
    total_tests = 0
    passed_tests = 0
    
    for test_class in test_classes:
        print(f"\n{'=' * 60}")
        print(f"Running: {test_class.__name__}")
        print('=' * 60)
        
        instance = test_class()
        methods = [m for m in dir(instance) if m.startswith('test_')]
        
        for method_name in methods:
            total_tests += 1
            try:
                method = getattr(instance, method_name)
                method()
                print(f"  [PASS] {method_name}")
                passed_tests += 1
            except Exception as e:
                print(f"  [FAIL] {method_name}: {e}")
    
    print(f"\n{'=' * 60}")
    print(f"Results: {passed_tests}/{total_tests} tests passed")
    print('=' * 60)

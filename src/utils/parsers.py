"""
Week 3: Symptom Parsers and Data Parsers for Medical AI
Clean string processing, parsing patient records, and symptom extraction.
"""

from typing import Dict, List, Set, Tuple, Optional
import re


class SymptomParser:
    """Parser for extracting and validating symptoms from patient input."""
    
    # Medical symptom vocabulary
    SYMPTOM_VOCABULARY = {
        'fever': {'aliases': ['high temp', 'temperature', 'hot'], 'code': 'SYM001'},
        'cough': {'aliases': ['dry cough', 'wet cough', 'hacking'], 'code': 'SYM002'},
        'fatigue': {'aliases': ['tired', 'exhaustion', 'weakness'], 'code': 'SYM003'},
        'headache': {'aliases': ['head pain', 'migraine'], 'code': 'SYM004'},
        'chest_pain': {'aliases': ['chest discomfort', 'thoracic pain'], 'code': 'SYM005'},
        'shortness_breath': {'aliases': ['dyspnea', 'difficulty breathing', 'wheezing'], 'code': 'SYM006'},
        'nausea': {'aliases': ['feeling sick', 'queasy'], 'code': 'SYM007'},
        'vomiting': {'aliases': ['throwing up'], 'code': 'SYM008'},
        'diarrhea': {'aliases': ['loose stool', 'runs'], 'code': 'SYM009'},
        'rash': {'aliases': ['skin rash', 'irritation'], 'code': 'SYM010'},
    }
    
    @staticmethod
    def parse_symptom_input(user_input: str) -> Tuple[List[str], List[str]]:
        """
        Parse comma or slash-separated symptom input.
        
        Args:
            user_input: User's symptom description (e.g., "fever, cough, fatigue")
        
        Returns:
            Tuple of (recognized_symptoms, unrecognized_terms)
        """
        # Normalize: lowercase, strip whitespace
        normalized = user_input.lower().strip()
        
        # Split on common separators
        raw_symptoms = re.split(r'[,/;]', normalized)
        raw_symptoms = [s.strip() for s in raw_symptoms if s.strip()]
        
        recognized = []
        unrecognized = []
        
        for symptom in raw_symptoms:
            # Try exact match first
            if symptom in SymptomParser.SYMPTOM_VOCABULARY:
                recognized.append(symptom)
            # Try fuzzy match via aliases
            else:
                found = False
                for key, details in SymptomParser.SYMPTOM_VOCABULARY.items():
                    if symptom in details['aliases']:
                        recognized.append(key)
                        found = True
                        break
                if not found:
                    unrecognized.append(symptom)
        
        return recognized, unrecognized
    
    @staticmethod
    def symptom_to_code(symptom: str) -> Optional[str]:
        """Convert symptom name to standardized code."""
        if symptom in SymptomParser.SYMPTOM_VOCABULARY:
            return SymptomParser.SYMPTOM_VOCABULARY[symptom]['code']
        return None
    
    @staticmethod
    def code_to_symptom(code: str) -> Optional[str]:
        """Convert symptom code back to name."""
        for name, details in SymptomParser.SYMPTOM_VOCABULARY.items():
            if details['code'] == code:
                return name
        return None


class PatientRecordParser:
    """Parser for structured patient medical records."""
    
    @staticmethod
    def parse_csv_record(csv_line: str) -> Dict[str, str]:
        """
        Parse a CSV line into patient record.
        Format: ID,Name,Age,Gender,Symptoms,MedicalHistory,Allergies
        
        Args:
            csv_line: CSV formatted string
        
        Returns:
            Dictionary with patient data
        """
        fields = [f.strip() for f in csv_line.split(',')]
        
        if len(fields) < 7:
            raise ValueError(f"Expected 7 fields, got {len(fields)}")
        
        return {
            'id': fields[0],
            'name': fields[1],
            'age': fields[2],
            'gender': fields[3],
            'symptoms': fields[4],
            'medical_history': fields[5],
            'allergies': fields[6],
        }
    
    @staticmethod
    def parse_structured_record(data: Dict) -> Dict:
        """
        Normalize and validate structured patient record.
        
        Args:
            data: Dictionary with patient info
        
        Returns:
            Cleaned dictionary
        """
        required_fields = ['id', 'name', 'age', 'gender']
        
        # Check required fields
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Missing required field: {field}")
        
        # Clean strings
        cleaned = {k: str(v).strip() for k, v in data.items()}
        
        # Validate age is numeric
        try:
            age = int(cleaned['age'])
            if age < 0 or age > 150:
                raise ValueError(f"Age {age} out of valid range")
            cleaned['age'] = age
        except ValueError as e:
            raise ValueError(f"Invalid age: {cleaned['age']}") from e
        
        # Normalize gender
        gender = cleaned['gender'].lower()
        if gender not in ['male', 'female', 'm', 'f', 'other']:
            raise ValueError(f"Invalid gender: {gender}")
        cleaned['gender'] = gender
        
        return cleaned


class LabResultParser:
    """Parser for laboratory test results."""
    
    LAB_TESTS = {
        'WBC': {'full_name': 'White Blood Cell Count', 'unit': 'K/µL', 'normal_range': (4.5, 11.0)},
        'RBC': {'full_name': 'Red Blood Cell Count', 'unit': 'M/µL', 'normal_range': (4.5, 5.5)},
        'Hgb': {'full_name': 'Hemoglobin', 'unit': 'g/dL', 'normal_range': (13.5, 17.5)},
        'Hct': {'full_name': 'Hematocrit', 'unit': '%', 'normal_range': (40, 54)},
        'Plt': {'full_name': 'Platelet Count', 'unit': 'K/µL', 'normal_range': (150, 400)},
        'BUN': {'full_name': 'Blood Urea Nitrogen', 'unit': 'mg/dL', 'normal_range': (7, 20)},
        'Cr': {'full_name': 'Creatinine', 'unit': 'mg/dL', 'normal_range': (0.7, 1.3)},
        'Na': {'full_name': 'Sodium', 'unit': 'mEq/L', 'normal_range': (135, 145)},
        'K': {'full_name': 'Potassium', 'unit': 'mEq/L', 'normal_range': (3.5, 5.0)},
    }
    
    @staticmethod
    def parse_lab_result(test_code: str, value: float) -> Dict:
        """
        Parse a single lab result and classify it.
        
        Args:
            test_code: Test abbreviation (e.g., 'WBC')
            value: Numerical result value
        
        Returns:
            Dictionary with test info and classification
        """
        if test_code not in LabResultParser.LAB_TESTS:
            raise ValueError(f"Unknown test code: {test_code}")
        
        test_info = LabResultParser.LAB_TESTS[test_code]
        low, high = test_info['normal_range']
        
        if value < low:
            status = 'LOW'
        elif value > high:
            status = 'HIGH'
        else:
            status = 'NORMAL'
        
        return {
            'test_code': test_code,
            'test_name': test_info['full_name'],
            'value': value,
            'unit': test_info['unit'],
            'normal_range': test_info['normal_range'],
            'status': status,
        }
    
    @staticmethod
    def parse_lab_panel(panel_string: str) -> List[Dict]:
        """
        Parse multiple lab results from formatted string.
        Format: "WBC=7.5, RBC=4.8, Hgb=14.0"
        
        Args:
            panel_string: Comma-separated test=value pairs
        
        Returns:
            List of parsed lab results
        """
        results = []
        pairs = panel_string.split(',')
        
        for pair in pairs:
            test_code, value_str = pair.strip().split('=')
            test_code = test_code.strip()
            
            try:
                value = float(value_str.strip())
                result = LabResultParser.parse_lab_result(test_code, value)
                results.append(result)
            except ValueError as e:
                print(f"⚠ Could not parse lab result '{pair}': {e}")
        
        return results


class MedicationParser:
    """Parser for medication information."""
    
    MEDICATION_DATABASE = {
        'aspirin': {'code': 'MED001', 'category': 'NSAID', 'dose_unit': 'mg'},
        'ibuprofen': {'code': 'MED002', 'category': 'NSAID', 'dose_unit': 'mg'},
        'amoxicillin': {'code': 'MED003', 'category': 'Antibiotic', 'dose_unit': 'mg'},
        'lisinopril': {'code': 'MED004', 'category': 'ACE Inhibitor', 'dose_unit': 'mg'},
        'metformin': {'code': 'MED005', 'category': 'Antidiabetic', 'dose_unit': 'mg'},
    }
    
    @staticmethod
    def parse_medication(med_name: str, dose: float) -> Dict:
        """
        Parse medication with dose.
        
        Args:
            med_name: Medication name (lowercase)
            dose: Dose value
        
        Returns:
            Parsed medication dictionary
        """
        med_name_lower = med_name.lower().strip()
        
        if med_name_lower not in MedicationParser.MEDICATION_DATABASE:
            raise ValueError(f"Unknown medication: {med_name}")
        
        med_info = MedicationParser.MEDICATION_DATABASE[med_name_lower]
        
        return {
            'name': med_name_lower,
            'code': med_info['code'],
            'category': med_info['category'],
            'dose': dose,
            'dose_unit': med_info['dose_unit'],
        }


if __name__ == "__main__":
    # Demo parsers
    
    print("=" * 60)
    print("SYMPTOM PARSER DEMO")
    print("=" * 60)
    
    symptoms, unrecognized = SymptomParser.parse_symptom_input("fever, cough, feeling sick, unknown_symptom")
    print(f"Recognized: {symptoms}")
    print(f"Unrecognized: {unrecognized}\n")
    
    print("=" * 60)
    print("LAB RESULT PARSER DEMO")
    print("=" * 60)
    
    lab_panel = "WBC=8.5, RBC=4.2, Hgb=13.0"
    results = LabResultParser.parse_lab_panel(lab_panel)
    for result in results:
        print(f"{result['test_code']}: {result['value']} {result['unit']} [{result['status']}]")

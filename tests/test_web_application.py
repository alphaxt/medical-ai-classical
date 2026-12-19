from app import app


def test_homepage_serves_the_interactive_application():
    response = app.test_client().get('/')

    assert response.status_code == 200
    assert b'Patient profile' in response.data
    assert b'Diagnostic search' in response.data


def test_patient_diagnosis_and_guidance_workflow():
    client = app.test_client()
    patient = {
        'id': 'web-test-001',
        'name': 'Sample Patient',
        'age': 45,
        'gender': 'unspecified',
        'weight_kg': 70,
        'height_m': 1.7,
        'systolic_bp': 120,
        'diastolic_bp': 80,
        'temp_c': 37,
        'cholesterol': 190,
        'symptoms': ['fever', 'cough', 'fatigue'],
        'medical_history': [],
        'allergies': [],
    }

    registered = client.post('/api/patient/register', json=patient)
    assert registered.status_code == 201
    assert registered.json['metrics']['bmi'] > 0

    diagnosed = client.post('/api/diagnose', json={
        'patient_id': patient['id'],
        'symptoms': ['fever_cough_fatigue'],
        'strategy': 'astar',
    })
    assert diagnosed.status_code == 200
    assert diagnosed.json['success'] is True
    assert diagnosed.json['diagnostic_path']

    guidance = client.post('/api/treatment', json={
        'patient_id': patient['id'],
        'diagnosis': 'confirmed_pneumonia',
    })
    assert guidance.status_code == 200
    assert guidance.json['success'] is True
    assert guidance.json['recommended_treatments']

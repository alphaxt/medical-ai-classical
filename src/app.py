"""
Flask Web Application for Medical Diagnosis AI System
Wraps the diagnostic engine for web deployment
"""

import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, jsonify, request

app = Flask(__name__)

# Initialize systems - with better error handling
engine = None
cdss = None

try:
    from engine import DiagnosticEngine, PatientProfile, SearchStrategy
    from clinical_support import ClinicalDecisionSupport, RiskAssessment
    
    engine = DiagnosticEngine()
    cdss = ClinicalDecisionSupport()
    print("✓ Engine initialized successfully")
except Exception as e:
    print(f"⚠ Warning: Could not initialize engine: {e}")
    import traceback
    traceback.print_exc()


@app.route('/', methods=['GET'])
def home():
    """Home page with API documentation."""
    engine_status = "initialized" if engine else "not initialized"
    return jsonify({
        "status": "Medical AI System API Active",
        "version": "1.0.0",
        "engine_status": engine_status,
        "endpoints": {
            "GET /": "API documentation",
            "GET /api/status": "System health check",
            "GET /api/health": "Container health check",
            "POST /api/patient/register": "Register a new patient",
            "POST /api/diagnose": "Get diagnosis for a patient",
            "POST /api/treatment": "Get treatment recommendations",
        },
        "description": "Classical Medical AI System with 10+ AI algorithms"
    })


@app.route('/api/status', methods=['GET'])
def status():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "Medical AI Diagnostic Engine",
        "patients_registered": len(engine.patients),
        "algorithms_available": [s.value for s in SearchStrategy]
    })


@app.route('/api/patient/register', methods=['POST'])
def register_patient():
    """Register a new patient."""
    try:
        if not engine:
            return jsonify({"error": "Engine not initialized"}), 500
            
        data = request.get_json()
        
        # Validate required fields
        required_fields = [
            'id', 'name', 'age', 'gender', 'weight_kg', 'height_m',
            'systolic_bp', 'diastolic_bp', 'temp_c', 'cholesterol',
            'symptoms', 'medical_history', 'allergies'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        # Create patient profile
        patient = PatientProfile(
            id=data['id'],
            name=data['name'],
            age=int(data['age']),
            gender=data['gender'],
            weight_kg=float(data['weight_kg']),
            height_m=float(data['height_m']),
            systolic_bp=int(data['systolic_bp']),
            diastolic_bp=int(data['diastolic_bp']),
            temp_c=float(data['temp_c']),
            cholesterol=int(data['cholesterol']),
            symptoms=data['symptoms'],
            medical_history=data['medical_history'],
            allergies=data['allergies']
        )
        
        # Register patient
        success, msg = engine.register_patient(patient)
        
        if success:
            # Calculate metrics
            metrics = engine.calculate_patient_metrics(patient)
            return jsonify({
                "success": True,
                "message": msg,
                "patient_id": patient.id,
                "metrics": metrics
            }), 201
        else:
            return jsonify({
                "success": False,
                "error": msg
            }), 400
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/diagnose', methods=['POST'])
def diagnose():
    """Get diagnosis for a patient."""
    try:
        if not engine:
            return jsonify({"error": "Engine not initialized"}), 500
            
        data = request.get_json()
        
        if 'patient_id' not in data:
            return jsonify({"error": "Missing patient_id"}), 400
        
        if 'symptoms' not in data:
            return jsonify({"error": "Missing symptoms"}), 400
        
        patient_id = data['patient_id']
        symptoms = data['symptoms']
        strategy = data.get('strategy', 'astar')
        
        # Map strategy string to enum
        strategy_map = {
            'bfs': SearchStrategy.BFS,
            'ucs': SearchStrategy.UCS,
            'ids': SearchStrategy.IDS,
            'astar': SearchStrategy.ASTAR,
            'greedy': SearchStrategy.GREEDY,
        }
        
        strategy_enum = strategy_map.get(strategy, SearchStrategy.ASTAR)
        
        # Perform diagnosis
        diagnosis = engine.diagnose(patient_id, symptoms, strategy_enum)
        
        return jsonify({
            "success": True,
            "diagnosis": diagnosis.diagnosis,
            "confidence": diagnosis.confidence,
            "algorithm": diagnosis.algorithm,
            "nodes_expanded": diagnosis.nodes_expanded,
            "cost": diagnosis.cost,
            "reasoning": diagnosis.reasoning,
            "diagnostic_path": diagnosis.path
        }), 200
    
    except ValueError as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 404
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/treatment', methods=['POST'])
def treatment_recommendations():
    """Get treatment recommendations for a patient."""
    try:
        if not engine:
            return jsonify({"error": "Engine not initialized"}), 500
            
        data = request.get_json()
        
        if 'patient_id' not in data:
            return jsonify({"error": "Missing patient_id"}), 400
        
        patient_id = data['patient_id']
        diagnosis = data.get('diagnosis', 'confirmed_pneumonia')
        
        if patient_id not in engine.patients:
            return jsonify({
                "success": False,
                "error": f"Patient {patient_id} not found"
            }), 404
        
        patient_data = engine.patients[patient_id].to_dict()
        metrics = engine.calculate_patient_metrics(engine.patients[patient_id])
        patient_data['cardio_risk_score'] = metrics['risk_score']
        
        # Get clinical guidance
        guidance = cdss.generate_clinical_guidance(patient_data, diagnosis)
        
        return jsonify({
            "success": True,
            "diagnosis": guidance['diagnosis'],
            "recommended_treatments": guidance['recommended_treatments'][:3],
            "drug_interactions": guidance['drug_interactions'],
            "allergy_conflicts": guidance['allergy_conflicts'],
            "follow_up": guidance['follow_up'],
            "prognosis": guidance['prognosis']
        }), 200
    
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/api/health', methods=['GET'])
def health():
    """Kubernetes/container health check."""
    return jsonify({
        "status": "ok",
        "service": "medical-ai-classical"
    }), 200


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({
        "error": "Endpoint not found",
        "available_endpoints": [
            "GET /",
            "GET /api/status",
            "GET /api/health",
            "POST /api/patient/register",
            "POST /api/diagnose",
            "POST /api/treatment"
        ]
    }), 404


@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors."""
    return jsonify({
        "error": "Internal server error",
        "details": str(error)
    }), 500


if __name__ == '__main__':
    # Get port from environment variable or default to 5000
    import os
    port = int(os.environ.get('PORT', 5000))
    
    # Run Flask app
    app.run(
        host='0.0.0.0',  # Listen on all interfaces (required for Railway)
        port=port,
        debug=False  # Disable debug in production
    )

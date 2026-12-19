"""
Simple Flask Web App - Medical AI System
Minimal version to test deployment
"""
from flask import Flask, jsonify

app = Flask(__name__)

@app.route('/')
def home():
    return jsonify({
        "status": "success",
        "message": "Medical AI System API is running",
        "version": "1.0.0"
    })

@app.route('/api/health')
def health():
    return jsonify({"status": "ok"}), 200

@app.route('/api/status')
def status():
    return jsonify({
        "service": "Medical AI Classical",
        "status": "online",
        "endpoints": [
            "/",
            "/api/health",
            "/api/status"
        ]
    }), 200

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)

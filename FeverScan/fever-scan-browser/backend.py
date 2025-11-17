# backend.py
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import joblib
from datetime import datetime
import json
import os
from bson import ObjectId
from pymongo import MongoClient
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# MongoDB setup (optional - fallback to JSON file if not available)
try:
    client = MongoClient('mongodb://localhost:27017/')
    db = client['fever_scan']
    cases_collection = db['cases']
    print("✅ Connected to MongoDB")
except:
    cases_collection = None
    print("⚠️ MongoDB not available, using file storage")

class EnhancedFeverModel:
    def __init__(self):
        self.diseases = ['viral', 'dengue', 'malaria', 'typhoid', 'influenza', 'covid']
        self.symptoms = [
            'fever_duration', 'temp', 'headache', 'chills', 'body_pain', 
            'travel', 'platelet_count', 'cough', 'fatigue', 'rash', 
            'joint_pain', 'vomiting', 'diarrhea'
        ]
        
    def predict(self, features):
        # Enhanced model with more diseases
        weights = {
            'viral':    {'b': 0.2, 'd': -0.05, 't': -0.5, 'h': 0.2, 'c': -0.4, 'p': 0.1, 'tr': -0.2, 'pl': -0.4, 'co': 0.3, 'f': 0.2, 'r': -0.1, 'jp': -0.1, 'v': -0.1, 'di': -0.1},
            'dengue':   {'b': 0.0, 'd': 0.2, 't': 0.6, 'h': 0.4, 'c': 0.1, 'p': 0.4, 'tr': 0.2, 'pl': 1.2, 'co': -0.2, 'f': 0.3, 'r': 0.8, 'jp': 0.7, 'v': 0.2, 'di': 0.1},
            'malaria':  {'b': 0.0, 'd': 0.1, 't': 0.7, 'h': 0.1, 'c': 0.9, 'p': 0.2, 'tr': 0.6, 'pl': 0.3, 'co': -0.1, 'f': 0.4, 'r': 0.1, 'jp': 0.2, 'v': 0.3, 'di': 0.2},
            'typhoid':  {'b': 0.1, 'd': 0.4, 't': 0.8, 'h': 0.3, 'c': 0.2, 'p': 0.3, 'tr': 0.4, 'pl': 0.1, 'co': 0.1, 'f': 0.5, 'r': 0.1, 'jp': 0.1, 'v': 0.6, 'di': 0.7},
            'influenza': {'b': 0.1, 'd': 0.1, 't': 0.4, 'h': 0.8, 'c': 0.7, 'p': 0.6, 'tr': 0.1, 'pl': -0.1, 'co': 0.9, 'f': 0.8, 'r': -0.1, 'jp': 0.3, 'v': 0.2, 'di': 0.1},
            'covid':    {'b': 0.2, 'd': 0.3, 't': 0.5, 'h': 0.6, 'c': 0.4, 'p': 0.5, 'tr': 0.3, 'pl': 0.1, 'co': 0.8, 'f': 0.7, 'r': 0.1, 'jp': 0.2, 'v': 0.4, 'di': 0.3}
        }
        
        def softmax(arr):
            exp_arr = np.exp(arr - np.max(arr))
            return exp_arr / np.sum(exp_arr)
        
        # Feature mapping
        days = (features.get('fever_duration', 0) or 0) / 10
        temp = ((features.get('temp', 0) or 0) - 38) / 2
        headache = features.get('headache', 0) or 0
        chills = features.get('chills', 0) or 0
        body_pain = features.get('body_pain', 0) or 0
        travel = features.get('travel', 0) or 0
        platelets_low = (250000 - (features.get('platelet_count', 0) or 0)) / 100000
        cough = features.get('cough', 0) or 0
        fatigue = features.get('fatigue', 0) or 0
        rash = features.get('rash', 0) or 0
        joint_pain = features.get('joint_pain', 0) or 0
        vomiting = features.get('vomiting', 0) or 0
        diarrhea = features.get('diarrhea', 0) or 0
        
        def score(disease_weights):
            return (disease_weights['b'] + disease_weights['d'] * days + 
                    disease_weights['t'] * temp + disease_weights['h'] * headache + 
                    disease_weights['c'] * chills + disease_weights['p'] * body_pain + 
                    disease_weights['tr'] * travel + disease_weights['pl'] * platelets_low +
                    disease_weights['co'] * cough + disease_weights['f'] * fatigue +
                    disease_weights['r'] * rash + disease_weights['jp'] * joint_pain +
                    disease_weights['v'] * vomiting + disease_weights['di'] * diarrhea)
        
        logits = [score(weights[disease]) for disease in self.diseases]
        probs = softmax(logits)
        best_idx = np.argmax(probs)
        predicted = self.diseases[best_idx]
        
        # Feature contributions
        contribs = {}
        pred_weights = weights[predicted]
        contribs['fever_duration'] = pred_weights['d'] * days
        contribs['temperature'] = pred_weights['t'] * temp
        contribs['headache'] = pred_weights['h'] * headache
        contribs['chills'] = pred_weights['c'] * chills
        contribs['body_pain'] = pred_weights['p'] * body_pain
        contribs['travel'] = pred_weights['tr'] * travel
        contribs['platelet_count'] = pred_weights['pl'] * platelets_low * -1
        contribs['cough'] = pred_weights['co'] * cough
        contribs['fatigue'] = pred_weights['f'] * fatigue
        contribs['rash'] = pred_weights['r'] * rash
        contribs['joint_pain'] = pred_weights['jp'] * joint_pain
        contribs['vomiting'] = pred_weights['v'] * vomiting
        contribs['diarrhea'] = pred_weights['di'] * diarrhea
        
        return {
            'predicted': predicted,
            'confidence': float(probs[best_idx]),
            'probabilities': {self.diseases[i]: float(prob) for i, prob in enumerate(probs)},
            'contributions': contribs
        }

# Initialize model
model = EnhancedFeverModel()

@app.route('/')
def serve_frontend():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('.', path)

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        features = data.get('symptoms', {})
        
        # Add default values for missing features
        default_features = {
            'fever_duration': 3, 'temp': 38.5, 'headache': 0, 'chills': 0,
            'body_pain': 0, 'travel': 0, 'platelet_count': 250000,
            'cough': 0, 'fatigue': 0, 'rash': 0, 'joint_pain': 0,
            'vomiting': 0, 'diarrhea': 0
        }
        
        for key, value in default_features.items():
            if key not in features:
                features[key] = value
        
        # Get prediction
        result = model.predict(features)
        
        # Determine action plan
        action = get_action_plan(result['predicted'], result['confidence'])
        
        # Prepare response
        response = {
            'success': True,
            'prediction': result['predicted'],
            'confidence': result['confidence'],
            'probabilities': result['probabilities'],
            'contributions': result['contributions'],
            'action_plan': action,
            'risk_level': get_risk_level(result['predicted'], result['confidence'])
        }
        
        # Store case if patient info provided
        if data.get('patient_name') or data.get('doctor_name'):
            store_case(data, response)
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/cases', methods=['GET'])
def get_cases():
    try:
        if cases_collection:
            cases = list(cases_collection.find({}, {'_id': 0}).sort('timestamp', -1).limit(100))
        else:
            # Fallback to file storage
            try:
                with open('cases.json', 'r') as f:
                    cases = json.load(f)
            except:
                cases = []
        return jsonify({'success': True, 'cases': cases})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/cases/clear', methods=['DELETE'])
def clear_cases():
    try:
        if cases_collection:
            cases_collection.delete_many({})
        else:
            with open('cases.json', 'w') as f:
                json.dump([], f)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.json
        message = data.get('message', '').lower()
        
        responses = {
            'dengue': "🦟 **Dengue Fever**: Monitor platelet count daily, stay hydrated, avoid NSAIDs, and watch for warning signs like bleeding or severe abdominal pain. Seek immediate medical care if platelets drop below 100,000.",
            'malaria': "🌡️ **Malaria**: Requires blood test (Pf/Pv). Treatment depends on parasite type. Use antimalarials as prescribed, monitor for complications like cerebral malaria.",
            'viral': "🦠 **Viral Fever**: Rest, hydration, paracetamol for fever. Usually self-limiting in 3-7 days. Seek care if symptoms worsen or persist.",
            'typhoid': "💊 **Typhoid**: Requires antibiotic treatment. Monitor for intestinal complications. Maintain hydration and watch for rose spots or relative bradycardia.",
            'influenza': "🤧 **Influenza**: Antiviral medications if early, rest, fluids. Watch for secondary bacterial infections like pneumonia.",
            'covid': "🦠 **COVID-19**: Isolate, monitor oxygen saturation. Seek care if shortness of breath develops. Consider antiviral treatment if eligible.",
            'platelet': "📉 **Low Platelets**: Can indicate dengue, viral infections, or other conditions. Avoid aspirin/NSAIDs. Seek immediate care if <50,000 or bleeding occurs.",
            'travel': "🧳 **Travel History**: Important for diagnosing malaria, dengue, typhoid. Inform healthcare provider about recent travel destinations.",
            'default': "I can help with information about dengue, malaria, viral fever, typhoid, influenza, COVID-19, platelets, or travel-related illnesses. What would you like to know?"
        }
        
        response = responses['default']
        for key in responses:
            if key in message:
                response = responses[key]
                break
        
        return jsonify({'success': True, 'response': response})
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model': 'Enhanced Fever Diagnosis',
        'version': '2.0',
        'diseases': model.diseases
    })

def get_action_plan(prediction, confidence):
    plans = {
        'dengue': {
            'high': "🚨 CRITICAL: Immediate NS1 antigen test, daily CBC monitoring, strict hydration, avoid NSAIDs. Hospitalize if warning signs.",
            'medium': "⚠️ URGENT: Order CBC with platelet count, NS1 test, symptomatic care. Review in 24 hours.",
            'low': "📋 Monitor: Check platelets, hydrate, use paracetamol. Return if symptoms worsen."
        },
        'malaria': {
            'high': "🚨 CRITICAL: Immediate malaria blood test (Pf/Pv), start antimalarials based on results. Monitor for complications.",
            'medium': "⚠️ URGENT: Malaria rapid test, peripheral smear. Start empiric treatment if high suspicion.",
            'low': "📋 Consider: Malaria test if persistent fever, especially with travel history."
        },
        'typhoid': {
            'high': "🚨 CRITICAL: Blood culture, Widal test, start appropriate antibiotics. Monitor for complications.",
            'medium': "⚠️ URGENT: Typhoid serology, consider antibiotic therapy. Hydration and monitoring.",
            'low': "📋 Evaluate: Consider typhoid in differential if prolonged fever with GI symptoms."
        },
        'covid': {
            'high': "🦠 ISOLATE: COVID-19 test, isolate patient, monitor oxygen saturation. Antiviral if eligible.",
            'medium': "⚠️ TEST: COVID-19 testing recommended, isolate until results. Symptomatic management.",
            'low': "📋 Consider: COVID test if respiratory symptoms or exposure history."
        },
        'influenza': {
            'high': "🤧 TREAT: Consider antivirals if within 48h, symptomatic care. Watch for pneumonia.",
            'medium': "💊 MANAGE: Symptomatic treatment, rest, fluids. Antivirals if high risk.",
            'low': "📋 Supportive: Rest, hydration, antipyretics. Usually self-limiting."
        },
        'viral': {
            'high': "🦠 SUPPORTIVE: Rest, hydration, paracetamol. Symptomatic care. Usually resolves in 3-7 days.",
            'medium': "💤 HOME CARE: Adequate rest, fluids, fever control. Seek care if worsening.",
            'low': "🏠 SELF-CARE: Rest and hydration. Over-the-counter fever reducers as needed."
        }
    }
    
    confidence_level = 'high' if confidence > 0.7 else 'medium' if confidence > 0.5 else 'low'
    return plans.get(prediction, {}).get(confidence_level, "Consult healthcare provider for proper evaluation.")

def get_risk_level(prediction, confidence):
    high_risk = ['dengue', 'malaria', 'typhoid', 'covid']
    medium_risk = ['influenza']
    
    if prediction in high_risk and confidence > 0.6:
        return 'HIGH'
    elif prediction in medium_risk and confidence > 0.5:
        return 'MEDIUM'
    else:
        return 'LOW'

def store_case(patient_data, prediction_result):
    case = {
        'timestamp': datetime.now().isoformat(),
        'patient_name': patient_data.get('patient_name', 'Unknown'),
        'doctor_name': patient_data.get('doctor_name', 'Unknown'),
        'symptoms': patient_data.get('symptoms', {}),
        'prediction': prediction_result['prediction'],
        'confidence': prediction_result['confidence'],
        'risk_level': prediction_result['risk_level'],
        'action_plan': prediction_result['action_plan']
    }
    
    try:
        if cases_collection:
            cases_collection.insert_one(case)
        else:
            # File storage fallback
            try:
                with open('cases.json', 'r') as f:
                    cases = json.load(f)
            except:
                cases = []
            cases.append(case)
            with open('cases.json', 'w') as f:
                json.dump(cases, f, indent=2)
    except Exception as e:
        print(f"Error storing case: {e}")

if __name__ == '__main__':
    print("🚀 Starting Enhanced Fever Scan Pro Server...")
    print("🌐 http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
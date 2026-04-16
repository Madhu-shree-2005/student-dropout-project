from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

app = Flask(__name__)
CORS(app)

# Load the trained model and scaler
model = pickle.load(open('model/model.pkl', 'rb'))
scaler = pickle.load(open('model/scaler.pkl', 'rb'))

# Initialize label encoder for categorical variables
le = LabelEncoder()

# Fit the label encoder with the same data used during training
# We need to recreate the encoding from training data
training_data = pd.read_csv("data/student_dropout_risk_dataset_300_records.csv")
training_data = training_data.dropna()

categorical_cols = [
    "Gender",
    "Parental_Education_Level", 
    "Internet_Access",
    "Extracurricular_Activities"
]

# Fit label encoders for each categorical column
label_encoders = {}
for col in categorical_cols:
    le_temp = LabelEncoder()
    le_temp.fit(training_data[col])
    label_encoders[col] = le_temp

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.get_json()
        
        # Validate required fields
        required_fields = [
            'gender', 'age', 'attendance_pct', 'study_hours_per_week',
            'family_income', 'parental_education_level', 'internet_access',
            'extracurricular_activities', 'previous_backlogs', 'mental_stress_level',
            'travel_time_to_college_km'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Create DataFrame with input data
        input_data = pd.DataFrame({
            'Gender': [data['gender']],
            'Age': [float(data['age'])],
            'Attendance_pct': [float(data['attendance_pct'])],
            'Study_Hours_per_week': [float(data['study_hours_per_week'])],
            'Family_Income': [float(data['family_income'])],
            'Parental_Education_Level': [data['parental_education_level']],
            'Internet_Access': [data['internet_access']],
            'Extracurricular_Activities': [data['extracurricular_activities']],
            'Previous_Backlogs': [int(data['previous_backlogs'])],
            'Mental_Stress_Level': [int(data['mental_stress_level'])],
            'Travel_Time_to_College_km': [float(data['travel_time_to_college_km'])]
        })
        
        # Encode categorical variables
        for col in categorical_cols:
            if col in input_data.columns:
                input_data[col] = label_encoders[col].transform(input_data[col])
        
        # Scale features
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)
        
        # Interpret results
        dropout_risk = "Yes" if prediction[0] == 1 else "No"
        confidence = float(max(prediction_proba[0]) * 100)
        
        # Calculate risk level
        if prediction[0] == 1:
            if confidence >= 80:
                risk_level = "High"
            elif confidence >= 60:
                risk_level = "Medium"
            else:
                risk_level = "Low"
        else:
            risk_level = "No Risk"
        
        # Get feature importance (if available)
        feature_importance = {}
        if hasattr(model, 'feature_importances_'):
            feature_names = input_data.columns
            for i, feature in enumerate(feature_names):
                feature_importance[feature] = float(model.feature_importances_[i])
        
        # Sort feature importance by value
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
        
        response = {
            'prediction': dropout_risk,
            'confidence': round(confidence, 2),
            'risk_level': risk_level,
            'probability_dropout': float(prediction_proba[0][1] * 100),
            'probability_no_dropout': float(prediction_proba[0][0] * 100),
            'feature_importance': feature_importance,
            'input_data': data
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def analyze_dropout_risk(input_data, feature_importance):
    """Analyze key risk factors for student dropout"""
    risk_factors = []
    
    # Analyze each factor based on input data and feature importance
    if input_data['Attendance_pct'][0] < 70:
        risk_factors.append({
            'factor': 'Low Attendance',
            'severity': 'high',
            'description': f"Attendance rate of {input_data['Attendance_pct'][0]}% is significantly below the recommended 80% threshold.",
            'impact': 'Poor attendance is strongly correlated with academic disengagement and dropout risk.'
        })
    
    if input_data['Study_Hours_per_week'][0] < 10:
        risk_factors.append({
            'factor': 'Insufficient Study Time',
            'severity': 'medium',
            'description': f"Only {input_data['Study_Hours_per_week'][0]} study hours per week may be inadequate for academic success.",
            'impact': 'Limited study time can lead to poor academic performance and increased stress.'
        })
    
    if input_data['Mental_Stress_Level'][0] > 7:
        risk_factors.append({
            'factor': 'High Mental Stress',
            'severity': 'high',
            'description': f"Mental stress level of {input_data['Mental_Stress_Level'][0]}/10 indicates significant psychological burden.",
            'impact': 'High stress levels can severely impact academic performance and motivation.'
        })
    
    if input_data['Previous_Backlogs'][0] > 2:
        risk_factors.append({
            'factor': 'Academic Backlogs',
            'severity': 'high',
            'description': f"{input_data['Previous_Backlogs'][0]} previous backlogs suggest academic difficulties.",
            'impact': 'Accumulated backlogs can overwhelm students and increase dropout likelihood.'
        })
    
    if input_data['Family_Income'][0] < 30000:
        risk_factors.append({
            'factor': 'Financial Constraints',
            'severity': 'medium',
            'description': f"Family income of ${input_data['Family_Income'][0]} may create financial pressure.",
            'impact': 'Financial difficulties can force students to work more and study less.'
        })
    
    if input_data['Internet_Access'][0] == 'No':
        risk_factors.append({
            'factor': 'No Internet Access',
            'severity': 'medium',
            'description': 'Lack of internet access limits access to online learning resources.',
            'impact': 'Digital divide can hinder academic research and communication.'
        })
    
    if input_data['Travel_Time_to_College_km'][0] > 20:
        risk_factors.append({
            'factor': 'Long Commute Time',
            'severity': 'low',
            'description': f"{input_data['Travel_Time_to_College_km'][0]}km commute may be exhausting.",
            'impact': 'Long travel times can reduce study time and increase fatigue.'
        })
    
    return risk_factors

def generate_suggestions(risk_factors, student_data):
    """Generate personalized suggestions for the institution"""
    suggestions = []
    
    for risk in risk_factors:
        if risk['factor'] == 'Low Attendance':
            suggestions.extend([
                {
                    'category': 'Academic Support',
                    'priority': 'high',
                    'action': 'Implement attendance monitoring system with automated alerts',
                    'details': 'Send notifications to students and counselors when attendance drops below 75%'
                },
                {
                    'category': 'Counseling',
                    'priority': 'high',
                    'action': 'Schedule regular check-in meetings with academic advisors',
                    'details': 'Weekly meetings to identify and address attendance issues early'
                }
            ])
        
        elif risk['factor'] == 'Insufficient Study Time':
            suggestions.extend([
                {
                    'category': 'Time Management',
                    'priority': 'medium',
                    'action': 'Provide study skills workshops and time management training',
                    'details': 'Teach effective study techniques and schedule planning'
                },
                {
                    'category': 'Academic Support',
                    'priority': 'medium',
                    'action': 'Create peer study groups for difficult subjects',
                    'details': 'Collaborative learning environments to improve study efficiency'
                }
            ])
        
        elif risk['factor'] == 'High Mental Stress':
            suggestions.extend([
                {
                    'category': 'Mental Health',
                    'priority': 'high',
                    'action': 'Provide immediate access to counseling services',
                    'details': 'Offer free or subsidized mental health support and stress management programs'
                },
                {
                    'category': 'Wellness Programs',
                    'priority': 'medium',
                    'action': 'Implement mindfulness and stress reduction workshops',
                    'details': 'Regular sessions on meditation, yoga, and coping strategies'
                }
            ])
        
        elif risk['factor'] == 'Academic Backlogs':
            suggestions.extend([
                {
                    'category': 'Academic Support',
                    'priority': 'high',
                    'action': 'Create personalized academic recovery plans',
                    'details': 'Individualized study schedules and tutoring for backlog subjects'
                },
                {
                    'category': 'Flexible Learning',
                    'priority': 'medium',
                    'action': 'Offer extended deadlines and alternative assessment methods',
                    'details': 'Provide additional time and different ways to demonstrate knowledge'
                }
            ])
        
        elif risk['factor'] == 'Financial Constraints':
            suggestions.extend([
                {
                    'category': 'Financial Aid',
                    'priority': 'high',
                    'action': 'Connect with financial aid office for scholarship opportunities',
                    'details': 'Identify and apply for need-based scholarships and grants'
                },
                {
                    'category': 'Work-Study',
                    'priority': 'medium',
                    'action': 'Explore on-campus employment opportunities',
                    'details': 'Part-time jobs that accommodate class schedules'
                }
            ])
        
        elif risk['factor'] == 'No Internet Access':
            suggestions.extend([
                {
                    'category': 'Infrastructure',
                    'priority': 'medium',
                    'action': 'Provide on-campus computer lab access with extended hours',
                    'details': 'Ensure students have access to computers and internet on campus'
                },
                {
                    'category': 'Resources',
                    'priority': 'low',
                    'action': 'Offer offline study materials and resources',
                    'details': 'Printed materials and downloadable content for offline study'
                }
            ])
        
        elif risk['factor'] == 'Long Commute Time':
            suggestions.extend([
                {
                    'category': 'Logistics',
                    'priority': 'low',
                    'action': 'Explore hostel or accommodation options near campus',
                    'details': 'Information on affordable housing closer to campus'
                },
                {
                    'category': 'Scheduling',
                    'priority': 'low',
                    'action': 'Offer flexible class scheduling options',
                    'details': 'More compact schedules to reduce travel frequency'
                }
            ])
    
    # Remove duplicate suggestions and prioritize
    unique_suggestions = []
    seen_actions = set()
    
    for suggestion in suggestions:
        if suggestion['action'] not in seen_actions:
            unique_suggestions.append(suggestion)
            seen_actions.add(suggestion['action'])
    
    # Sort by priority
    priority_order = {'high': 0, 'medium': 1, 'low': 2}
    unique_suggestions.sort(key=lambda x: priority_order[x['priority']])
    
    return unique_suggestions[:8]  # Return top 8 suggestions

@app.route('/ai_assistant', methods=['POST'])
def ai_assistant():
    """AI Assistant endpoint for dropout analysis and suggestions"""
    try:
        # Get data from request
        data = request.get_json()
        
        # Validate required fields
        required_fields = [
            'gender', 'age', 'attendance_pct', 'study_hours_per_week',
            'family_income', 'parental_education_level', 'internet_access',
            'extracurricular_activities', 'previous_backlogs', 'mental_stress_level',
            'travel_time_to_college_km'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Create DataFrame with input data
        input_data = pd.DataFrame({
            'Gender': [data['gender']],
            'Age': [float(data['age'])],
            'Attendance_pct': [float(data['attendance_pct'])],
            'Study_Hours_per_week': [float(data['study_hours_per_week'])],
            'Family_Income': [float(data['family_income'])],
            'Parental_Education_Level': [data['parental_education_level']],
            'Internet_Access': [data['internet_access']],
            'Extracurricular_Activities': [data['extracurricular_activities']],
            'Previous_Backlogs': [int(data['previous_backlogs'])],
            'Mental_Stress_Level': [int(data['mental_stress_level'])],
            'Travel_Time_to_College_km': [float(data['travel_time_to_college_km'])]
        })
        
        # Encode categorical variables
        for col in categorical_cols:
            if col in input_data.columns:
                input_data[col] = label_encoders[col].transform(input_data[col])
        
        # Scale features
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)
        prediction_proba = model.predict_proba(input_scaled)
        
        # Get feature importance
        feature_importance = {}
        if hasattr(model, 'feature_importances_'):
            feature_names = input_data.columns
            for i, feature in enumerate(feature_names):
                feature_importance[feature] = float(model.feature_importances_[i])
        
        # Only provide analysis if dropout risk is predicted
        if prediction[0] == 1:
            # Decode categorical values for analysis
            analysis_data = input_data.copy()
            for col in categorical_cols:
                if col in analysis_data.columns:
                    analysis_data[col] = label_encoders[col].inverse_transform(analysis_data[col])
            
            # Analyze risk factors
            risk_factors = analyze_dropout_risk(analysis_data, feature_importance)
            
            # Generate suggestions
            suggestions = generate_suggestions(risk_factors, data)
            
            # Create comprehensive analysis
            analysis = {
                'dropout_risk': True,
                'confidence': float(max(prediction_proba[0]) * 100),
                'risk_factors': risk_factors,
                'suggestions': suggestions,
                'summary': {
                    'total_risk_factors': len(risk_factors),
                    'high_priority_factors': len([f for f in risk_factors if f['severity'] == 'high']),
                    'medium_priority_factors': len([f for f in risk_factors if f['severity'] == 'medium']),
                    'low_priority_factors': len([f for f in risk_factors if f['severity'] == 'low'])
                },
                'immediate_actions': [
                    'Schedule a meeting with the student to discuss concerns',
                    'Connect student with academic counseling services',
                    'Assess immediate academic and personal needs'
                ]
            }
        else:
            analysis = {
                'dropout_risk': False,
                'confidence': float(max(prediction_proba[0]) * 100),
                'message': 'Student shows low dropout risk. Continue monitoring and support.',
                'preventive_suggestions': [
                    {
                        'category': 'Academic Engagement',
                        'action': 'Encourage participation in extracurricular activities',
                        'details': 'Promote involvement in clubs, sports, or academic societies'
                    },
                    {
                        'category': 'Regular Check-ins',
                        'action': 'Maintain periodic academic advising sessions',
                        'details': 'Regular meetings to ensure continued academic success'
                    }
                ]
            }
        
        return jsonify(analysis)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'model_loaded': True})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
#!/usr/bin/env python3
"""
Demo Script for MLM Leadership Prediction
This script demonstrates how to use the trained model to predict leadership potential.
"""

import pandas as pd
import numpy as np
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class LeadershipPredictionDemo:
    def __init__(self, model_file='mlm_leadership_model.pkl'):
        self.model_file = model_file
        self.model_data = None
        self.model = None
        self.scaler = None
        self.feature_columns = None
        
    def load_model(self):
        """Load the trained model"""
        try:
            with open(self.model_file, 'rb') as f:
                self.model_data = pickle.load(f)
            
            self.model = self.model_data['model']
            self.scaler = self.model_data['scaler']
            self.feature_columns = self.model_data['feature_columns']
            
            print(f"Model loaded successfully!")
            print(f"Model type: {type(self.model).__name__}")
            print(f"Features: {len(self.feature_columns)}")
            return True
            
        except FileNotFoundError:
            print(f"Model file {self.model_file} not found.")
            print("Please train the model first using mlm_leadership_model.py")
            return False
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def create_sample_users(self):
        """Create sample users for demonstration"""
        print("\nCreating sample users for demonstration...")
        
        sample_users = [
            {
                'name': 'Carlos Mendoza',
                'plan': 'basic',
                'days_since_affiliation': 45,
                'points': 800,
                'affiliation_points': 300,
                'network_level': 1,
                'children_count': 2,
                'network_size': 8,
                'total_transactions': 5,
                'total_transaction_value': 75.0,
                'avg_transaction_value': 15.0,
                'total_affiliations': 3,
                'total_affiliation_value': 225.0,
                'avg_affiliation_value': 75.0,
                'affiliation_frequency': 0.067,
                'total_activations': 2,
                'total_activation_value': 150.0,
                'avg_activation_value': 75.0,
                'total_collects': 1,
                'total_collect_value': 50.0,
                'avg_collect_value': 50.0
            },
            {
                'name': 'Ana Rodríguez',
                'plan': 'pioneer',
                'days_since_affiliation': 120,
                'points': 2500,
                'affiliation_points': 800,
                'network_level': 2,
                'children_count': 8,
                'network_size': 25,
                'total_transactions': 18,
                'total_transaction_value': 450.0,
                'avg_transaction_value': 25.0,
                'total_affiliations': 12,
                'total_affiliation_value': 1200.0,
                'avg_affiliation_value': 100.0,
                'affiliation_frequency': 0.1,
                'total_activations': 8,
                'total_activation_value': 800.0,
                'avg_activation_value': 100.0,
                'total_collects': 5,
                'total_collect_value': 400.0,
                'avg_collect_value': 80.0
            },
            {
                'name': 'Luis Martínez',
                'plan': 'master',
                'days_since_affiliation': 300,
                'points': 5000,
                'affiliation_points': 1500,
                'network_level': 3,
                'children_count': 15,
                'network_size': 60,
                'total_transactions': 35,
                'total_transaction_value': 1200.0,
                'avg_transaction_value': 34.3,
                'total_affiliations': 25,
                'total_affiliation_value': 3000.0,
                'avg_affiliation_value': 120.0,
                'affiliation_frequency': 0.083,
                'total_activations': 20,
                'total_activation_value': 2500.0,
                'avg_activation_value': 125.0,
                'total_collects': 12,
                'total_collect_value': 1200.0,
                'avg_collect_value': 100.0
            },
            {
                'name': 'María García',
                'plan': 'basic',
                'days_since_affiliation': 15,
                'points': 200,
                'affiliation_points': 100,
                'network_level': 1,
                'children_count': 0,
                'network_size': 1,
                'total_transactions': 1,
                'total_transaction_value': 25.0,
                'avg_transaction_value': 25.0,
                'total_affiliations': 1,
                'total_affiliation_value': 75.0,
                'avg_affiliation_value': 75.0,
                'affiliation_frequency': 0.067,
                'total_activations': 1,
                'total_activation_value': 75.0,
                'avg_activation_value': 75.0,
                'total_collects': 0,
                'total_collect_value': 0.0,
                'avg_collect_value': 0.0
            }
        ]
        
        return sample_users
    
    def predict_leadership_potential(self, user_data):
        """Predict leadership potential for a user"""
        if not self.model or not self.scaler:
            print("Model not loaded. Please load the model first.")
            return None
        
        try:
            # Extract features in the correct order
            features = []
            for col in self.feature_columns:
                if col in user_data:
                    features.append(user_data[col])
                else:
                    print(f"Warning: Missing feature {col}, using 0")
                    features.append(0)
            
            # Scale features
            features_scaled = self.scaler.transform([features])
            
            # Make prediction
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            
            # Map prediction to label
            labels = {0: 'Low', 1: 'Medium', 2: 'High'}
            prediction_label = labels.get(prediction, 'Unknown')
            
            return {
                'prediction': prediction,
                'prediction_label': prediction_label,
                'probabilities': {
                    'Low': probabilities[0],
                    'Medium': probabilities[1],
                    'High': probabilities[2]
                }
            }
            
        except Exception as e:
            print(f"Error making prediction: {e}")
            return None
    
    def analyze_user_profile(self, user_data, prediction_result):
        """Analyze user profile and provide insights"""
        print(f"\n=== ANALYSIS FOR {user_data['name'].upper()} ===")
        
        # Basic profile
        print(f"Plan: {user_data['plan'].upper()}")
        print(f"Days since affiliation: {user_data['days_since_affiliation']}")
        print(f"Total points: {user_data['points']}")
        print(f"Network size: {user_data['network_size']} people")
        print(f"Children count: {user_data['children_count']}")
        
        # Activity metrics
        print(f"\nActivity Metrics:")
        print(f"  - Total transactions: {user_data['total_transactions']}")
        print(f"  - Total affiliations: {user_data['total_affiliations']}")
        print(f"  - Total activations: {user_data['total_activations']}")
        print(f"  - Total collects: {user_data['total_collects']}")
        
        # Prediction results
        if prediction_result:
            print(f"\nLeadership Prediction: {prediction_result['prediction_label']}")
            print(f"Confidence scores:")
            for level, prob in prediction_result['probabilities'].items():
                print(f"  - {level}: {prob:.1%}")
        
        # Recommendations
        print(f"\nRecommendations:")
        if prediction_result and prediction_result['prediction_label'] == 'High':
            print("  🎯 This user shows strong leadership potential!")
            print("  💡 Focus on advanced training and mentorship opportunities")
            print("  📈 Consider promoting to higher plan levels")
        elif prediction_result and prediction_result['prediction_label'] == 'Medium':
            print("  📊 This user shows moderate leadership potential")
            print("  💡 Provide additional training and support")
            print("  📈 Encourage network building activities")
        else:
            print("  📝 This user is in early stages")
            print("  💡 Focus on basic training and product knowledge")
            print("  📈 Set achievable goals and provide regular support")
    
    def run_demo(self):
        """Run the complete demonstration"""
        print("=== MLM Leadership Prediction Demo ===\n")
        
        # Load model
        if not self.load_model():
            return
        
        # Create sample users
        sample_users = self.create_sample_users()
        
        print(f"Created {len(sample_users)} sample users for demonstration")
        
        # Make predictions for each user
        for i, user in enumerate(sample_users, 1):
            print(f"\n{'='*60}")
            print(f"USER {i}: {user['name']}")
            print(f"{'='*60}")
            
            # Make prediction
            prediction = self.predict_leadership_potential(user)
            
            # Analyze profile
            self.analyze_user_profile(user, prediction)
        
        print(f"\n{'='*60}")
        print("DEMO COMPLETE")
        print(f"{'='*60}")
        print("\nThis demonstration shows how the ML model can:")
        print("1. Analyze user behavior patterns")
        print("2. Predict leadership potential")
        print("3. Provide actionable insights")
        print("4. Help identify future leaders early")
        
        print("\nTo use with real data:")
        print("1. Connect to your MongoDB database")
        print("2. Extract user data using mongodb_connector.py")
        print("3. Train the model with real data")
        print("4. Make predictions on new users")

def main():
    """Main function to run the demo"""
    demo = LeadershipPredictionDemo()
    demo.run_demo()

if __name__ == "__main__":
    main() 
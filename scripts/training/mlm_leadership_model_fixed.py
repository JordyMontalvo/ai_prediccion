#!/usr/bin/env python3

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import os

print("=== MLM Leadership Prediction - Modelo Corregido ===")

class MLMLeadershipPredictorFixed:
    def __init__(self):
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.results = {}
        
    def load_data(self, filename='mlm_features_varied.csv'):
        """Load the varied training data"""
        try:
            if os.path.exists(filename):
                self.data = pd.read_csv(filename)
                print(f"Data loaded successfully: {self.data.shape}")
                return True
            else:
                print(f"❌ File {filename} not found")
                return False
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def prepare_features(self):
        """Prepare features for training"""
        try:
            # Remove non-numeric columns
            feature_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
            feature_columns.remove('leadership_label')  # Remove target
            
            self.X = self.data[feature_columns]
            self.y = self.data['leadership_label']
            
            print(f"Features prepared: {len(feature_columns)} features, {len(self.X)} samples")
            print(f"Target distribution: {self.y.value_counts().to_dict()}")
            return True
        except Exception as e:
            print(f"❌ Error preparing features: {e}")
            return False
    
    def split_data(self):
        """Split data into training and testing sets"""
        try:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
            )
            print(f"Training set: {self.X_train.shape}")
            print(f"Testing set: {self.X_test.shape}")
            return True
        except Exception as e:
            print(f"❌ Error splitting data: {e}")
            return False
    
    def scale_features(self):
        """Scale features using StandardScaler"""
        try:
            self.X_train_scaled = self.scaler.fit_transform(self.X_train)
            self.X_test_scaled = self.scaler.transform(self.X_test)
            print("Features scaled successfully")
            return True
        except Exception as e:
            print(f"❌ Error scaling features: {e}")
            return False
    
    def train_models(self):
        """Train multiple ML models"""
        try:
            # Initialize models
            self.models = {
                'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(random_state=42),
                'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
                'SVM': SVC(random_state=42, probability=True)
            }
            
            print("Training models...")
            for name, model in self.models.items():
                print(f"Training {name}...")
                model.fit(self.X_train_scaled, self.y_train)
                y_pred = model.predict(self.X_test_scaled)
                
                # Calculate metrics
                accuracy = accuracy_score(self.y_test, y_pred)
                report = classification_report(self.y_test, y_pred, output_dict=True)
                
                self.results[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'predictions': y_pred,
                    'precision': report['weighted avg']['precision'],
                    'recall': report['weighted avg']['recall'],
                    'f1': report['weighted avg']['f1-score']
                }
                
                print(f"  {name} - Accuracy: {accuracy:.4f}, F1: {report['weighted avg']['f1-score']:.4f}")
            
            print("✅ All models trained successfully")
            return True
        except Exception as e:
            print(f"❌ Error training models: {e}")
            return False
    
    def select_best_model(self):
        """Select the best performing model"""
        try:
            best_model_name = max(self.results.keys(), key=lambda k: self.results[k]['f1'])
            self.best_model = self.results[best_model_name]['model']
            
            print(f"\n🏆 Best model: {best_model_name}")
            print(f"   Accuracy: {self.results[best_model_name]['accuracy']:.4f}")
            print(f"   F1-Score: {self.results[best_model_name]['f1']:.4f}")
            
            return best_model_name
        except Exception as e:
            print(f"❌ Error selecting best model: {e}")
            return None
    
    def save_model(self, filename='mlm_leadership_model.pkl'):
        """Save the trained model"""
        try:
            if self.best_model is not None:
                model_data = {
                    'model': self.best_model,
                    'scaler': self.scaler,
                    'feature_columns': self.X.columns.tolist(),
                    'results': self.results
                }
                
                with open(filename, 'wb') as f:
                    pickle.dump(model_data, f)
                
                print(f"✅ Model saved to {filename}")
                
                # Verify file was created
                if os.path.exists(filename):
                    size = os.path.getsize(filename)
                    print(f"✅ File verified, size: {size} bytes")
                else:
                    print("❌ File was not created")
                    
                return True
            else:
                print("❌ No trained model to save")
                return False
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            return False
    
    def show_results_summary(self):
        """Show summary of all model results"""
        print("\n=== MODEL RESULTS SUMMARY ===")
        for name, result in self.results.items():
            print(f"{name}:")
            print(f"  Accuracy: {result['accuracy']:.4f}")
            print(f"  Precision: {result['precision']:.4f}")
            print(f"  Recall: {result['recall']:.4f}")
            print(f"  F1-Score: {result['f1']:.4f}")
            print()

def main():
    """Main function to run the ML pipeline"""
    print("=== MLM Leadership Prediction - Pipeline Corregido ===\n")
    
    # Initialize predictor
    predictor = MLMLeadershipPredictorFixed()
    
    # Load data
    if not predictor.load_data():
        print("❌ Failed to load data")
        return
    
    # Prepare features
    if not predictor.prepare_features():
        print("❌ Failed to prepare features")
        return
    
    # Split data
    if not predictor.split_data():
        print("❌ Failed to split data")
        return
    
    # Scale features
    if not predictor.scale_features():
        print("❌ Failed to scale features")
        return
    
    # Train models
    if not predictor.train_models():
        print("❌ Failed to train models")
        return
    
    # Select best model
    best_model_name = predictor.select_best_model()
    if not best_model_name:
        print("❌ Failed to select best model")
        return
    
    # Show results summary
    predictor.show_results_summary()
    
    # Save model
    if predictor.save_model():
        print("\n🎉 Model training completed successfully!")
        print("The model is ready for making predictions!")
    else:
        print("\n❌ Failed to save model")

if __name__ == "__main__":
    main() 
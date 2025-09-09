#!/usr/bin/env python3
"""
MLM Leadership Prediction Model
This script trains and evaluates machine learning models to predict future leaders in MLM.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_fscore_support, roc_auc_score, roc_curve
)
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

class MLMLeadershipPredictor:
    def __init__(self, features_file='mlm_features.csv'):
        self.features_file = features_file
        self.data = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.feature_importance = None
        
    def load_data(self):
        """Load the features data"""
        try:
            self.data = pd.read_csv(self.features_file)
            print(f"Data loaded successfully: {self.data.shape}")
            return True
        except FileNotFoundError:
            print(f"Features file {self.features_file} not found.")
            print("Please run the data_analyzer.py first to generate features.")
            return False
    
    def prepare_features(self):
        """Prepare features for ML model"""
        print("Preparing features...")
        
        # Remove non-numeric columns and user_id
        feature_columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        feature_columns = [col for col in feature_columns if col not in ['user_id', 'leadership_score']]
        
        # Prepare X (features) and y (target)
        self.X = self.data[feature_columns].copy()
        self.y = self.data['leadership_label'].copy()
        
        # Handle missing values
        self.X = self.X.fillna(0)
        
        # Remove rows with missing target
        mask = ~self.y.isna()
        self.X = self.X[mask]
        self.y = self.y[mask]
        
        print(f"Features prepared: {self.X.shape[1]} features, {len(self.X)} samples")
        print(f"Target distribution: {self.y.value_counts().to_dict()}")
        
        return True
    
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        print("Splitting data...")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        print(f"Training set: {self.X_train.shape}")
        print(f"Testing set: {self.X_test.shape}")
        
        return True
    
    def scale_features(self):
        """Scale features using StandardScaler"""
        print("Scaling features...")
        
        # Fit scaler on training data
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("Features scaled successfully")
        return True
    
    def handle_imbalance(self, method='smote'):
        """Handle class imbalance in the dataset"""
        print(f"Handling class imbalance using {method}...")
        
        if method == 'smote':
            # Oversample minority classes
            smote = SMOTE(random_state=42, k_neighbors=2)
            self.X_train_balanced, self.y_train_balanced = smote.fit_resample(
                self.X_train_scaled, self.y_train
            )
        elif method == 'undersample':
            # Undersample majority classes
            rus = RandomUnderSampler(random_state=42)
            self.X_train_balanced, self.y_train_balanced = rus.fit_resample(
                self.X_train_scaled, self.y_train
            )
        else:
            # No balancing
            self.X_train_balanced = self.X_train_scaled
            self.y_train_balanced = self.y_train
        
        print(f"Balanced training set: {self.X_train_balanced.shape}")
        print(f"Balanced target distribution: {pd.Series(self.y_train_balanced).value_counts().to_dict()}")
        
        return True
    
    def train_models(self):
        """Train multiple ML models"""
        print("Training models...")
        
        # Define models
        self.models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100, random_state=42, n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100, random_state=42
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100, random_state=42, eval_metric='mlogloss'
            ),
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=100, random_state=42, verbose=-1
            ),
            'Logistic Regression': LogisticRegression(
                random_state=42, max_iter=1000, multi_class='multinomial'
            ),
            'SVM': SVC(
                random_state=42, probability=True, kernel='rbf'
            )
        }
        
        # Train each model
        for name, model in self.models.items():
            print(f"Training {name}...")
            try:
                model.fit(self.X_train_balanced, self.y_train_balanced)
                print(f"{name} trained successfully")
            except Exception as e:
                print(f"Error training {name}: {e}")
                self.models[name] = None
        
        # Remove failed models
        self.models = {k: v for k, v in self.models.items() if v is not None}
        
        print(f"Models trained: {len(self.models)}")
        return True
    
    def evaluate_models(self):
        """Evaluate all trained models"""
        print("Evaluating models...")
        
        results = {}
        
        for name, model in self.models.items():
            if model is None:
                continue
                
            print(f"\n--- {name} ---")
            
            # Make predictions
            y_pred = model.predict(self.X_test_scaled)
            y_pred_proba = model.predict_proba(self.X_test_scaled) if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(
                self.y_test, y_pred, average='weighted'
            )
            
            # ROC AUC for multiclass
            if y_pred_proba is not None:
                try:
                    roc_auc = roc_auc_score(
                        self.y_test, y_pred_proba, multi_class='ovr'
                    )
                except:
                    roc_auc = None
            else:
                roc_auc = None
            
            # Store results
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            # Print metrics
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall: {recall:.4f}")
            print(f"F1-Score: {f1:.4f}")
            if roc_auc:
                print(f"ROC AUC: {roc_auc:.4f}")
            
            # Classification report
            print("\nClassification Report:")
            print(classification_report(self.y_test, y_pred))
            
            # Confusion matrix
            cm = confusion_matrix(self.y_test, y_pred)
            print("Confusion Matrix:")
            print(cm)
        
        self.results = results
        return results
    
    def select_best_model(self):
        """Select the best performing model based on F1-score"""
        print("\nSelecting best model...")
        
        best_score = 0
        best_model_name = None
        
        for name, metrics in self.results.items():
            if metrics['f1'] > best_score:
                best_score = metrics['f1']
                best_model_name = name
        
        if best_model_name:
            self.best_model = self.models[best_model_name]
            print(f"Best model: {best_model_name} (F1-Score: {best_score:.4f})")
            
            # Get feature importance if available
            if hasattr(self.best_model, 'feature_importances_'):
                self.feature_importance = pd.DataFrame({
                    'feature': self.X.columns,
                    'importance': self.best_model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                print("\nTop 10 Most Important Features:")
                print(self.feature_importance.head(10))
        
        return best_model_name
    
    def hyperparameter_tuning(self, model_name='Random Forest'):
        """Perform hyperparameter tuning on the best model"""
        print(f"\nPerforming hyperparameter tuning for {model_name}...")
        
        if model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            model = RandomForestClassifier(random_state=42, n_jobs=-1)
            
        elif model_name == 'XGBoost':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.3],
                'subsample': [0.8, 0.9, 1.0]
            }
            model = xgb.XGBClassifier(random_state=42, eval_metric='mlogloss')
            
        elif model_name == 'LightGBM':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.3],
                'num_leaves': [31, 62, 127]
            }
            model = lgb.LGBMClassifier(random_state=42, verbose=-1)
            
        else:
            print(f"Hyperparameter tuning not implemented for {model_name}")
            return None
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            model, param_grid, cv=5, scoring='f1_weighted', n_jobs=-1, verbose=1
        )
        
        grid_search.fit(self.X_train_balanced, self.y_train_balanced)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        
        # Update the best model
        self.best_model = grid_search.best_estimator_
        self.models[f"{model_name} (Tuned)"] = self.best_model
        
        return grid_search.best_estimator_
    
    def predict_new_user(self, user_features):
        """Predict leadership potential for a new user"""
        if self.best_model is None:
            print("No trained model available. Please train models first.")
            return None
        
        # Ensure features match training data
        if len(user_features) != len(self.X.columns):
            print(f"Expected {len(self.X.columns)} features, got {len(user_features)}")
            return None
        
        # Scale features
        user_features_scaled = self.scaler.transform([user_features])
        
        # Make prediction
        prediction = self.best_model.predict(user_features_scaled)[0]
        probabilities = self.best_model.predict_proba(user_features_scaled)[0]
        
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
    
    def plot_results(self):
        """Plot model comparison and feature importance"""
        print("Creating visualizations...")
        
        # Model comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Accuracy comparison
        model_names = list(self.results.keys())
        accuracies = [self.results[name]['accuracy'] for name in model_names]
        
        axes[0, 0].bar(model_names, accuracies, color='skyblue')
        axes[0, 0].set_title('Model Accuracy Comparison')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # F1-Score comparison
        f1_scores = [self.results[name]['f1'] for name in model_names]
        axes[0, 1].bar(model_names, f1_scores, color='lightgreen')
        axes[0, 1].set_title('Model F1-Score Comparison')
        axes[0, 1].set_ylabel('F1-Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Feature importance (if available)
        if self.feature_importance is not None:
            top_features = self.feature_importance.head(10)
            axes[1, 0].barh(range(len(top_features)), top_features['importance'])
            axes[1, 0].set_yticks(range(len(top_features)))
            axes[1, 0].set_yticklabels(top_features['feature'])
            axes[1, 0].set_title('Top 10 Feature Importance')
            axes[1, 0].set_xlabel('Importance')
        
        # Confusion matrix for best model
        if self.best_model is not None:
            best_model_name = [k for k, v in self.models.items() if v == self.best_model][0]
            y_pred = self.results[best_model_name]['predictions']
            cm = confusion_matrix(self.y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
            axes[1, 1].set_title(f'Confusion Matrix - {best_model_name}')
            axes[1, 1].set_xlabel('Predicted')
            axes[1, 1].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('mlm_model_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualizations saved as 'mlm_model_results.png'")
    
    def save_model(self, filename='mlm_leadership_model.pkl'):
        """Save the trained model"""
        if self.best_model is not None:
            import pickle
            with open(filename, 'wb') as f:
                pickle.dump({
                    'model': self.best_model,
                    'scaler': self.scaler,
                    'feature_columns': self.X.columns.tolist(),
                    'results': self.results
                }, f)
            print(f"Model saved to {filename}")
        else:
            print("No trained model to save")

def main():
    """Main function to run the ML pipeline"""
    print("=== MLM Leadership Prediction - ML Model ===\n")
    
    # Initialize predictor
    predictor = MLMLeadershipPredictor()
    
    # Load data
    if not predictor.load_data():
        return
    
    # Prepare features
    if not predictor.prepare_features():
        return
    
    # Split data
    if not predictor.split_data():
        return
    
    # Scale features
    if not predictor.scale_features():
        return
    
    # Handle class imbalance
    if not predictor.handle_imbalance():
        return
    
    # Train models
    if not predictor.train_models():
        return
    
    # Evaluate models
    results = predictor.evaluate_models()
    
    # Select best model
    best_model_name = predictor.select_best_model()
    
    # Hyperparameter tuning (optional)
    if best_model_name in ['Random Forest', 'XGBoost', 'LightGBM']:
        predictor.hyperparameter_tuning(best_model_name)
    
    # Plot results
    predictor.plot_results()
    
    # Save model
    predictor.save_model()
    
    print("\n=== ML Pipeline Complete ===")
    print("The model is ready for making predictions on new users!")

if __name__ == "__main__":
    main() 
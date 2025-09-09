#!/usr/bin/env python3
"""
Retrain MLM Leadership Model with Real MongoDB Data
This script extracts real data from MongoDB and retrains the model.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle
import warnings
warnings.filterwarnings('ignore')

from mongodb_connector import MongoDBConnector
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

class RealDataMLMTrainer:
    def __init__(self):
        self.connector = MongoDBConnector()
        self.data = {}
        self.features_df = None
        self.model = None
        self.scaler = None
        
    def extract_real_data(self):
        """Extract real data from MongoDB"""
        print("🔍 Extrayendo datos reales de MongoDB...")
        
        if not self.connector.connect():
            print("❌ Error conectando a MongoDB")
            return False
            
        # Extract all collections
        self.data = self.connector.extract_all_data()
        
        if not self.data:
            print("❌ No se pudieron extraer datos")
            return False
            
        print(f"✅ Datos extraídos: {len(self.data)} colecciones")
        return True
    
    def create_features_from_real_data(self):
        """Create features from real MongoDB data"""
        print("🔧 Creando features desde datos reales...")
        
        features = []
        
        for user_id in self.data['users']['id'].unique():
            user = self.data['users'][self.data['users']['id'] == user_id].iloc[0]
            
            # Get related data
            user_affiliations = self.data['affiliations'][self.data['affiliations']['userId'] == user_id]
            user_transactions = self.data['transactions'][self.data['transactions']['user_id'] == user_id]
            user_activations = self.data['activations'][self.data['activations']['userId'] == user_id]
            user_collects = self.data['collects'][self.data['collects']['userId'] == user_id]
            user_tree = self.data['tree'][self.data['tree']['id'] == user_id]
            
            # Calculate features
            user_features = self._calculate_user_features(
                user, user_affiliations, user_transactions, 
                user_activations, user_collects, user_tree
            )
            
            features.append(user_features)
        
        self.features_df = pd.DataFrame(features)
        print(f"✅ Features creadas: {len(self.features_df)} usuarios")
        return True
    
    def _calculate_user_features(self, user, affiliations, transactions, activations, collects, tree):
        """Calculate features for a single user"""
        features = {}
        
        # Basic user features
        features['user_id'] = user['id']
        features['plan_level'] = self._get_plan_level(user.get('plan', 'basic'))
        features['days_since_affiliation'] = self._calculate_days_since_affiliation(user)
        features['points'] = float(user.get('points', 0))
        features['affiliation_points'] = float(user.get('affiliation_points', 0))
        
        # Network features
        if not tree.empty:
            tree_data = tree.iloc[0]
            features['network_level'] = self._calculate_network_level(tree_data)
            features['children_count'] = len(tree_data.get('childs', []))
            features['network_size'] = tree_data.get('network_size', 1)
        else:
            features['network_level'] = 1
            features['children_count'] = 0
            features['network_size'] = 1
        
        # Transaction features
        features['total_transactions'] = len(transactions)
        features['total_transaction_value'] = transactions['value'].sum() if not transactions.empty else 0
        features['avg_transaction_value'] = transactions['value'].mean() if not transactions.empty else 0
        
        # Affiliation features
        features['total_affiliations'] = len(affiliations)
        features['total_affiliation_value'] = affiliations['price'].sum() if not affiliations.empty else 0
        features['avg_affiliation_value'] = affiliations['price'].mean() if not affiliations.empty else 0
        features['affiliation_frequency'] = len(affiliations) / max(features['days_since_affiliation'], 1)
        
        # Activation features
        features['total_activations'] = len(activations)
        features['total_activation_value'] = activations['total'].sum() if not activations.empty else 0
        features['avg_activation_value'] = activations['total'].mean() if not activations.empty else 0
        
        # Collect features
        features['total_collects'] = len(collects)
        features['total_collect_value'] = collects['amount'].sum() if not collects.empty else 0
        features['avg_collect_value'] = collects['amount'].mean() if not collects.empty else 0
        
        # Calculated scores
        features['engagement_score'] = self._calculate_engagement_score(features)
        features['growth_potential'] = self._calculate_growth_potential(features)
        features['leadership_score'] = self._calculate_leadership_score(features)
        
        return features
    
    def _get_plan_level(self, plan):
        """Convert plan to numeric level"""
        plan_levels = {
            'basic': 1,
            'pioneer': 2,
            'master': 3,
            'diamond': 4,
            'crown': 5
        }
        return plan_levels.get(plan.lower(), 1)
    
    def _calculate_days_since_affiliation(self, user):
        """Calculate days since affiliation"""
        try:
            affiliation_date = pd.to_datetime(user.get('affiliation_date', user.get('date')))
            return (datetime.now() - affiliation_date).days
        except:
            return 30  # Default
    
    def _calculate_network_level(self, tree_data):
        """Calculate network level"""
        network_size = tree_data.get('network_size', 1)
        if network_size > 50:
            return 4
        elif network_size > 20:
            return 3
        elif network_size > 10:
            return 2
        else:
            return 1
    
    def _calculate_engagement_score(self, features):
        """Calculate engagement score"""
        score = 0
        score += features['children_count'] * 10
        score += features['network_size'] * 2
        score += features['total_transactions'] * 5
        score += features['total_transaction_value'] * 0.1
        score += features['total_affiliations'] * 8
        score += features['affiliation_frequency'] * 100
        score += features['total_activations'] * 6
        return score
    
    def _calculate_growth_potential(self, features):
        """Calculate growth potential"""
        potential = 0
        if features['network_size'] < 10:
            potential += 50
        elif features['network_size'] < 50:
            potential += 30
        else:
            potential += 10
        
        if features['total_transactions'] < 5:
            potential += 40
        elif features['total_transactions'] < 20:
            potential += 25
        else:
            potential += 10
        
        if features['plan_level'] < 3:
            potential += 30
        else:
            potential += 10
        
        return potential
    
    def _calculate_leadership_score(self, features):
        """Calculate leadership score"""
        score = 0
        
        # Network leadership
        if features['network_size'] >= 20:
            score += 30
        elif features['network_size'] >= 10:
            score += 20
        elif features['network_size'] >= 5:
            score += 10
        
        # Transaction leadership
        if features['total_transactions'] >= 15:
            score += 25
        elif features['total_transactions'] >= 8:
            score += 15
        elif features['total_transactions'] >= 3:
            score += 5
        
        # Affiliation leadership
        if features['total_affiliations'] >= 10:
            score += 20
        elif features['total_affiliations'] >= 5:
            score += 12
        elif features['total_affiliations'] >= 2:
            score += 5
        
        # Plan leadership
        if features['plan_level'] >= 4:
            score += 15
        elif features['plan_level'] >= 3:
            score += 10
        elif features['plan_level'] >= 2:
            score += 5
        
        # Engagement leadership
        if features['engagement_score'] >= 500:
            score += 10
        elif features['engagement_score'] >= 200:
            score += 5
        
        return score
    
    def create_leadership_labels(self):
        """Create leadership labels based on real data"""
        print("🏷️ Creando etiquetas de liderazgo...")
        
        leadership_scores = []
        for _, user in self.features_df.iterrows():
            score = user['leadership_score']
            leadership_scores.append(score)
        
        # Create labels based on score distribution with better thresholds
        scores = np.array(leadership_scores)
        
        # Use more realistic thresholds based on actual score distribution
        print(f"📊 Estadísticas de scores:")
        print(f"   Min: {scores.min():.1f}")
        print(f"   Max: {scores.max():.1f}")
        print(f"   Mean: {scores.mean():.1f}")
        print(f"   Std: {scores.std():.1f}")
        
        # Create more balanced distribution
        q25 = np.percentile(scores, 25)
        q75 = np.percentile(scores, 75)
        
        labels = []
        for score in leadership_scores:
            if score >= q75:
                labels.append(2)  # Alto
            elif score >= q25:
                labels.append(1)  # Medio
            else:
                labels.append(0)  # Bajo
        
        self.features_df['leadership_label'] = labels
        
        # Show distribution
        print(f"📊 Distribución de clases:")
        print(f"   Bajo: {labels.count(0)} usuarios")
        print(f"   Medio: {labels.count(1)} usuarios")
        print(f"   Alto: {labels.count(2)} usuarios")
        
        return True
    
    def train_model(self):
        """Train the model with real data"""
        print("🤖 Entrenando modelo con datos reales...")
        
        # Prepare features
        feature_columns = [col for col in self.features_df.columns 
                          if col not in ['user_id', 'leadership_label']]
        
        X = self.features_df[feature_columns]
        y = self.features_df['leadership_label']
        
        # Handle NaN values
        print("🔧 Limpiando datos NaN...")
        X = X.fillna(0)  # Replace NaN with 0
        
        # Check for infinite values
        X = X.replace([np.inf, -np.inf], 0)
        
        print(f"✅ Datos limpios: {X.shape}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train multiple models
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        best_model = None
        best_score = 0
        
        for name, model in models.items():
            print(f"   Entrenando {name}...")
            model.fit(X_train_scaled, y_train)
            
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            
            print(f"   {name} - Accuracy: {accuracy:.3f}, F1: {f1:.3f}")
            
            if f1 > best_score:
                best_score = f1
                best_model = model
        
        self.model = best_model
        
        # Final evaluation
        y_pred_final = self.model.predict(X_test_scaled)
        print(f"\n📊 EVALUACIÓN FINAL:")
        print(f"   Accuracy: {accuracy_score(y_test, y_pred_final):.3f}")
        print(f"   F1-Score: {f1_score(y_test, y_pred_final, average='weighted'):.3f}")
        print(f"   Mejor modelo: {type(self.model).__name__}")
        
        # Show classification report
        print(f"\n📋 REPORTE DE CLASIFICACIÓN:")
        unique_classes = sorted(y_test.unique())
        target_names = ['Bajo', 'Medio', 'Alto']
        available_names = [target_names[i] for i in unique_classes]
        print(classification_report(y_test, y_pred_final, target_names=available_names))
        
        return True
    
    def save_model(self):
        """Save the trained model"""
        print("💾 Guardando modelo...")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': [col for col in self.features_df.columns 
                               if col not in ['user_id', 'leadership_label']],
            'training_date': datetime.now().isoformat(),
            'data_summary': {
                'total_users': len(self.features_df),
                'features_count': len(self.features_df.columns) - 2,
                'class_distribution': self.features_df['leadership_label'].value_counts().to_dict()
            }
        }
        
        with open('mlm_leadership_model_real_data.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save features to CSV
        self.features_df.to_csv('mlm_features_real_data.csv', index=False)
        
        print("✅ Modelo guardado como 'mlm_leadership_model_real_data.pkl'")
        print("✅ Features guardadas como 'mlm_features_real_data.csv'")
        
        return True
    
    def run_complete_training(self):
        """Run complete training pipeline"""
        print("🚀 INICIANDO ENTRENAMIENTO CON DATOS REALES")
        print("=" * 50)
        
        # Step 1: Extract data
        if not self.extract_real_data():
            return False
        
        # Step 2: Create features
        if not self.create_features_from_real_data():
            return False
        
        # Step 3: Create labels
        if not self.create_leadership_labels():
            return False
        
        # Step 4: Train model
        if not self.train_model():
            return False
        
        # Step 5: Save model
        if not self.save_model():
            return False
        
        print("\n🎉 ENTRENAMIENTO COMPLETADO EXITOSAMENTE!")
        print("=" * 50)
        return True

def main():
    """Main function"""
    trainer = RealDataMLMTrainer()
    trainer.run_complete_training()

if __name__ == "__main__":
    main() 
#!/usr/bin/env python3
"""
Create Strict Leadership Model for MLM
Modelo más estricto que considera profundidad de red y verdadero liderazgo MLM.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.append('..')
from mongodb_connector import MongoDBConnector
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, f1_score

class StrictLeadershipAnalyzer:
    def __init__(self):
        self.connector = MongoDBConnector()
        self.data = {}
        self.features_df = None
        
    def extract_data(self):
        """Extract data from MongoDB"""
        print("🔍 Extrayendo datos para análisis estricto de liderazgo...")
        
        if not self.connector.connect():
            return False
            
        self.data = self.connector.extract_all_data()
        return True
    
    def create_strict_features(self):
        """Create strict leadership features"""
        print("🔧 Creando variables ESTRICTAS de liderazgo...")
        print("📋 Criterios estrictos:")
        print("   - Mínimo 2 directos para considerar liderazgo")
        print("   - Al menos 1 directo debe afiliar a otros (profundidad)")
        print("   - Directos deben activarse mensualmente")
        print("   - Usuario debe ser consistente personalmente")
        
        features = []
        
        for user_id in self.data['users']['id'].unique():
            user_features = self._analyze_strict_leadership(user_id)
            
            # FILTRO ESTRICTO: Solo considerar usuarios con potencial real
            if self._meets_minimum_leadership_criteria(user_features):
                features.append(user_features)
                print(f"✅ Usuario con potencial: {user_features['user_id']} - Score: {user_features['strict_leadership_score']}")
            else:
                print(f"❌ Usuario filtrado: {user_id} - No cumple criterios mínimos")
        
        self.features_df = pd.DataFrame(features)
        print(f"\n📊 Usuarios con verdadero potencial: {len(self.features_df)} de {len(self.data['users'])}")
        return True
    
    def _analyze_strict_leadership(self, user_id):
        """Analyze user with strict leadership criteria"""
        user = self.data['users'][self.data['users']['id'] == user_id].iloc[0]
        
        # Get user's direct children
        user_tree = self.data['tree'][self.data['tree']['id'] == user_id]
        direct_children_ids = []
        
        if not user_tree.empty:
            childs = user_tree.iloc[0].get('childs', [])
            direct_children_ids = childs if isinstance(childs, list) else []
        
        # Analyze network depth and quality
        network_analysis = self._analyze_network_depth(user_id, direct_children_ids)
        
        # Analyze direct children productivity
        direct_analysis = self._analyze_direct_productivity(direct_children_ids)
        
        # Personal activation analysis
        personal_analysis = self._analyze_personal_consistency(user_id)
        
        # Get additional data
        affiliations = self.data['affiliations'][self.data['affiliations']['userId'] == user_id]
        activations = self.data['activations'][self.data['activations']['userId'] == user_id]
        collects = self.data['collects'][self.data['collects']['userId'] == user_id]
        
        # Create strict features
        features = {
            'user_id': user_id,
            
            # Criterios ESTRICTOS de liderazgo
            'min_directos_requirement': len(direct_children_ids) >= 2,  # Mínimo 2 directos
            'has_network_depth': network_analysis['has_depth'],         # Profundidad de red
            'directos_with_subdirectos': network_analysis['directos_with_children'], # Directos que afilian
            'network_depth_levels': network_analysis['depth_levels'],   # Niveles de profundidad
            
            # Variables de directos (más estrictas)
            'total_direct_children': len(direct_children_ids),
            'direct_affiliates_count': direct_analysis['affiliates_count'],
            'direct_monthly_activations': direct_analysis['monthly_activations'],
            'direct_productivity_ratio': direct_analysis['productivity_ratio'],
            'directos_that_recruit': network_analysis['directos_with_children'], # CLAVE: Directos que reclutan
            
            # Variables de activación personal (más estrictas)
            'personal_monthly_activations': personal_analysis['monthly_activations'],
            'personal_consistency_6months': personal_analysis['consistency_6months'],
            'consecutive_months_active': personal_analysis['consecutive_months'],
            
            # Variables de red (más estrictas)
            'productive_network_size': network_analysis['productive_network_size'],
            'network_recruiting_ratio': network_analysis['recruiting_ratio'], # % de red que recluta
            'network_depth_score': network_analysis['depth_score'],
            
            # Variables tradicionales mantenidas
            'days_since_affiliation': self._calculate_days_since_affiliation(user),
            'children_count': len(direct_children_ids),
            'network_size': user_tree.iloc[0].get('network_size', 1) if not user_tree.empty else 1,
            'total_affiliations': len(affiliations),
            'total_activations': len(activations),
            'total_collects': len(collects),
            
            # Scores calculados
            'engagement_score': 0,
            'growth_potential': 0,
            'strict_leadership_score': 0
        }
        
        # Calculate derived scores
        features['engagement_score'] = self._calculate_strict_engagement(features)
        features['growth_potential'] = self._calculate_strict_growth_potential(features)
        features['strict_leadership_score'] = self._calculate_strict_leadership_score(features)
        
        return features
    
    def _analyze_network_depth(self, user_id, direct_children_ids):
        """Analyze network depth and recruiting capability"""
        analysis = {
            'has_depth': False,
            'directos_with_children': 0,
            'depth_levels': 1,
            'productive_network_size': 1,
            'recruiting_ratio': 0,
            'depth_score': 0
        }
        
        if not direct_children_ids:
            return analysis
        
        # Check each direct child for their own children (depth)
        total_network_size = 1  # Include the user
        directos_with_children = 0
        
        for child_id in direct_children_ids:
            child_tree = self.data['tree'][self.data['tree']['id'] == child_id]
            
            if not child_tree.empty:
                child_network_size = child_tree.iloc[0].get('network_size', 1)
                child_childs = child_tree.iloc[0].get('childs', [])
                
                total_network_size += child_network_size
                
                # Check if this direct has recruited others (profundidad)
                if len(child_childs) > 0:
                    directos_with_children += 1
                    analysis['has_depth'] = True
        
        analysis['directos_with_children'] = directos_with_children
        analysis['recruiting_ratio'] = directos_with_children / len(direct_children_ids) if direct_children_ids else 0
        analysis['productive_network_size'] = total_network_size
        
        # Calculate depth score
        if directos_with_children >= 3:
            analysis['depth_score'] = 100  # Excelente profundidad
        elif directos_with_children >= 2:
            analysis['depth_score'] = 80
        elif directos_with_children >= 1:
            analysis['depth_score'] = 60
        else:
            analysis['depth_score'] = 0   # Sin profundidad
        
        # Determine depth levels
        if analysis['has_depth']:
            analysis['depth_levels'] = 3 if directos_with_children >= 2 else 2
        
        return analysis
    
    def _analyze_direct_productivity(self, direct_children_ids):
        """Analyze direct children productivity"""
        analysis = {
            'affiliates_count': 0,
            'monthly_activations': 0,
            'productivity_ratio': 0
        }
        
        if not direct_children_ids:
            return analysis
        
        affiliates_count = 0
        monthly_activations = 0
        
        for child_id in direct_children_ids:
            # Check if affiliated
            child_user = self.data['users'][self.data['users']['id'] == child_id]
            if not child_user.empty and child_user.iloc[0].get('affiliated', False):
                affiliates_count += 1
            
            # Check monthly activations
            child_activations = self.data['activations'][self.data['activations']['userId'] == child_id]
            if not child_activations.empty:
                # Check last 3 months
                three_months_ago = datetime.now() - timedelta(days=90)
                child_activations['date'] = pd.to_datetime(child_activations['date'])
                recent_activations = child_activations[child_activations['date'] >= three_months_ago]
                
                if len(recent_activations) >= 2:  # Al menos 2 activaciones en 3 meses
                    monthly_activations += 1
        
        analysis['affiliates_count'] = affiliates_count
        analysis['monthly_activations'] = monthly_activations
        analysis['productivity_ratio'] = monthly_activations / len(direct_children_ids) if direct_children_ids else 0
        
        return analysis
    
    def _analyze_personal_consistency(self, user_id):
        """Analyze personal activation consistency"""
        user_activations = self.data['activations'][self.data['activations']['userId'] == user_id]
        
        analysis = {
            'monthly_activations': 0,
            'consistency_6months': 0,
            'consecutive_months': 0
        }
        
        if user_activations.empty:
            return analysis
        
        # Convert dates
        user_activations['date'] = pd.to_datetime(user_activations['date'])
        
        # Last 3 months activations
        three_months_ago = datetime.now() - timedelta(days=90)
        recent_activations = user_activations[user_activations['date'] >= three_months_ago]
        analysis['monthly_activations'] = len(recent_activations)
        
        # 6 months consistency
        six_months_ago = datetime.now() - timedelta(days=180)
        six_month_activations = user_activations[user_activations['date'] >= six_months_ago]
        analysis['consistency_6months'] = len(six_month_activations) / 6  # Activations per month
        
        # Calculate consecutive months
        monthly_counts = {}
        for _, activation in six_month_activations.iterrows():
            year_month = activation['date'].strftime('%Y-%m')
            monthly_counts[year_month] = monthly_counts.get(year_month, 0) + 1
        
        # Count consecutive months with activations
        sorted_months = sorted(monthly_counts.keys())
        consecutive = 0
        max_consecutive = 0
        
        for i in range(len(sorted_months)):
            if i == 0 or self._is_consecutive_month(sorted_months[i-1], sorted_months[i]):
                consecutive += 1
            else:
                max_consecutive = max(max_consecutive, consecutive)
                consecutive = 1
        
        analysis['consecutive_months'] = max(max_consecutive, consecutive)
        
        return analysis
    
    def _meets_minimum_leadership_criteria(self, features):
        """Check if user meets minimum leadership criteria"""
        # CRITERIOS ESTRICTOS para ser considerado futuro líder:
        
        # 1. Mínimo 2 directos (no solo 1)
        if features['total_direct_children'] < 2:
            return False
        
        # 2. Al menos 1 directo debe afiliar a otros (profundidad)
        if features['directos_that_recruit'] == 0:
            return False
        
        # 3. Al menos 1 directo debe activarse mensualmente
        if features['direct_monthly_activations'] == 0:
            return False
        
        # 4. El usuario debe activarse al menos 2 veces en 3 meses
        if features['personal_monthly_activations'] < 2:
            return False
        
        # 5. Red debe tener al menos 5 personas (incluyendo profundidad)
        if features['network_size'] < 5:
            return False
        
        return True
    
    def _calculate_strict_leadership_score(self, features):
        """Calculate strict leadership score"""
        score = 0
        
        # 40% peso: Profundidad y calidad de red
        if features['directos_that_recruit'] >= 3:
            score += 40  # Excelente profundidad
        elif features['directos_that_recruit'] >= 2:
            score += 30
        elif features['directos_that_recruit'] >= 1:
            score += 20
        
        # 30% peso: Directos activos mensualmente
        if features['direct_monthly_activations'] >= 3:
            score += 30  # Excelente actividad de directos
        elif features['direct_monthly_activations'] >= 2:
            score += 25
        elif features['direct_monthly_activations'] >= 1:
            score += 15
        
        # 20% peso: Consistencia personal
        if features['consecutive_months_active'] >= 6:
            score += 20  # Muy consistente
        elif features['consecutive_months_active'] >= 4:
            score += 15
        elif features['consecutive_months_active'] >= 2:
            score += 10
        
        # 10% peso: Tamaño de red productiva
        if features['productive_network_size'] >= 20:
            score += 10
        elif features['productive_network_size'] >= 10:
            score += 8
        elif features['productive_network_size'] >= 5:
            score += 5
        
        return score
    
    def _calculate_strict_engagement(self, features):
        """Calculate engagement with strict criteria"""
        score = 0
        
        # Mayor peso a profundidad de red
        score += features['directos_that_recruit'] * 50      # Directos que reclutan
        score += features['network_depth_score'] * 2         # Score de profundidad
        score += features['direct_monthly_activations'] * 40 # Directos activos
        
        # Peso a consistencia personal
        score += features['consecutive_months_active'] * 15  # Meses consecutivos
        score += features['personal_monthly_activations'] * 25 # Activaciones personales
        
        return score
    
    def _calculate_strict_growth_potential(self, features):
        """Calculate growth potential with strict criteria"""
        potential = 0
        
        # Potencial basado en profundidad existente
        if features['directos_that_recruit'] >= 2:
            potential += 40  # Ya tiene profundidad, puede crecer más
        elif features['directos_that_recruit'] >= 1:
            potential += 30
        
        # Potencial basado en consistencia
        if features['consecutive_months_active'] >= 4:
            potential += 35  # Consistente, puede mantener crecimiento
        elif features['consecutive_months_active'] >= 2:
            potential += 25
        
        # Potencial basado en actividad de directos
        if features['direct_monthly_activations'] >= 2:
            potential += 25  # Directos activos, red puede crecer
        
        return potential
    
    def create_strict_labels(self):
        """Create labels with strict criteria"""
        print("🏷️ Creando etiquetas con criterios ESTRICTOS...")
        
        labels = []
        
        for _, user in self.features_df.iterrows():
            score = user['strict_leadership_score']
            
            # Criterios más estrictos para clasificación
            if score >= 80:
                labels.append(2)  # Alto - Verdaderos líderes
            elif score >= 50:
                labels.append(1)  # Medio - Líderes en desarrollo
            else:
                labels.append(0)  # Bajo - Necesita más desarrollo
        
        self.features_df['leadership_label'] = labels
        
        print(f"📊 Distribución ESTRICTA:")
        print(f"   Alto (Score ≥80): {labels.count(2)} usuarios - Líderes consolidados")
        print(f"   Medio (Score 50-79): {labels.count(1)} usuarios - Líderes en desarrollo")
        print(f"   Bajo (Score <50): {labels.count(0)} usuarios - Necesita más trabajo")
        
        return True
    
    def train_strict_model(self):
        """Train model with strict criteria"""
        print("🤖 Entrenando modelo ESTRICTO de liderazgo...")
        
        # Prepare features
        feature_columns = [col for col in self.features_df.columns 
                          if col not in ['user_id', 'leadership_label']]
        
        X = self.features_df[feature_columns]
        y = self.features_df['leadership_label']
        
        print(f"📊 Variables estrictas: {len(feature_columns)}")
        
        # Clean data
        X = X.fillna(0)
        X = X.replace([np.inf, -np.inf], 0)
        
        print(f"✅ Usuarios con potencial real: {len(X)}")
        print(f"✅ Distribución: {y.value_counts().to_dict()}")
        
        if len(y.unique()) < 2:
            print("❌ Error: No hay suficiente variedad en los datos")
            return False
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model = GradientBoostingClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"\n📊 EVALUACIÓN MODELO ESTRICTO:")
        print(f"   Accuracy: {accuracy:.3f}")
        print(f"   F1-Score: {f1:.3f}")
        
        # Show feature importance
        if hasattr(self.model, 'feature_importances_'):
            print(f"\n🔍 VARIABLES MÁS IMPORTANTES (ESTRICTAS):")
            feature_importance = pd.DataFrame({
                'variable': feature_columns,
                'importancia': self.model.feature_importances_
            }).sort_values('importancia', ascending=False)
            
            for idx, row in feature_importance.head(10).iterrows():
                print(f"   {row['variable']}: {row['importancia']:.4f}")
        
        return True
    
    def save_strict_model(self):
        """Save the strict leadership model"""
        print("💾 Guardando modelo ESTRICTO...")
        
        feature_columns = [col for col in self.features_df.columns 
                          if col not in ['user_id', 'leadership_label']]
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': feature_columns,
            'model_type': 'Strict_Leadership',
            'focus': 'Profundidad de red y verdadero liderazgo MLM',
            'strict_criteria': [
                'Mínimo 2 directos',
                'Al menos 1 directo debe reclutar (profundidad)',
                'Directos deben activarse mensualmente',
                'Consistencia personal mínima',
                'Red mínima de 5 personas'
            ],
            'training_date': datetime.now().isoformat(),
            'data_summary': {
                'total_users_analyzed': len(self.data['users']),
                'users_with_potential': len(self.features_df),
                'features_count': len(feature_columns),
                'class_distribution': self.features_df['leadership_label'].value_counts().to_dict()
            }
        }
        
        with open('../../models/mlm_leadership_model_strict.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save features
        self.features_df.to_csv('../../data/mlm_features_strict.csv', index=False)
        
        print("✅ Modelo estricto guardado como 'models/mlm_leadership_model_strict.pkl'")
        print("✅ Features estrictas guardadas como 'data/mlm_features_strict.csv'")
        
        return True
    
    def run_strict_analysis(self):
        """Run complete strict analysis"""
        print("🚀 ANÁLISIS ESTRICTO DE LIDERAZGO MLM")
        print("=" * 60)
        print("🎯 Criterios del dueño + Profundidad de red")
        print("=" * 60)
        
        if not self.extract_data():
            return False
        
        if not self.create_strict_features():
            return False
        
        if not self.create_strict_labels():
            return False
        
        if not self.train_strict_model():
            return False
        
        if not self.save_strict_model():
            return False
        
        print("\n🎉 MODELO ESTRICTO COMPLETADO!")
        print("=" * 60)
        return True
    
    # Funciones auxiliares
    def _calculate_days_since_affiliation(self, user):
        try:
            affiliation_date = pd.to_datetime(user.get('affiliation_date', user.get('date')))
            return (datetime.now() - affiliation_date).days
        except:
            return 30
    
    def _is_consecutive_month(self, month1, month2):
        """Check if two months are consecutive"""
        try:
            date1 = datetime.strptime(month1, '%Y-%m')
            date2 = datetime.strptime(month2, '%Y-%m')
            
            # Calculate difference in months
            diff_months = (date2.year - date1.year) * 12 + (date2.month - date1.month)
            return diff_months == 1
        except:
            return False

def main():
    """Main function"""
    analyzer = StrictLeadershipAnalyzer()
    analyzer.run_strict_analysis()

if __name__ == "__main__":
    main() 
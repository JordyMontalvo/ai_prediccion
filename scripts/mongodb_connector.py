#!/usr/bin/env python3
"""
MongoDB Connector for MLM Leadership Prediction
This script connects to MongoDB and extracts real data for the ML model.
"""

import pymongo
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
from bson import json_util
import warnings
warnings.filterwarnings('ignore')

class MongoDBConnector:
    def __init__(self, connection_string="mongodb://localhost:27017/"):
        self.connection_string = connection_string
        self.client = None
        self.db = None
        
    def connect(self, database_name="sifrah"):
        """Connect to MongoDB database"""
        try:
            self.client = pymongo.MongoClient(self.connection_string)
            self.db = self.client[database_name]
            print(f"Connected to MongoDB database: {database_name}")
            return True
        except Exception as e:
            print(f"Error connecting to MongoDB: {e}")
            return False
    
    def disconnect(self):
        """Disconnect from MongoDB"""
        if self.client:
            self.client.close()
            print("Disconnected from MongoDB")
    
    def get_collection_names(self):
        """Get list of available collections"""
        if self.db is not None:
            collections = self.db.list_collection_names()
            print(f"Available collections: {collections}")
            return collections
        return []
    
    def extract_users_data(self):
        """Extract users data from MongoDB"""
        print("Extracting users data...")
        
        if self.db is None:
            print("Not connected to database")
            return None
        
        try:
            users_collection = self.db.users
            users_data = list(users_collection.find({}))
            
            if not users_data:
                print("No users data found")
                return None
            
            # Convert to DataFrame
            users_df = pd.DataFrame(users_data)
            
            # Clean and process data
            users_df = self._clean_users_data(users_df)
            
            print(f"Users data extracted: {len(users_df)} records")
            return users_df
            
        except Exception as e:
            print(f"Error extracting users data: {e}")
            return None
    
    def extract_affiliations_data(self):
        """Extract affiliations data from MongoDB"""
        print("Extracting affiliations data...")
        
        if self.db is None:
            print("Not connected to database")
            return None
        
        try:
            affiliations_collection = self.db.affiliations
            affiliations_data = list(affiliations_collection.find({}))
            
            if not affiliations_data:
                print("No affiliations data found")
                return None
            
            # Convert to DataFrame
            affiliations_df = pd.DataFrame(affiliations_data)
            
            # Clean and process data
            affiliations_df = self._clean_affiliations_data(affiliations_df)
            
            print(f"Affiliations data extracted: {len(affiliations_df)} records")
            return affiliations_df
            
        except Exception as e:
            print(f"Error extracting affiliations data: {e}")
            return None
    
    def extract_transactions_data(self):
        """Extract transactions data from MongoDB"""
        print("Extracting transactions data...")
        
        if self.db is None:
            print("Not connected to database")
            return None
        
        try:
            transactions_collection = self.db.transactions
            transactions_data = list(transactions_collection.find({}))
            
            if not transactions_data:
                print("No transactions data found")
                return None
            
            # Convert to DataFrame
            transactions_df = pd.DataFrame(transactions_data)
            
            # Clean and process data
            transactions_df = self._clean_transactions_data(transactions_df)
            
            print(f"Transactions data extracted: {len(transactions_df)} records")
            return transactions_df
            
        except Exception as e:
            print(f"Error extracting transactions data: {e}")
            return None
    
    def extract_tree_data(self):
        """Extract tree/hierarchy data from MongoDB"""
        print("Extracting tree data...")
        
        if self.db is None:
            print("Not connected to database")
            return None
        
        try:
            tree_collection = self.db.tree
            tree_data = list(tree_collection.find({}))
            
            if not tree_data:
                print("No tree data found")
                return None
            
            # Convert to DataFrame
            tree_df = pd.DataFrame(tree_data)
            
            # Clean and process data
            tree_df = self._clean_tree_data(tree_df)
            
            print(f"Tree data extracted: {len(tree_df)} records")
            return tree_df
            
        except Exception as e:
            print(f"Error extracting tree data: {e}")
            return None
    
    def extract_activations_data(self):
        """Extract activations data from MongoDB"""
        print("Extracting activations data...")
        
        if self.db is None:
            print("Not connected to database")
            return None
        
        try:
            activations_collection = self.db.activations
            activations_data = list(activations_collection.find({}))
            
            if not activations_data:
                print("No activations data found")
                return None
            
            # Convert to DataFrame
            activations_df = pd.DataFrame(activations_data)
            
            # Clean and process data
            activations_df = self._clean_activations_data(activations_df)
            
            print(f"Activations data extracted: {len(activations_df)} records")
            return activations_df
            
        except Exception as e:
            print(f"Error extracting activations data: {e}")
            return None
    
    def extract_collects_data(self):
        """Extract collects data from MongoDB"""
        print("Extracting collects data...")
        
        if self.db is None:
            print("Not connected to database")
            return None
        
        try:
            collects_collection = self.db.collects
            collects_data = list(collects_collection.find({}))
            
            if not collects_data:
                print("No collects data found")
                return None
            
            # Convert to DataFrame
            collects_df = pd.DataFrame(collects_data)
            
            # Clean and process data
            collects_df = self._clean_collects_data(collects_df)
            
            print(f"Collects data extracted: {len(collects_df)} records")
            return collects_df
            
        except Exception as e:
            print(f"Error extracting collects data: {e}")
            return None
    
    def _clean_users_data(self, df):
        """Clean and process users data"""
        # Handle ObjectId conversion
        if '_id' in df.columns:
            df['user_id'] = df['_id'].astype(str)
            df = df.drop('_id', axis=1)
        
        # Convert date fields
        date_columns = ['affiliation_date', 'created_at', 'updated_at']
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        # Handle boolean fields
        boolean_columns = ['affiliate', 'activated']
        for col in boolean_columns:
            if col in df.columns:
                df[col] = df[col].astype(bool)
        
        # Handle numeric fields
        numeric_columns = ['points', 'affiliation_points']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        # Fill missing values
        df = df.fillna({
            'affiliate': False,
            'activated': False,
            'points': 0,
            'affiliation_points': 0,
            'plan': 'basic'
        })
        
        return df
    
    def _clean_affiliations_data(self, df):
        """Clean and process affiliations data"""
        # Handle ObjectId conversion
        if '_id' in df.columns:
            df['affiliation_id'] = df['_id'].astype(str)
            df = df.drop('_id', axis=1)
        
        # Convert date fields
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Handle numeric fields
        if 'total' in df.columns:
            df['total'] = pd.to_numeric(df['total'], errors='coerce').fillna(0)
        
        # Handle products field
        if 'products' in df.columns:
            df['products_count'] = df['products'].apply(lambda x: len(x) if isinstance(x, list) else 1)
        
        return df
    
    def _clean_transactions_data(self, df):
        """Clean and process transactions data"""
        # Handle ObjectId conversion
        if '_id' in df.columns:
            df['transaction_id'] = df['_id'].astype(str)
            df = df.drop('_id', axis=1)
        
        # Convert date fields
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Handle numeric fields
        if 'value' in df.columns:
            df['value'] = pd.to_numeric(df['value'], errors='coerce').fillna(0)
        
        return df
    
    def _clean_tree_data(self, df):
        """Clean and process tree data"""
        # Handle ObjectId conversion
        if '_id' in df.columns:
            df['tree_id'] = df['_id'].astype(str)
            df = df.drop('_id', axis=1)
        
        # Handle children field
        if 'childs' in df.columns:
            df['children_count'] = df['childs'].apply(lambda x: len(x) if isinstance(x, list) else 0)
        
        # Calculate network size (total descendants)
        df['network_size'] = df['children_count'].apply(lambda x: x + 1)
        
        return df
    
    def _clean_activations_data(self, df):
        """Clean and process activations data"""
        # Handle ObjectId conversion
        if '_id' in df.columns:
            df['activation_id'] = df['_id'].astype(str)
            df = df.drop('_id', axis=1)
        
        # Convert date fields
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Handle numeric fields
        if 'total' in df.columns:
            df['total'] = pd.to_numeric(df['total'], errors='coerce').fillna(0)
        
        # Handle products field
        if 'products' in df.columns:
            df['products_count'] = df['products'].apply(lambda x: len(x) if isinstance(x, list) else 1)
        
        return df
    
    def _clean_collects_data(self, df):
        """Clean and process collects data"""
        # Handle ObjectId conversion
        if '_id' in df.columns:
            df['collect_id'] = df['_id'].astype(str)
            df = df.drop('_id', axis=1)
        
        # Convert date fields
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Handle numeric fields
        if 'amount' in df.columns:
            df['amount'] = pd.to_numeric(df['amount'], errors='coerce').fillna(0)
        
        return df
    
    def extract_all_data(self):
        """Extract all data from MongoDB"""
        print("Extracting all data from MongoDB...")
        
        data = {}
        
        # Extract each collection
        data['users'] = self.extract_users_data()
        data['affiliations'] = self.extract_affiliations_data()
        data['transactions'] = self.extract_transactions_data()
        data['tree'] = self.extract_tree_data()
        data['activations'] = self.extract_activations_data()
        data['collects'] = self.extract_collects_data()
        
        # Remove None values
        data = {k: v for k, v in data.items() if v is not None}
        
        print(f"Data extraction complete. Extracted {len(data)} collections.")
        return data
    
    def save_data_to_csv(self, data, output_dir="./"):
        """Save extracted data to CSV files"""
        print("Saving data to CSV files...")
        
        for collection_name, df in data.items():
            if df is not None and not df.empty:
                filename = f"{output_dir}/{collection_name}.csv"
                df.to_csv(filename, index=False)
                print(f"Saved {collection_name} to {filename}")
    
    def get_data_summary(self, data):
        """Get summary of extracted data"""
        print("\n=== DATA SUMMARY ===")
        
        for collection_name, df in data.items():
            if df is not None and not df.empty:
                print(f"\n{collection_name.upper()}:")
                print(f"  Records: {len(df)}")
                print(f"  Columns: {len(df.columns)}")
                print(f"  Columns: {list(df.columns)}")
                
                # Show sample data
                print(f"  Sample data:")
                print(df.head(2).to_string())
            else:
                print(f"\n{collection_name.upper()}: No data available")

def main():
    """Main function to test MongoDB connection and data extraction"""
    print("=== MongoDB Connector Test ===\n")
    
    # Initialize connector
    connector = MongoDBConnector()
    
    # Try to connect
    if connector.connect():
        # Get collection names
        collections = connector.get_collection_names()
        
        if collections:
            # Extract all data
            data = connector.extract_all_data()
            
            # Show data summary
            connector.get_data_summary(data)
            
            # Save to CSV
            connector.save_data_to_csv(data)
            
            print("\nData extraction and saving complete!")
        else:
            print("No collections found in database")
        
        # Disconnect
        connector.disconnect()
    else:
        print("Could not connect to MongoDB")
        print("Please ensure MongoDB is running and accessible")

if __name__ == "__main__":
    main() 
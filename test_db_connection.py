import sys
import os
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from db_helper import DBHelper

def test_connection():
    print("Testing Database Connection...")
    try:
        # Initialize DBHelper which creates the client
        db = DBHelper()
        
        # The ismaster command is cheap and does not require auth.
        db.client.admin.command('ismaster')
        print("[OK] Connection to MongoDB successful!")
        
        # Check if we can list collections (verifies auth)
        collections = db.db.list_collection_names()
        print(f"[OK] Authentication successful! Found collections: {collections}")
        
        # Check for NanosheetFET data (optional)
        count = db.collection.count_documents({"device": "NanosheetFET"})
        print(f"[INFO] Found {count} NanosheetFET documents in database.")
        
    except ConnectionFailure:
        print("[FAIL] Server not available. Is MongoDB running on port 20502?")
    except Exception as e:
        print(f"[FAIL] Connection failed: {e}")

if __name__ == "__main__":
    test_connection()

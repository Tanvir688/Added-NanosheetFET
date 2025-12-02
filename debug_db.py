from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, OperationFailure

def try_connect(host, port, username=None, password=None):
    print(f"Trying {host}:{port} (Auth: {'Yes' if username else 'No'})...")
    try:
        if username:
            client = MongoClient(host=host, port=port, username=username, password=password, serverSelectionTimeoutMS=2000)
        else:
            client = MongoClient(host=host, port=port, serverSelectionTimeoutMS=2000)
        
        # Force connection
        client.admin.command('ismaster')
        print("  [SUCCESS] Connected!")
        return True
    except ConnectionFailure:
        print("  [FAIL] Connection Refused / Timeout")
    except OperationFailure as e:
        print(f"  [FAIL] Auth Error: {e}")
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
    return False

print("--- MongoDB Diagnostic ---")
# Try 27017 (User said they are running here)
try_connect('127.0.0.1', 27017)
try_connect('127.0.0.1', 27017, 'FETDB', 'FET0B123!')
try_connect('0.0.0.0', 27017)

# Try 20502 (Old default)
try_connect('127.0.0.1', 20502)

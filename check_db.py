import pymongo

# Connect
client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["SEMLDB"]
collection = db["simulation_results"]

# Count documents
count = collection.count_documents({})
print(f"Total simulations saved: {count}")

# Print the last one
if count > 0:
    last_entry = collection.find_one(sort=[('_id', -1)])
    print("\n--- Last Saved Entry ---")
    print(f"Device: {last_entry.get('device_type', 'N/A')}")
    print(f"ID: {last_entry.get('_id')}")
else:
    print("No data found in SEMLDB.")
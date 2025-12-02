import requests
import json

def test_api():
    url = "http://localhost:20501/run_simulation"
    payload = {
        "device": "NanosheetFET",
        "parameters": {
            "tox": 2.0,
            "Lg": 12.0,
            "epsr": 20.0
        }
    }
    headers = {"Content-Type": "application/json"}

    print(f"Sending POST request to {url}...")
    try:
        response = requests.post(url, json=payload, headers=headers)
        
        if response.status_code == 200:
            data = response.json()
            if data.get("status") == "success":
                sim_data = data.get("data", {}).get("simulation_data", {})
                id_len = len(sim_data.get("Id", []))
                print("[OK] API Request Successful!")
                print(f"   Received {id_len} data points for Id.")
            else:
                print(f"[FAIL] API returned error status: {data}")
        else:
            print(f"[FAIL] HTTP Error: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"[FAIL] Connection Error: {e}")

    # --- Test GET /simulation_data (Fetch from DB) ---
    print("\nTesting GET /simulation_data (Fetch from DB)...")
    url_get = "http://localhost:20501/simulation_data"
    params = {
        "device": "NanosheetFET",
        "tox": 2.0,
        "Lg": 12.0,
        "epsr": 20.0
    }
    
    try:
        response = requests.get(url_get, params=params)
        if response.status_code == 200:
            data = response.json()
            if data.get("status") == "success":
                sim_data = data.get("data", {}).get("simulation_data", {})
                id_len = len(sim_data.get("Id", []))
                msg = data.get("message", "No message")
                print(f"[OK] API GET Request Successful! ({msg})")
                print(f"   Received {id_len} data points for Id.")
            else:
                print(f"[FAIL] API returned error status: {data}")
        else:
            print(f"[FAIL] HTTP Error: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"[FAIL] Connection Error: {e}")

if __name__ == "__main__":
    test_api()

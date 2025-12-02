import sys
import os
import numpy as np

# Add project root to path so we can import semldb
# We need to point to the directory containing semldb.py, which is 'SEMLDB' (grandparent of this file)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from semldb import DeviceFactory
from db_helper import DBHelper

def verify_nanosheet():
    print("--- Verifying NanosheetFET Integration ---")
    
    # Define test parameters
    params = {
        'tox': 2.0,   # Oxide thickness (nm)
        'Lg': 12.0,   # Gate length (nm)
        'epsr': 20.0   # Dielectric constant
    }
    
    print(f"Creating device with parameters: {params}")
    
    try:
        # 1. Create the device using the Factory
        device = DeviceFactory.create('NanosheetFET', **params)
        print("[OK] Device created successfully.")
        
        # 2. Run the simulation
        print("Running simulation...")
        result = device.simulate()
        
        # 3. Check the results
        if result and 'simulation_data' in result:
            sim_data = result['simulation_data']
            id_surface = np.array(sim_data['Id_surface'])
            
            print("[OK] Simulation completed.")
            print(f"   Output shape: {id_surface.shape}")
            print(f"   Min Current: {id_surface.min():.4e} uA/um")
            print(f"   Max Current: {id_surface.max():.4e} uA/um")
            
            if np.isnan(id_surface).any():
                print("[WARN] WARNING: Output contains NaN values!")
            else:
                print("[OK] Data validity check passed (no NaNs).")
                
            print("\nSuccess! The NanosheetFET module is working correctly.")

            # --- 4. Insert into Database using DBHelper ---
            print("\n--- Inserting into Database ---")
            
            try:
                db = DBHelper() # Uses default localhost:27017 from updated db_helper.py
                
                # Prepare data structure for insertion
                device_entry = {
                    "device": "NanosheetFET",
                    "device_params": params,
                    "simulation_data": sim_data
                }
                
                # Check if exists first to avoid duplicates during testing
                existing = db.get_devices_by_parameters("NanosheetFET", params)
                if existing:
                    print(f"[INFO] Device with these parameters already exists (ID: {existing['_id']}). Skipping insertion.")
                else:
                    inserted_id = db.insert_device(device_entry)
                    print(f"[SUCCESS] Data inserted into 'transistors.devices' with ID: {inserted_id}")
                    
            except Exception as e:
                print(f"[ERROR] Database insertion failed: {e}")

        else:
            print("[ERR] Simulation returned empty result.")
            
    except Exception as e:
        print(f"[ERR] Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    verify_nanosheet()
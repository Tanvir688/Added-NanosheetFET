import requests
import json
import numpy as np


server_url = 'http://localhost:20501/'
get_sim_url = f'{server_url}/simulation_data'

### Device parameters
params = {
            'device': "NanosheetFET",
            'tox': 2.0,
            'Lg': 12.0,
            'epsr': 20.0,
        }


response = requests.get(
        get_sim_url,
        params=params
    )
    
if response.status_code == 200:
    complete_data = response.json().get('data', {})
    simulation_data = complete_data.get('simulation_data', {})

    is_exact_match = response.json().get('exact_match', None)
    if not is_exact_match:
        print("Failed to fetch exact same device in DB")
        print("Use the nearest data point based on device: ", response.json().get('matched_parameters'))
    Vg_data = np.array(simulation_data.get('Vg', []))
    Vd_data = np.array(simulation_data.get('Vd', []))
    Id_data = np.array(simulation_data.get('Id', []))
    
    print(f"shape of data responsed by API: Vg{Vg_data.shape}, Vd{Vd_data.shape}, Id{Id_data.shape}")

    # --- Fetch Live Model Prediction (POST) ---
    print("Fetching live model prediction...")
    run_sim_url = f'{server_url}/run_simulation'
    # Construct payload from params
    payload = {
        "device": params['device'],
        "parameters": {k:v for k,v in params.items() if k != 'device'}
    }
    
    try:
        resp_model = requests.post(run_sim_url, json=payload)
        if resp_model.status_code == 200:
            model_data = resp_model.json().get('data', {}).get('simulation_data', {})
            Id_model = np.array(model_data.get('Id', []))
            print(f"Live model data received. Shape: {Id_model.shape}")
        else:
            print(f"Model prediction failed: {resp_model.status_code}")
            Id_model = None
    except Exception as e:
        print(f"Model request error: {e}")
        Id_model = None

    # --- Plotting ---
    try:
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        
        # Reshape Id to (Vd, Vg)
        # Id_matrix_db = Id_data.reshape(len(Vd_data), len(Vg_data)) # Unused if we focus on ML data as per image
        
        if Id_model is not None:
            Id_matrix = Id_model.reshape(len(Vd_data), len(Vg_data))
        else:
            # Fallback to DB data if model fails
            Id_matrix = Id_data.reshape(len(Vd_data), len(Vg_data))
        
        plt.figure(figsize=(15, 5))
        
        # Parameters for title
        tox = params.get('tox', 0)
        Lg = params.get('Lg', 0)
        epsr = params.get('epsr', 0)
        title_params = f"tox={tox:.2f}nm, Lg={Lg:.2f}nm, eps_r={epsr:.2f}"

        # Indices for 0.0, 0.1, 0.2, 0.3, 0.4, 0.5V (assuming 41 steps from 0 to 0.5)
        # 0.5 / 40 = 0.0125 step size. 
        # 0.1 / 0.0125 = 8.
        indices = [0, 8, 16, 24, 32, 40]
        
        # 1. Id-Vg (Transfer Characteristics) - Log Scale
        plt.subplot(1, 2, 1)
        
        colors = cm.viridis(np.linspace(0, 1, len(indices)))
        
        for idx, i in enumerate(indices):
            if i < len(Vd_data):
                c = colors[idx]
                vd_val = Vd_data[i]
                # Plot with open circles (mfc='none') - Show ALL points (markevery=1)
                plt.semilogy(Vg_data, Id_matrix[i, :], color=c, linestyle='-', 
                             marker='o', markersize=4, mfc='none',
                             label=f'Pred Vd={vd_val:.2f}V')

        plt.xlabel('$V_G$ [V]', fontsize=12)
        plt.ylabel('$I_D$ [uA/um]', fontsize=12)
        plt.title(f'Id vs Vg (Log scale)\n{title_params}', fontsize=12)
        plt.legend(ncol=2, fontsize='x-small', loc='lower right')
        plt.grid(True, which="both", ls="-", alpha=0.2)
        
        # 2. Id-Vd (Output Characteristics) - Linear Scale
        plt.subplot(1, 2, 2)
        
        colors_vg = cm.plasma(np.linspace(0, 1, len(indices)))
        
        for idx, i in enumerate(indices):
            if i < len(Vg_data):
                c = colors_vg[idx]
                vg_val = Vg_data[i]
                plt.plot(Vd_data, Id_matrix[:, i], color=c, linestyle='-', 
                         marker='o', markersize=4, mfc='none',
                         label=f'Pred Vg={vg_val:.2f}V')
            
        plt.xlabel('$V_D$ [V]', fontsize=12)
        plt.ylabel('$I_D$ [uA/um]', fontsize=12)
        plt.title('Id vs Vd (Linear scale)', fontsize=12)
        plt.legend(ncol=2, fontsize='x-small', loc='upper left')
        plt.grid(True, which="both", ls="-", alpha=0.2)
        
        plt.tight_layout()
        print("Displaying plots matching the requested style...")
        plt.show()
        
    except ImportError:
        print("Matplotlib not found. Please install it to see plots: pip install matplotlib")
    except Exception as e:
        print(f"Plotting error: {e}")
        import traceback
        traceback.print_exc()

else:
    print(f'Batch API request failed: Status code {response.status_code}')

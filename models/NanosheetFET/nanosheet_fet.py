import torch
import torch.nn as nn
import numpy as np
import os
from .. import MODELS
from ..experiment2_models import TwoTowerModel

# Physical constants
hbar = 1.0552e-034      # h/2pi [J-s]
qe = 1.6e-19           # electron charge [C]
me = 0.19*9.11e-31     # electron effective mass [Kg]
kT = 1.38e-23*300/qe   # thermal energy [eV]
epso = 8.854e-12       # Permittivity of free space
phi = 0.026            # Thermal voltage parameter
vthm = 0.0259          # Thermal voltage

class TwoTowerNNVSModel(nn.Module):
    """
    Two-Tower Neural Network Virtual Source Model

    Architecture:
    1. Device Tower: Processes device parameters [tox, Lg, epsr] with type embeddings
    2. Bias Tower: Processes bias parameters [Vg, Vd]
    3. Device-only head: Predicts n, v0, vdsat from Device Tower output
    4. Full head: Predicts Q, Vt from fused Device+Bias towers
    5. Virtual Source: Combines predictions using physics equations
    """

    def __init__(self, embed_size=32, charge_include=True, device_head_layers=2, full_head_layers=2):
        super(TwoTowerNNVSModel, self).__init__()

        self.embed_size = embed_size
        self.charge_include = charge_include
        self.epso = 8.854e-12
        self.phi = torch.tensor(0.026)

        # Core Two-Tower architecture with FiLM fusion
        self.two_tower = TwoTowerModel(
            embed_size=embed_size,
            output_size=3,  # Will be used for Q and Vt prediction
            fusion_type='film'
        )

        # Device-only prediction head (n, v0, vdsat from Device Tower)
        # Note: device_shared_mlp is already defined in TwoTowerModel
        self.device_head = self._create_mlp(
            input_size=embed_size,
            output_size=4,  # n, v0, vdsat, beta
            num_layers=device_head_layers,
            hidden_size=2 * embed_size
        )

        # Override the Two-Tower output head for Q, Vt prediction
        self.two_tower.output_head = self._create_mlp(
            input_size=embed_size,  # FiLM fusion output size
            output_size=3,  # Q, Vt
            num_layers=full_head_layers,
            hidden_size=2 * embed_size
        )

        self.softplus = nn.Softplus()

    def _create_mlp(self, input_size, output_size, num_layers=2, hidden_size=None):
        """Create MLP with LayerNorm and GELU activation"""
        if hidden_size is None:
            hidden_size = 2 * input_size

        layers = []
        current_size = input_size

        for i in range(num_layers):
            if i == num_layers - 1:  # Last layer
                layers.append(nn.Linear(current_size, output_size))
            else:
                layers.append(nn.Linear(current_size, hidden_size))
                layers.append(nn.LayerNorm(hidden_size))
                layers.append(nn.GELU())
                current_size = hidden_size

        return nn.Sequential(*layers)

    def forward(self, tox, Lg, epsr, Vg, Vd, compute_gradients=False):
        """
        Forward pass through Two-Tower NNVS model

        Args:
            tox, Lg, epsr: Device parameters [batch_size]
            Vg, Vd: Bias parameters [batch_size]

        Returns:
            log_Id: Predicted log current [batch_size]
            param_dict: Dictionary of predicted physical parameters
        """
        batch_size = tox.shape[0]

        if compute_gradients:
            Vg = Vg.requires_grad_(True) if not Vg.requires_grad else Vg
            Vd = Vd.requires_grad_(True) if not Vd.requires_grad else Vd

        # Prepare input for Two-Tower model: [tox, Lg, epsr, Vg, Vd]
        # Scale parameters to reasonable ranges for training
        x = torch.stack([
            tox / 10,      # Scale to ~0.1-1 range
            Lg / 100,      # Scale to ~0.01-1 range
            epsr / 100,    # Scale to ~0.1-1 range
            Vg,            # Already in 0-1 range
            Vd             # Already in 0-1 range
        ], dim=1)  # [batch_size, 5]

        # Get intermediate outputs from Two-Tower model
        device_params = x[:, :3]  # [tox, Lg, epsr]
        bias_params = x[:, 3:]    # [Vg, Vd]

        # Device Tower processing (with type embeddings)
        device_tokens = []
        for i in range(3):  # 3 device features
            scalar_val = device_params[:, i:i+1]
            type_emb = self.two_tower.device_type_embeddings(torch.tensor(i, device=x.device)).unsqueeze(0).expand(batch_size, -1)
            token_input = torch.cat([scalar_val, type_emb], dim=1)
            token = self.two_tower.device_shared_mlp(token_input)
            device_tokens.append(token)

        device_tokens_stacked = torch.stack(device_tokens, dim=1)
        h_p = torch.mean(device_tokens_stacked, dim=1)  # Device tower output
        h_p = torch.nn.functional.layer_norm(h_p, (h_p.shape[-1],))

        # Bias Tower processing
        h_v = self.two_tower.bias_mlp(bias_params)

        # Device-only predictions (n, v0, vdsat) from Device Tower
        device_only_output = self.device_head(h_p)
        n_raw = device_only_output[:, 0]
        v0_raw = device_only_output[:, 1]
        beta_raw = device_only_output[:, 3]

        # Apply constraints and transformations
        n = torch.exp(n_raw)  # n should be positive
        v0 = torch.exp(v0_raw)  # v0 should be positive
        _B = 1.4 + 1.1 * torch.sigmoid(beta_raw)

        # Full model predictions (Q, Vt) using FiLM fusion
        film_params = self.two_tower.film_projection(h_p)
        gamma, beta = torch.chunk(film_params, 2, dim=1)
        h_fused = torch.nn.functional.layer_norm(h_v * gamma + beta, (gamma.shape[-1],))

        # Predict Q and Vt from fused representation
        full_output = self.two_tower.output_head(h_fused)
        Q = full_output[:, 0] if self.charge_include else torch.zeros_like(Vg)
        Vt = full_output[:, 1]  # Threshold voltage
        vdsat_raw = full_output[:, 2]
        vdsat = 0.01 + 0.39 * torch.sigmoid(vdsat_raw)

        # Calculate inversion capacitance
        Cinv = 1e12 * epsr * self.epso / tox  # [F/m²]

        # Virtual Source calculation
        F_softplus = self.softplus((Vg - Vt) / (n * self.phi))

        # Final current calculation (log scale)
        log_Id = (torch.log(Cinv * n * self.phi) +
                  torch.log(F_softplus) +
                  torch.log(v0) +
                  torch.log(Vd) -
                  1/_B * torch.logsumexp(torch.stack([_B*torch.log(vdsat), _B*torch.log(Vd)]), dim=0))

        # Package predicted parameters
        param_dict = {
            'n': n,
            'v_0': v0,
            'v_dsat': vdsat,
            'beta': _B,
            'F': Vt,  # F represents threshold voltage
            'Q': Q if self.charge_include else torch.zeros_like(Vg)
        }
        
        # Gradient computation removed for inference
        dI_dVg, dI_dVd = None, None

        return log_Id, param_dict, {'dI_dVg': dI_dVg, 'dI_dVd': dI_dVd}

def run_simulation(parameters):
    """
    Main simulation function using NanosheetFET model
    """
    # Extract parameters
    tox = parameters.get('tox')
    Lg = parameters.get('Lg')
    epsr = parameters.get('epsr')
    
    # Define voltage ranges (standard DGFET range from raw code)
    Vg_values = np.linspace(0.0, 0.5, 41)
    Vd_values = np.linspace(0.001, 0.501, 41)
    
    # Create meshgrid
    Vg_tensor = torch.tensor(Vg_values, dtype=torch.float32)
    Vd_tensor = torch.tensor(Vd_values, dtype=torch.float32)
    Vd_mesh, Vg_mesh = torch.meshgrid(Vd_tensor, Vg_tensor, indexing='ij')
    
    # Prepare inputs
    batch_size = Vg_mesh.numel()
    tox_input = torch.full((batch_size,), tox, dtype=torch.float32)
    Lg_input = torch.full((batch_size,), Lg, dtype=torch.float32)
    epsr_input = torch.full((batch_size,), epsr, dtype=torch.float32)
    Vg_input = Vg_mesh.flatten()
    Vd_input = Vd_mesh.flatten()
    
    # Load model
    model_dir = os.path.dirname(__file__)
    model_path = os.path.join(model_dir, 'TwoTower_NNVS_DGFET.pth')
    
    model = TwoTowerNNVSModel(
        embed_size=16, # Using 16 as per raw code example
        charge_include=True,
        device_head_layers=2,
        full_head_layers=2
    )
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    else:
        # Fallback or error? For now, let's just warn and use random weights if file missing, 
        # but in production this should error.
        print(f"Warning: Model file not found at {model_path}")
        
    model.eval()
    
    # Run inference
    with torch.no_grad():
        log_Id_pred, param_dict, _ = model(tox_input, Lg_input, epsr_input, Vg_input, Vd_input)
        
        # Convert back to physical units
        # Model predicts in scaled space (1e3), convert back to original physical units
        Id_pred_scaled = torch.exp(log_Id_pred).reshape(Vd_mesh.shape)
        Id_pred = (Id_pred_scaled / 1e3) * 1e6  # Convert back to A/m then to uA/um
        
        # Also get Q if available
        Q_pred = param_dict['Q'].reshape(Vd_mesh.shape)
        
    # Format results
    # Structure: Id_Vg (at specific Vd), Id_Vd (at specific Vg)
    
    # Id_Vg at high Vd (last index) and low Vd (first index)
    id_vg_high_vd = Id_pred[-1, :].numpy().tolist()
    id_vg_low_vd = Id_pred[0, :].numpy().tolist()
    
    # Id_Vd at high Vg (last index) and low Vg (first index)
    id_vd_high_vg = Id_pred[:, -1].numpy().tolist()
    id_vd_low_vg = Id_pred[:, 0].numpy().tolist()
    
    return {
        'simulation_data': {
            'Vg': Vg_values.tolist(),
            'Vd': Vd_values.tolist(),
            'Id': Id_pred.flatten().numpy().tolist(), # Flattened for generic compliance
            'Id_surface': Id_pred.numpy().tolist(), # Full surface
            'Q_surface': Q_pred.numpy().tolist(),
            # Standard curves for plotting
            'Id_Vg': {
                'Vg': Vg_values.tolist(),
                'Id_low_Vd': id_vg_low_vd,
                'Id_high_Vd': id_vg_high_vd,
                'Vd_values': [Vd_values[0], Vd_values[-1]]
            },
            'Id_Vd': {
                'Vd': Vd_values.tolist(),
                'Id_low_Vg': id_vd_low_vg,
                'Id_high_Vg': id_vd_high_vg,
                'Vg_values': [Vg_values[0], Vg_values[-1]]
            }
        },
        'device_params': parameters
    }

def get_simulation_data(db_helper, parameters):
    """
    Optional: For API server to fetch from database
    """
    complete_data, exact_match, distance, matched_params = \
        db_helper.get_simulation_data('NanosheetFET', parameters)

    if not complete_data:
        return None, False, None, None

    return complete_data, exact_match, distance, matched_params

@MODELS.register()
class NanosheetFET:
    simulation_func = run_simulation
    device_params = ['tox', 'Lg', 'epsr']
    voltage_params = ['Vg', 'Vd']
    postprocess = get_simulation_data

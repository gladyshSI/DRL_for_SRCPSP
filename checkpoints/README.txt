# -------------------------------------------------------------------------------------------------------
# The most advanced model (presented on ROADEF2026)
# trained on 1200 instances
# data created with main_occidata_cropped()

checkpoint_path = '../checkpoints/CroppedLinkValuePredictor_incr_085.pth'
map_location = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(map_location)
best_model = SimpleLinkValuePredictor(conv_layer=GATv2Conv, in_dim=10, hid_dim=20 * 10, out_dim=10 * 10,
                                      num_layers=8, edge_dim=2, heads=8).to(device)
# ========================================================================================================

checkpoint_path = '../checkpoints/SimpleLinkPredictor_079.pth'
map_location = 'cuda' if torch.cuda.is_available() else 'cpu'
device = torch.device(map_location)
best_model = SimpleLinkPredictor(conv_layer=GATv2Conv, in_dim=10, hid_dim=16 * 10, out_dim=8 * 10,
                                 num_layers=6, edge_dim=4).to(device)
==========================================================================================================
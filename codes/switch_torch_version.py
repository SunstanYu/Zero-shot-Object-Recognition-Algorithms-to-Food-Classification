import torch
state_dict1 = torch.load('feature1.npy', map_location="cpu")
torch.save(state_dict1, 'feature1.npy', _use_new_zipfile_serialization=False)

state_dict2 = torch.load('model_classification.pth', map_location="cpu")
torch.save(state_dict2, 'model_classification.pth', _use_new_zipfile_serialization=False)

state_dict3 = torch.load('model_middle0.pth', map_location="cpu")
torch.save(state_dict3, 'model_middle0.pth', _use_new_zipfile_serialization=False)

state_dict4 = torch.load('model_middle1.pth', map_location="cpu")
torch.save(state_dict4, 'model_middle1.pth', _use_new_zipfile_serialization=False)

state_dict5 = torch.load('model_middle2.pth', map_location="cpu")
torch.save(state_dict5, 'model_middle2.pth', _use_new_zipfile_serialization=False)

state_dict6 = torch.load('model_middle3.pth', map_location="cpu")
torch.save(state_dict6, 'model_middle3.pth', _use_new_zipfile_serialization=False)

state_dict7 = torch.load('model_middle4.pth', map_location="cpu")
torch.save(state_dict7, 'model_middle4.pth', _use_new_zipfile_serialization=False)

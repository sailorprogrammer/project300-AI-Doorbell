# used to Convert a Pytorch model to an ONNX model
# By: Jack Battle
# Last Code Edit Date: 29/01/2026
# Most recent code edit - added ONNX model testing section and added more comments

import torch
import onnx
import numpy as np
import onnxruntime as ort



# Hard-coded file paths # replace with your own paths as needed
pt_path = "/home/user/Desktop/pi_model.pt"
onnx_path = "/home/user/Desktop/ONNXFolder/pi_model.onnx"

# Load TorchScript model (CPU; change to "cuda" if needed and using a newer Nvidia card i.e pascal or newer)
model = torch.jit.load(pt_path, map_location="cpu")
model.eval()

# Adjust input shape to match your model
dummy_input = torch.randn(1, 3, 240, 240)


# Export ONNX
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    opset_version=18,
    input_names=["input"],
    output_names=["output"],
    dynamo=False
)

print("ONNX export successful")


# Testing the ONNX model

# Load the ONNX model
model = onnx.load(onnx_path)

# Check the model is structurally correct
onnx.checker.check_model(model)
print("ONNX model is valid")



##################################################################################################################################################

# commands to compile to for Hailo-8 
# use these commands in the hailo docker container terminal
# replace /local/workspace/ with your own file paths

# hailo parser onnx /local/workspace/ONNXFolder/pi_model.onnx --hw-arch hailo8 --har-path /local/workspace/HARFolder/pi_model.har
# hailo optimize /local/workspace/HARFolder/pi_model.har --hw-arch hailo8 --use-random-calib-set --output-har-path /local/workspace/HARFolder/pi_model_optimized.har
# hailo compiler /local/workspace/HARFolder/pi_model_optimized.har --hw-arch hailo8 --output-dir /local/workspace/HEFFolder/ --output-har-path /local/workspace/HARFolder/pi_model_compiled.har
import onnx

model = onnx.load("D:\majorproject\TSPNN-main (1)\TSPNN-main\eval\Run_1657188842_Stage_0.onnx")
print("Framework:", model.producer_name)
print("Version:", model.producer_version)

import os
from PIL import Image

# Path to original circuit diagram
img_path = 'figs/qiskit_circuit_diagram.png'

if os.path.exists(img_path):
    img = Image.open(img_path)
    width, height = img.size
    
    # Calculate panel heights (roughly 1/3 each)
    panel_height = height / 3.0
    
    # Crop Panel 1 (Top)
    panel1 = img.crop((0, 0, width, int(panel_height)))
    panel1.save('circuit_panel1.png')
    
    # Crop Panel 2 (Middle)
    panel2 = img.crop((0, int(panel_height), width, int(2 * panel_height)))
    panel2.save('circuit_panel2.png')
    
    # Crop Panel 3 (Bottom)
    panel3 = img.crop((0, int(2 * panel_height), width, height))
    panel3.save('circuit_panel3.png')
    
    print("Successfully cropped 3 panels:")
    print(" - circuit_panel1.png")
    print(" - circuit_panel2.png")
    print(" - circuit_panel3.png")
else:
    print(f"Error: {img_path} not found.")

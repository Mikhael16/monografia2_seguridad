import os
import cv2
import numpy as np

def generate_dummy_image(path):
    # Create a 640x480 image with a white background
    img = np.ones((480, 640, 3), dtype=np.uint8) * 240
    
    # Draw a simulated "person" (a torso box and a head circle)
    # This might trigger Haar Cascade face or HOG people detection, or at least run the code paths
    cv2.rectangle(img, (200, 200), (440, 480), (100, 100, 100), -1)  # Body
    cv2.circle(img, (320, 120), 60, (0, 0, 0), -1)                   # Head
    
    # Draw some random shapes to trigger the concealment detector's contours
    # (a rigid rectangular object on the torso)
    cv2.rectangle(img, (280, 280), (360, 380), (20, 20, 20), -1)
    
    # Add some text
    cv2.putText(img, "TEST IMAGE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    cv2.imwrite(path, img)
    print(f">> Dummy test image generated at: {path}")

def run_tests():
    input_path = "test_input.jpg"
    output_path = "test_output.jpg"
    
    generate_dummy_image(input_path)
    
    # Run integration test via main.py using python subprocess
    import sys
    import subprocess
    cmd = [
        sys.executable, 
        "main.py", 
        "--fuente", input_path, 
        "--salida", output_path, 
        "--sin-gui",
        "--sin-armas"  # Since weapon model is not included in repo
    ]
    
    print(f">> Running integration command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    print("STDOUT:")
    print(result.stdout)
    print("STDERR:")
    print(result.stderr)
    
    if result.returncode == 0 and os.path.exists(output_path):
        print(">> SUCCESS: Integration test completed successfully!")
        print(f">> Processed output saved at: {output_path}")
    else:
        print(">> FAILURE: Integration test failed.")
        exit(1)

if __name__ == "__main__":
    run_tests()

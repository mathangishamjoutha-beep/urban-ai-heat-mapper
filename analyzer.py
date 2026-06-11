import cv2
import numpy as np
import matplotlib.pyplot as plt

def calculate_urban_heat(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Image not found.")
        return
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # --- Step 1: Run the K-Means Segmentation ---
    pixel_values = img_rgb.reshape((-1, 3))
    pixel_values = np.float32(pixel_values)

    num_clusters = 3
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixel_values, num_clusters, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    centers = np.uint8(centers)
    labels_2d = labels.reshape(img_rgb.shape[:2])
    
    # Find the green cluster index
    green_cluster_idx = np.argmax(centers[:, 1].astype(int) - centers[:, 0].astype(int))
    
    # --- Step 2: Crop out the sky to fix the error ---
    # Since the sky is always at the top, let's ignore the top 15% of the image 
    # for our math calculation so the sky doesn't mess up our metrics.
    height, width = labels_2d.shape
    sky_cutoff = int(height * 0.15)
    
    ground_labels = labels_2d[sky_cutoff:, :]
    
    # --- Step 3: Calculate Green Space Percentage ---
    total_ground_pixels = ground_labels.size
    green_pixels = np.sum(ground_labels == green_cluster_idx)
    
    green_percentage = (green_pixels / total_ground_pixels) * 100
    concrete_percentage = 100 - green_percentage

    # --- Step 4: Climate Data Analytics (The Real-World Logic) ---
    # Environmental studies show that every 10% increase in concrete infrastructure
    # increases local surface temperature by roughly 1.2°C during summer peaks.
    baseline_temp = 25.0 # Assume a standard 25°C day
    predicted_surface_temp = baseline_temp + (concrete_percentage * 0.12)
    
    if predicted_surface_temp > 33:
        risk_level = "HIGH RISK (Severe Heat Island)"
    elif predicted_surface_temp > 29:
        risk_level = "MEDIUM RISK (Moderate Heat Island)"
    else:
        risk_level = "LOW RISK (Cool Canopy)"

    # --- Step 5: Visual Presentation ---
    # Create the visual mask for display (keeping full size but zeroing out the sky)
    mask = labels_2d == green_cluster_idx
    mask[:sky_cutoff, :] = False # Wipe out the green from the sky
    
    green_only = np.zeros_like(img_rgb)
    green_only[mask] = [0, 255, 0] 

    plt.figure(figsize=(14, 7))

    plt.subplot(1, 2, 1)
    plt.title("Original Neighborhood View")
    plt.imshow(img_rgb)
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("AI Canopy Mapping")
    plt.imshow(green_only)
    plt.axis('off')

    # Add a data box at the bottom of the graph
    info_text = (
        f"Green Space Canopy: {green_percentage:.1f}%\n"
        f"Concrete/Grey Infrastructure: {concrete_percentage:.1f}%\n"
        f"Est. Peak Surface Temp: {predicted_surface_temp:.1f}°C\n"
        f"Urban Heat Island Threat: {risk_level}"
    )
    plt.figtext(0.5, 0.01, info_text, ha="center", fontsize=12, bbox={"facecolor":"white", "alpha":0.8, "pad":10})

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    calculate_urban_heat("satellite.png")
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import time
from part1_codec import shannon_entropy


def load_image_grayscale(filepath):
    """
        Loads an image and converts it to a grayscale numpy array.
    """
    img = Image.open(filepath).convert('L')
    return np.array(img, dtype=np.float32)


def visualize_results(curr_img, predicted_img, residual, mvs, search_range):
    """
        Visualizes the performance of the Inter-frame Motion Compensation.
    
        Args:
            curr_img (np.ndarray): The original target image (Ground Truth).
            predicted_img (np.ndarray): The motion-compensated prediction image.
            residual (np.ndarray): The pixel-wise difference between current and predicted.
            mvs (np.ndarray): The motion vector array of shape (rows, cols, 2).
            search_range (int): The search window parameter 'p' used (for display purposes).
    """
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    
    # 1. Prediction
    ax[0].imshow(predicted_img, cmap='gray', vmin=0, vmax=255)
    ax[0].set_title(f"Predicted Frame (p={search_range})")
    ax[0].axis('off')
    
    # 2. Residual
    bpp = shannon_entropy(residual.flatten())
    ax[1].imshow(residual, cmap='gray', vmin=-50, vmax=50)
    ax[1].set_title(f"Residual\nEntropy: {bpp:.3f} bpp")
    ax[1].axis('off')

    # 3. Vectors
    ax[2].imshow(curr_img, cmap='gray', alpha=0.5)
    h, w, _ = mvs.shape
    Y, X = np.mgrid[0:h, 0:w] * 16 + 8
    dy, dx = mvs[:, :, 0], mvs[:, :, 1]
    
    ax[2].quiver(X, Y, dx, dy, color='red', angles='xy', scale_units='xy', scale=0.4, width=0.002)
    ax[2].set_title("Motion Vectors")
    ax[2].axis('off')
    # ax[2].invert_yaxis()
    
    plt.tight_layout()
    plt.show()

# =========================================================
# TO DO METHODS
# =========================================================
def motion_estimation(current_frame, ref_frame, block_size=16, search_range=16):
    """
    Step 1: Motion Estimation (Search).
    Identifies the best matching block in ref_frame for every block in current_frame.

    Args:
        current_frame: Target image (I_curr).
        ref_frame: Reference image (I_ref).
        block_size: Macroblock size (default 16).
        search_range: Window size 'p' (+/- p).

    Returns:
        motion_vectors: 3D array (rows, cols, 2) containing (dy, dx) for each block.
    """
    h, w = current_frame.shape
    mb_rows = h // block_size
    mb_cols = w // block_size
    
    motion_vectors = np.zeros((mb_rows, mb_cols, 2), dtype=int)
    
    for r in range(mb_rows):
        for c in range(mb_cols):
            # TODO: Implement Block Matching
            # 1. Define current block and search window (handle boundaries).
            curr_y = r * block_size
            curr_x = c * block_size
            
            curr_block = current_frame[curr_y:curr_y + block_size, curr_x:curr_x + block_size]

            min_sad = float('inf')
            best_dy, best_dx = 0, 0
            
            # 2. Iterate through all candidates in window (Full Search).
            for dy in range(-search_range, search_range + 1):
                for dx in range(-search_range, search_range + 1):
                    # 3. Find candidate with min SAD.
                    ref_y = curr_y + dy
                    ref_x = curr_x + dx
                    
                    if ref_y < 0 or ref_y + block_size > h:
                        continue
                    if ref_x < 0 or ref_x + block_size > w:
                        continue
                    
                    ref_block = ref_frame[ref_y:ref_y + block_size, ref_x:ref_x + block_size]
                    
                    sad = np.sum(np.abs(curr_block - ref_block))
                    
                    if sad < min_sad:
                        min_sad = sad
                        best_dy, best_dx = dy, dx
            
            # 4. Store displacement (dy, dx) in motion_vectors[r, c].
            motion_vectors[r, c] = [best_dy, best_dx]

    return motion_vectors

def motion_compensation(ref_frame, motion_vectors, block_size=16):
    """
    Step 2: Motion Compensation (Predict).
    Reconstructs the predicted image using ONLY the reference frame and vectors.

    Args:
        ref_frame: Reference image (I_ref).
        motion_vectors: (dy, dx) displacements from Step 1.
    
    Returns:
        predicted_frame: The Motion Compensated image (P).
    """
    h, w = ref_frame.shape
    mb_rows, mb_cols, _ = motion_vectors.shape
    predicted_frame = np.zeros_like(ref_frame)
    
    for r in range(mb_rows):
        for c in range(mb_cols):
            # TODO: Implement Reconstruction
            # 1. Retrieve (dy, dx) for this block.
            curr_y = r * block_size
            curr_x = c * block_size
            
            dy, dx = motion_vectors[r, c]
            
            ref_y = curr_y + dy
            ref_x = curr_x + dx
            
            # 2. Copy the matching block from ref_frame to predicted_frame.
            predicted_frame[curr_y:curr_y + block_size, curr_x:curr_x + block_size] = \
                ref_frame[ref_y:ref_y + block_size, ref_x:ref_x + block_size]

    return predicted_frame

def calc_residual(current_frame, ref_frame, block_size=16, search_range=16):
    """
    Step 3: Integration (The Codec).
    Combines Estimation and Compensation to generate the Residual.

    Returns:
        motion_vectors: The MVs used.
        predicted_frame: The predicted image (P).
        residual: The difference image (R = I_curr - P).
    """
    # TODO: Implement the full pipeline
    # 1. search to get motion vector 
    motion_vectors = motion_estimation(current_frame, ref_frame, block_size, search_range)
    
    # 2. predict
    predicted_frame = motion_compensation(ref_frame, motion_vectors, block_size)
    
    # 3. Calculate residual
    residual = current_frame - predicted_frame
    
    return motion_vectors, predicted_frame, residual


def main():
    ref_path = "data/part_2/ref_img.png" 
    curr_path = "data/part_2/curr_img.png"
    
    ref_img = load_image_grayscale(ref_path)
    curr_img = load_image_grayscale(curr_path)

    print("Running Standard Motion Estimation (p=16)...")
    
    # TODO: Call your calc_residual method here
    # mvs, pred, res = calc_residual(curr_img, ref_img, search_range=16)
    
    # if mvs is not None:
    #     visualize_results(curr_img, pred, res, mvs, 16)
    # else:
    #     print("Not implemented yet.")

    # You may need to add code to able answer the question 3 in the Report Questions subsection.
    
    # Question 3: Parameter Sweep Experiment
    search_ranges = [4, 8, 16, 32, 64]
    exec_times = []
    residual_entropies = []

    print(f"{'p':<6} | {'Time (s)':<12} | {'Entropy (bpp)':<14}")
    print("-" * 38)

    for p in search_ranges:
        t_start = time.time()
        mvs, pred, res = calc_residual(curr_img, ref_img, search_range=p)
        t_end = time.time()
        
        duration = t_end - t_start
        entropy_bpp = shannon_entropy(res.flatten())

        exec_times.append(duration)
        residual_entropies.append(entropy_bpp)

        print(f"{p:<6} | {duration:<12.3f} | {entropy_bpp:<14.4f}")


    fig, ax1 = plt.subplots(figsize=(10, 6))

    time_color = 'tab:red'
    ax1.set_xlabel('Search Range (p)', fontsize=11)
    ax1.set_ylabel('Execution Time (seconds)', color=time_color, fontsize=11)
    ax1.plot(search_ranges, exec_times, color=time_color, marker='o', linewidth=2, label='Execution Time')
    ax1.tick_params(axis='y', labelcolor=time_color)
    ax1.set_xticks(search_ranges)
    ax1.grid(True, alpha=0.3, linestyle='--')

    ax2 = ax1.twinx()
    entropy_color = 'tab:blue'
    ax2.set_ylabel('Residual Entropy (bpp)', color=entropy_color, fontsize=11)
    ax2.plot(search_ranges, residual_entropies, color=entropy_color, marker='s', linestyle='--', linewidth=2, label='Entropy')
    ax2.tick_params(axis='y', labelcolor=entropy_color)

    plt.title("The Cost of Searching: Search Range vs Time vs Compression Quality", fontsize=12, fontweight='bold')
    fig.tight_layout()
    
    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/parameter_sweep_plot.png", dpi=150, bbox_inches='tight')
    print("\nPlot saved to: figures/parameter_sweep_plot.png")
    
    plt.show()


if __name__ == "__main__":
    main()
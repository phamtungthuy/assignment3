# compare_prediction_artifacts.py
# Qualitative Analysis: Block Matching (Part 2) vs Dense Optical Flow (Part 3)
# Focus: Prediction Artifacts - Blocking vs Warping

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

# Import from Part 2 (Block Matching)
from part2_motion import (
    load_image_grayscale, 
    calc_residual as block_matching_residual
)
from part1_codec import shannon_entropy

# Import from Part 3 (Dense Optical Flow)
from part3_flow import DeepCodec

def run_prediction_comparison():
    """
    Compare Prediction images from Block Matching vs Dense Optical Flow.
    Zoom into facial boundary region to observe artifacts.
    """
    # Paths - use part_3 images
    ref_path = "data/part_3/ref_img.png"
    curr_path = "data/part_3/curr_img.png"
    
    # Zoom region - same as part1_codec_ext.py but smaller for more detail
    zoom_y, zoom_x = 120, 90# Ear area against sky
    zoom_size = 64  # Smaller size = more zoomed in
    
    os.makedirs("figures", exist_ok=True)
    
    # ==================== Part 2: Block Matching ====================
    print("=" * 60)
    print("Running Block Matching (Part 2)...")
    print("=" * 60)
    
    ref_img_gray = load_image_grayscale(ref_path)
    curr_img_gray = load_image_grayscale(curr_path)
    
    mvs, pred_block, res_block = block_matching_residual(
        curr_img_gray, ref_img_gray, block_size=16, search_range=16
    )
    entropy_block = shannon_entropy(res_block.flatten())
    print(f"Block Matching - Residual Entropy: {entropy_block:.4f} bpp")
    
    # ==================== Part 3: Dense Optical Flow ====================
    print("\n" + "=" * 60)
    print("Running Dense Optical Flow (Part 3)...")
    print("=" * 60)
    
    codec = DeepCodec()
    pred_flow, res_flow, flow = codec.predict(ref_path, curr_path)
    
    # Convert to numpy (grayscale)
    pred_flow_np = pred_flow.squeeze().permute(1, 2, 0).cpu().numpy().clip(0, 1)
    pred_flow_gray = (0.299 * pred_flow_np[..., 0] + 0.587 * pred_flow_np[..., 1] + 0.114 * pred_flow_np[..., 2]) * 255
    
    res_flow_np = res_flow.squeeze().cpu().numpy()
    res_flow_gray = 0.299 * res_flow_np[0] + 0.587 * res_flow_np[1] + 0.114 * res_flow_np[2]
    
    entropy_flow = shannon_entropy(res_flow_gray.flatten().astype(int))
    print(f"Optical Flow - Residual Entropy: {entropy_flow:.4f} bpp")
    
    # ==================== Extract Zoom Regions ====================
    pred_block_zoom = pred_block[zoom_y:zoom_y+zoom_size, zoom_x:zoom_x+zoom_size]
    pred_flow_zoom = pred_flow_gray[zoom_y:zoom_y+zoom_size, zoom_x:zoom_x+zoom_size]
    curr_zoom = curr_img_gray[zoom_y:zoom_y+zoom_size, zoom_x:zoom_x+zoom_size]
    
    # ==================== Save Individual Images ====================
    
    # 1. Current frame (ground truth) - full with zoom box
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(curr_img_gray, cmap='gray')
    ax.add_patch(plt.Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, 
                                fill=False, color='red', linewidth=2))
    ax.set_title("Current Frame (Ground Truth)")
    ax.axis('off')
    plt.savefig("figures/part23_current_frame.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Saved: figures/part23_current_frame.png")
    
    # 2. Block Matching Prediction - full
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(pred_block, cmap='gray', vmin=0, vmax=255)
    # ax.add_patch(plt.Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, 
    #                             fill=False, color='red', linewidth=2))
    ax.set_title("Block Matching Prediction")
    ax.axis('off')
    plt.savefig("figures/part2_prediction_full.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Saved: figures/part2_prediction_full.png")
    
    # 3. Optical Flow Prediction - full
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(pred_flow_gray, cmap='gray', vmin=0, vmax=255)
    # ax.add_patch(plt.Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, 
    #                             fill=False, color='red', linewidth=2))
    ax.set_title("Optical Flow Prediction")
    ax.axis('off')
    plt.savefig("figures/part3_prediction_full.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Saved: figures/part3_prediction_full.png")
    
    # 4. Current frame - zoomed (save raw image, no padding)
    Image.fromarray(curr_zoom.astype(np.uint8)).save("figures/part23_current_zoomed.png")
    print("Saved: figures/part23_current_zoomed.png")
    
    # 5. Block Matching Prediction - zoomed (save raw image, no padding)
    Image.fromarray(pred_block_zoom.astype(np.uint8)).save("figures/part2_prediction_zoomed.png")
    print("Saved: figures/part2_prediction_zoomed.png")
    
    # 6. Optical Flow Prediction - zoomed (save raw image, no padding)
    Image.fromarray(pred_flow_zoom.astype(np.uint8)).save("figures/part3_prediction_zoomed.png")
    print("Saved: figures/part3_prediction_zoomed.png")
    
    # 7. Side-by-side comparison (for report)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(curr_zoom, cmap='gray')
    axes[0].set_title("Ground Truth (Zoomed)", fontsize=12)
    axes[0].axis('off')
    
    axes[1].imshow(pred_block_zoom, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title("Block Matching\n(Blocking Artifacts)", fontsize=12)
    axes[1].axis('off')
    
    axes[2].imshow(pred_flow_zoom, cmap='gray', vmin=0, vmax=255)
    axes[2].set_title("Optical Flow\n(Warping - More Natural)", fontsize=12)
    axes[2].axis('off')
    
    plt.suptitle("Prediction Comparison: Block Matching vs Optical Flow", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("figures/prediction_comparison.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Saved: figures/prediction_comparison.png")
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY: Prediction Artifacts")
    print("=" * 60)
    print(f"Zoom region: ({zoom_x}, {zoom_y}) to ({zoom_x+zoom_size}, {zoom_y+zoom_size})")
    print(f"\nBlock Matching Entropy: {entropy_block:.4f} bpp")
    print(f"Optical Flow Entropy:   {entropy_flow:.4f} bpp")
    print("\nArtifact Analysis:")
    print("- Block Matching: Shows 'blocking artifacts' at 16x16 block boundaries")
    print("- Optical Flow: Shows smoother 'warping' (more natural appearance)")


if __name__ == "__main__":
    run_prediction_comparison()

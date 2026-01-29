# compare_residual_artifacts.py
# Qualitative Analysis: Residual comparison - Grid Lines vs Ghosting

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

def run_residual_comparison():
    """
    Compare Residual images from Block Matching vs Dense Optical Flow.
    """
    # Paths - use part_3 images
    ref_path = "data/part_3/ref_img.png"
    curr_path = "data/part_3/curr_img.png"
    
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
    res_flow_np = res_flow.squeeze().cpu().numpy()
    res_flow_gray = 0.299 * res_flow_np[0] + 0.587 * res_flow_np[1] + 0.114 * res_flow_np[2]
    
    entropy_flow = shannon_entropy(res_flow_gray.flatten().astype(int))
    print(f"Optical Flow - Residual Entropy: {entropy_flow:.4f} bpp")
    
    # ==================== Extract Zoom Regions ====================
    res_block_zoom = res_block[zoom_y:zoom_y+zoom_size, zoom_x:zoom_x+zoom_size]
    res_flow_zoom = res_flow_gray[zoom_y:zoom_y+zoom_size, zoom_x:zoom_x+zoom_size]
    
    # ==================== Save Individual Residual Images ====================
    
    # 1. Block Matching Residual - full
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(res_block, cmap='gray', vmin=-50, vmax=50)
    ax.add_patch(plt.Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, 
                                fill=False, color='red', linewidth=2))
    ax.axis('off')
    plt.savefig("figures/part2_residual_full.png", bbox_inches='tight', pad_inches=0, dpi=150)
    plt.close()
    print("Saved: figures/part2_residual_full.png")
    
    # 2. Optical Flow Residual - full
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(res_flow_gray, cmap='gray', vmin=-50, vmax=50)
    ax.add_patch(plt.Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, 
                                fill=False, color='red', linewidth=2))
    ax.axis('off')
    plt.savefig("figures/part3_residual_full.png", bbox_inches='tight', pad_inches=0, dpi=150)
    plt.close()
    print("Saved: figures/part3_residual_full.png")
    
    # 3. Block Matching Residual - zoomed (raw image, no padding)
    # Normalize to 0-255 for saving
    res_block_zoom_norm = np.clip((res_block_zoom + 50) * (255 / 100), 0, 255).astype(np.uint8)
    Image.fromarray(res_block_zoom_norm).save("figures/part2_residual_zoomed.png")
    print("Saved: figures/part2_residual_zoomed.png")
    
    # 4. Optical Flow Residual - zoomed (raw image, no padding)
    res_flow_zoom_norm = np.clip((res_flow_zoom + 50) * (255 / 100), 0, 255).astype(np.uint8)
    Image.fromarray(res_flow_zoom_norm).save("figures/part3_residual_zoomed.png")
    print("Saved: figures/part3_residual_zoomed.png")
    
    # 5. Side-by-side comparison (for report)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].imshow(res_block_zoom, cmap='gray', vmin=-50, vmax=50)
    axes[0].set_title("Block Matching Residual\n(Grid Lines)", fontsize=12)
    axes[0].axis('off')
    
    axes[1].imshow(res_flow_zoom, cmap='gray', vmin=-50, vmax=50)
    axes[1].set_title("Optical Flow Residual\n(Edge Ghosting)", fontsize=12)
    axes[1].axis('off')
    
    plt.suptitle("Residual Comparison: Grid Lines vs Ghosting", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("figures/residual_comparison.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Saved: figures/residual_comparison.png")
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY: Residual Artifacts")
    print("=" * 60)
    print(f"Block Matching Entropy: {entropy_block:.4f} bpp")
    print(f"Optical Flow Entropy:   {entropy_flow:.4f} bpp")
    print("\nArtifact Analysis:")
    print("- Block Matching: Shows 'GRID LINES' pattern")
    print("  Reason: Each 16x16 block is matched independently,")
    print("          creating discontinuities at block boundaries")
    print("")
    print("- Optical Flow: Shows 'GHOSTING' of edges")
    print("  Reason: Dense flow is smooth but imperfect at motion")
    print("          boundaries, causing double-edge artifacts")


if __name__ == "__main__":
    run_residual_comparison()

# part1_codec.py
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def shannon_entropy(values):
    """
    Computes the Shannon Entropy (H) of a 1D array of values.
    Formula:
      H(X) = - sum(P(x) * log2(P(x)))
    Args:
        values (np.ndarray): 1D array of discrete symbols (e.g., quantized residuals).

    Returns:
        float: The entropy in bits per symbol.
    """
    # TODO: implement bbp
    values = np.array(values).flatten().astype(int)
    
    _, counts = np.unique(values, return_counts=True)
    
    probabilities = counts / len(values)
    
    probabilities = probabilities[probabilities > 0]
    entropy = -np.sum(probabilities * np.log2(probabilities))
    
    return entropy


class MiniCodec:
    def __init__(self, block_size=16):
        self.block_size = block_size

    def get_prediction(self, recon_image, x, y, mode):
        """
        Generates a prediction block based on the mode.
        recon_image (I_rec): The full image (so far reconstructed)
        x, y: Top-left coordinates of the current block
        mode: 'vertical' or 'horizontal' in Intra-Prediction Modes you need to implement.
        """
        h, w = recon_image.shape
        bs = self.block_size
        prediction = np.zeros((bs, bs), dtype=np.float32)

        # Carefully process the edge cases noted in the document.
        # TODO: Implement Vertical Prediction
        if mode == 'vertical':
            if y == 0:
                # Edge case: first row, use default value (128 for 8-bit grayscale)
                prediction[:, :] = 128
            else:
                # Use the bottom row of the block above (row y-1)
                top_row = recon_image[y - 1, x:x + bs]
                for i in range(bs):
                    prediction[i, :] = top_row

        # TODO: Implement Horizontal Prediction
        elif mode == 'horizontal':
            if x == 0:
                # Edge case: first column, use default value (128 for 8-bit grayscale)
                prediction[:, :] = 128
            else:
                # Use the rightmost column of the block to the left (column x-1)
                left_col = recon_image[y:y + bs, x - 1]
                for j in range(bs):
                    prediction[:, j] = left_col
            
        return prediction

    def encode_image(self, img, Q):
        """
        Iterates over the image in raster scan order, performing the DPCM cycle for each block:

        1. Predict (P): Generate prediction using best mode (SAD) from *reconstructed* neighbors. (use the get_prediction method()) and store the which mode preferred.
        2. Residual (R): Compute error relative to source: R = I_src - P
        3. Quantize (R_q): Apply lossy quantization: R_q = round(R / Q) * Q
        4. Reconstruct (I_rec): Simulate decoder view: I_rec = P + R_q
        5. Update: Overwrite current block in `recon_img` with I_rec for future predictions.

        Args:
            img: Source image (I_src).
            Q: Quantization step size.

        Returns:
            recon_img: Full reconstructed image (I_rec).
            residuals: 1D array of quantized residuals (R_q) for entropy calculation.
            modes_stats:  for statistic the number of blocks preferred Vertical Mode vs. Horizontal Mode
        """
        h, w = img.shape
        recon_img = np.zeros_like(img, dtype=np.float32)
        residuals = []
        modes_stats = {'v': 0, 'h': 0}
        
        for y in range(0, h, self.block_size):
            for x in range(0, w, self.block_size):
                # TODO: Implement Intra-Frame prediction for each block
                src_block = img[y:y + self.block_size, x:x + self.block_size]
                bh, bw = src_block.shape
                
                ## 1. Predict (P)
                pred_v = self.get_prediction(recon_img, x, y, 'vertical')[:bh, :bw]
                pred_h = self.get_prediction(recon_img, x, y, 'horizontal')[:bh, :bw]
                
                sad_v = np.sum(np.abs(src_block - pred_v))
                sad_h = np.sum(np.abs(src_block - pred_h))
                
                if sad_v < sad_h:
                    prediction = pred_v
                    modes_stats['v'] += 1
                else:
                    prediction = pred_h
                    modes_stats['h'] += 1

                ## 2. Residual (R)
                residual = src_block - prediction
                ## 3. Quantize (R_q)
                residual_q = np.round(residual / Q) * Q if Q else residual
                
                ## 4. Reconstruct (I_rec)
                recon_block = np.clip(prediction + residual_q, 0, 255)

                ## 5. Update
                recon_img[y:y + bh, x:x + bw] = recon_block
                
                # Store quantized residuals for entropy calculation
                residuals.append(residual_q.flatten())

        return recon_img, np.concatenate(residuals), modes_stats

    def calculate_metrics(self, original, reconstructed, residuals):
        """
        Computes codec performance metrics: distortion (PSNR) and bitrate (BPP). Estimates the theoretical bitrate by calling the `shannon_entropy` function

        Args:
            original (np.ndarray): The raw source image (I_src), acting as the ground truth.
            reconstructed (np.ndarray): The decoded output (I_rec), used to measure distortion.
            residuals (np.ndarray): Flattened array of quantized prediction errors (R_q),
                                    analyzed statistically to estimate the bitrate.


        Returns:
            psnr (float): Peak Signal-to-Noise Ratio (dB).
            bpp (float): Theoretical Bits Per Pixel.
        """
        # TODO: Calculate PSNR
        mse = np.mean((original - reconstructed) ** 2)
        
        if mse == 0:
            psnr = float('inf')
        else:
            max_pixel = 255.0
            psnr = 10 * np.log10((max_pixel ** 2) / mse)
        
        # TODO: Calculate Entropy of residuals
        bpp = shannon_entropy(residuals)
        
        return psnr, bpp

if __name__ == "__main__":
    img_path = 'data/part_1/curr_img.png'
    
    img = cv2.imread(img_path, 0).astype(np.float32)

    codec = MiniCodec()
    
    # Test with different Q values
    Q_values = [1,5,10,15,20,25,30,40,50]
    results_bpp = []
    results_psnr = []
    
    print("=" * 70)
    print(f"{'Q':^10} | {'PSNR (dB)':^12} | {'BPP':^10} | {'V (%)':^10} | {'H (%)':^10}")
    print("=" * 70)
    
    for Q in Q_values:
        rec, res, stat = codec.encode_image(img, Q=Q)
        psnr, bpp = codec.calculate_metrics(img, rec, res)
        
        results_bpp.append(bpp)
        results_psnr.append(psnr)
        
        total_blocks = stat['v'] + stat['h']
        v_percent = (stat['v'] / total_blocks) * 100
        h_percent = (stat['h'] / total_blocks) * 100
        
        print(f"{Q:^10} | {psnr:^12.2f} | {bpp:^10.3f} | {v_percent:^10.1f} | {h_percent:^10.1f}")

        if Q == 50:
            cv2.imwrite('figures/rec_50.png', rec)

    print("=" * 70)
    
    # Mode Statistics Summary (Q doesn't affect mode selection)
    print(f"\nMode Statistics (same for all Q):")
    print(f"  Vertical Mode:   {stat['v']} blocks ({v_percent:.1f}%)")
    print(f"  Horizontal Mode: {stat['h']} blocks ({h_percent:.1f}%)")
    
    # # Show reconstructed image with Q=50
    # rec, res, stat = codec.encode_image(img, Q=50)
    # plt.imshow(rec, cmap='gray')
    # plt.title("Reconstructed (Q=50)")
    # Rate-Distortion curve with Q labels
    plt.figure(figsize=(10, 7))
    plt.plot(results_bpp, results_psnr, marker='o', linestyle='-', markersize=8)
    
    # Add Q value labels to each point
    for i, Q in enumerate(Q_values):
        plt.annotate(f'Q={Q}', 
                     (results_bpp[i], results_psnr[i]),
                     textcoords="offset points",
                     xytext=(5, 5),
                     fontsize=9)
    
    plt.xlabel("Estimated Bitrate (bpp)")
    plt.ylabel("PSNR (dB)")
    plt.title("Rate-Distortion Curve")
    plt.grid(True)
    plt.savefig('figures/rate_distortion.png', bbox_inches='tight')
    plt.show()
    
    # ========== BLOCKING ARTIFACT ANALYSIS ==========
    print("\n" + "=" * 70)
    print("BLOCKING ARTIFACT ANALYSIS (Q=50)")
    print("=" * 70)
    
    # Get reconstructed image at Q=50
    rec_50, res_50, _ = codec.encode_image(img, Q=50)
    
    # Define zoom region - rabbit ear vs sky boundary (high contrast edge)
    zoom_y, zoom_x = 100, 450  # Ear area against sky
    zoom_size = 128  # Size of zoom region (8 blocks of 16x16)
    
    # Extract zoom regions
    original_zoom = img[zoom_y:zoom_y+zoom_size, zoom_x:zoom_x+zoom_size]
    recon_zoom = rec_50[zoom_y:zoom_y+zoom_size, zoom_x:zoom_x+zoom_size]
    residual_zoom = original_zoom - recon_zoom
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Row 1: Full images
    axes[0, 0].imshow(img, cmap='gray')
    axes[0, 0].set_title('Original Image')
    axes[0, 0].add_patch(Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, 
                                         fill=False, color='red', linewidth=2))
    
    axes[0, 1].imshow(rec_50, cmap='gray')
    axes[0, 1].set_title('Reconstructed (Q=50)')
    axes[0, 1].add_patch(Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, 
                                         fill=False, color='red', linewidth=2))
    
    axes[0, 2].imshow(np.abs(img - rec_50), cmap='hot')
    axes[0, 2].set_title('Absolute Residual |Original - Recon|')
    axes[0, 2].add_patch(Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, 
                                         fill=False, color='blue', linewidth=2))
    
    # Row 2: Zoomed regions
    axes[1, 0].imshow(original_zoom, cmap='gray')
    axes[1, 0].set_title('Original (Zoomed)')
    # Draw block boundaries
    for i in range(0, zoom_size+1, 16):
        axes[1, 0].axhline(y=i, color='red', linewidth=0.5, alpha=0.5)
        axes[1, 0].axvline(x=i, color='red', linewidth=0.5, alpha=0.5)
    
    axes[1, 1].imshow(recon_zoom, cmap='gray')
    axes[1, 1].set_title('Reconstructed (Zoomed) - Blocking Artifacts')
    for i in range(0, zoom_size+1, 16):
        axes[1, 1].axhline(y=i, color='red', linewidth=0.5, alpha=0.5)
        axes[1, 1].axvline(x=i, color='red', linewidth=0.5, alpha=0.5)
    
    axes[1, 2].imshow(residual_zoom, cmap='RdBu', vmin=-50, vmax=50)
    axes[1, 2].set_title('Residual (Original - Recon)')
    for i in range(0, zoom_size+1, 16):
        axes[1, 2].axhline(y=i, color='black', linewidth=0.5, alpha=0.5)
        axes[1, 2].axvline(x=i, color='black', linewidth=0.5, alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('figures/blocking_artifacts_analysis.png')
    plt.show()
    
    # ========== SAVE INDIVIDUAL IMAGES ==========
    # Save original with zoom box
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.imshow(img, cmap='gray')
    ax1.set_title('Original Image')
    ax1.add_patch(Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, fill=False, color='red', linewidth=2))
    ax1.axis('off')
    plt.savefig('figures/original_with_zoom.png', bbox_inches='tight')
    plt.close()
    
    # Save reconstructed with zoom box
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.imshow(rec_50, cmap='gray')
    ax2.set_title('Reconstructed (Q=50)')
    ax2.add_patch(Rectangle((zoom_x, zoom_y), zoom_size, zoom_size, fill=False, color='red', linewidth=2))
    ax2.axis('off')
    plt.savefig('figures/reconstructed_q50.png', bbox_inches='tight')
    plt.close()
    
    # Save absolute residual heatmap (Reconstruction Error)
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    ax3.imshow(np.abs(img - rec_50), cmap='hot')
    ax3.set_title('Reconstruction Error |Original - Reconstructed|')
    ax3.axis('off')
    plt.savefig('figures/reconstruction_error.png', bbox_inches='tight')
    plt.close()
    
    # Save Quantized Prediction Residual (reshape 1D to image)
    # res_50 is 1D array, reshape back to image shape
    h, w = img.shape
    bs = codec.block_size
    pred_residual_img = np.zeros_like(img, dtype=np.float32)
    idx = 0
    for y in range(0, h, bs):
        for x in range(0, w, bs):
            bh = min(bs, h - y)
            bw = min(bs, w - x)
            block_size = bh * bw
            pred_residual_img[y:y+bh, x:x+bw] = res_50[idx:idx+block_size].reshape(bh, bw)
            idx += block_size
    
    fig_pred, ax_pred = plt.subplots(figsize=(10, 6))
    im = ax_pred.imshow(pred_residual_img, cmap='RdBu', vmin=-100, vmax=100)
    ax_pred.set_title('Quantized Prediction Residual (R_q = src - pred, quantized)')
    ax_pred.axis('off')
    plt.colorbar(im, ax=ax_pred, label='Residual Value')
    plt.savefig('figures/prediction_residual.png', bbox_inches='tight')
    plt.close()
    
    # Save zoomed original
    fig4, ax4 = plt.subplots(figsize=(6, 6))
    ax4.imshow(original_zoom, cmap='gray')
    ax4.set_title('Original (Zoomed)')
    for i in range(0, zoom_size+1, 16):
        ax4.axhline(y=i, color='red', linewidth=0.5, alpha=0.5)
        ax4.axvline(x=i, color='red', linewidth=0.5, alpha=0.5)
    plt.savefig('figures/zoomed_original.png', bbox_inches='tight')
    plt.close()
    
    # Save zoomed reconstructed (blocking artifacts)
    fig5, ax5 = plt.subplots(figsize=(6, 6))
    ax5.imshow(recon_zoom, cmap='gray')
    ax5.set_title('Reconstructed (Zoomed) - Blocking Artifacts')
    for i in range(0, zoom_size+1, 16):
        ax5.axhline(y=i, color='red', linewidth=0.5, alpha=0.5)
        ax5.axvline(x=i, color='red', linewidth=0.5, alpha=0.5)
    plt.savefig('figures/zoomed_reconstructed_blocking.png', bbox_inches='tight')
    plt.close()
    
    # Save zoomed residual
    fig6, ax6 = plt.subplots(figsize=(6, 6))
    ax6.imshow(residual_zoom, cmap='RdBu', vmin=-50, vmax=50)
    ax6.set_title('Residual (Original - Recon)')
    for i in range(0, zoom_size+1, 16):
        ax6.axhline(y=i, color='black', linewidth=0.5, alpha=0.5)
        ax6.axvline(x=i, color='black', linewidth=0.5, alpha=0.5)
    plt.savefig('figures/zoomed_residual.png', bbox_inches='tight')
    plt.close()
    
    print(f"\nZoom region: ({zoom_x}, {zoom_y}) to ({zoom_x+zoom_size}, {zoom_y+zoom_size})")
    print(f"Max absolute residual in zoom: {np.max(np.abs(residual_zoom)):.2f}")
    print("\nSaved individual images to figures/:")
    print("  - original_with_zoom.png")
    print("  - reconstructed_q50.png")
    print("  - absolute_residual.png")
    print("  - zoomed_original.png")
    print("  - zoomed_reconstructed_blocking.png")
    print("  - zoomed_residual.png")


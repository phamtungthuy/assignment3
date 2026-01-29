# part1_codec.py
import numpy as np
import cv2
import matplotlib.pyplot as plt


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
    # Rate-Distortion curve
    plt.figure(figsize=(8, 6))
    plt.plot(results_bpp, results_psnr, marker='o', linestyle='-')
    plt.xlabel("Estimated Bitrate (bpp)")
    plt.ylabel("PSNR (dB)")
    plt.title("Rate-Distortion Curve")
    plt.grid(True)
    plt.show()


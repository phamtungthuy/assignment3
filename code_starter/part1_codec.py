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
    pass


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
            pass 

        # TODO: Implement Horizontal Prediction
        elif mode == 'horizontal':
            pass
            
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
                pass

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
        psnr = 0 # Implement PSNR formula
        
        # TODO: Calculate Entropy of residuals
        bpp = 0 
        
        return psnr, bpp

if __name__ == "__main__":
    img_path = '../data/part_1/curr_img.png'
    
    img = cv2.imread(img_path, 0).astype(np.float32)

    codec = MiniCodec()
    
    # Example run
    # May change to answer the question about Quantization–Distortion with Estimated Rate
    rec, res, stat = codec.encode_image(img, Q=50)
    
    plt.imshow(rec, cmap='gray')
    plt.title("Reconstructed (Q=50)")
    plt.show()


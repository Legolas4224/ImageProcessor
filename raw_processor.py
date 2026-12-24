import glob
import rawpy
import numpy as np
import matplotlib.pyplot as plt
import skimage
from skimage import filters
from astropy.stats import sigma_clip
from datetime import datetime
import gc

def nef_to_arr(file) :  
    with rawpy.imread(file) as raw :
        rgb = raw.postprocess(half_size=True, use_auto_wb=True, gamma=(1, 1), no_auto_bright=True, output_bps=16, user_flip=0, adjust_maximum_thr=0)
    raw.close() 
    return rgb.astype(np.float32)

def find_filenames(filetype, raw_image_path, number) :
    print("=================================================================")
    print(f"Looking for {filetype} files in {raw_image_path}")
    
    # ======== Load Images ==========
    file_search_str: str = f"{raw_image_path}/*.{filetype}"
    print(f"file_search_str: {file_search_str}")
    files = sorted(glob.glob(file_search_str))
    print(f"Found {len(files)} frames")
    print("Files found:")
    for f in files[:number]:
        print(f)
    return files[:number]
    
    if not files:
        print(f"Files not found to stack, path:{raw_image_path}", file=sys.stderr)
        raise RuntimeError("No image files found.")

def load_files_as_array(filenames) : # load all files as numpy arrays. Returns a list of arrays
    images = []
    for file in filenames :
        images.append(nef_to_arr(file))
        print(f"Loaded file {file} and added to images list")
    print("++ All images loaded. ++")
    return images

def master_flat() :
    print("Creating master flat image ...")
    filenames = find_filenames("NEF", "./images/calibration/flats/", 5)
    images = load_files_as_array(filenames)
    flat = sum(images)/len(images)
    flat /= np.mean(flat, axis=(0, 1)) # normalise to 1
    flat = np.maximum(flat, 0.05)
    return flat

def flat_calibration(image_list, master_flat) :
    print(f"Performing Flat Calibration ...")
    flat_calibrated = []
    for image in image_list :
        #calibrated = image / master_flat
        calibrated = np.clip(image / master_flat, 0, 65535).astype(np.uint16)
        flat_calibrated.append(calibrated)
    print("++ Flat calibration successful. ++")
    return flat_calibrated

def denoise(image, kernel_size) :
    from skimage.restoration import denoise_tv_bregman
    denoised = denoise_tv_bregman(image, kernel_size)
    return denoised

def max_blend(image_stack) :
    max_image = np.max(image_stack, axis=0)
    return max_image

def median_blend(image_stack) :
    image = np.median(image_stack, axis=0)
    return image

def mean_blend(image_stack) :
    image = np.mean(image_stack, axis=0)
    return image

def sigma_clipped_stack(image_stack, sigma=2.5):
    # Stack frames using sigma-clipped mean.
    # Each pixel position is evaluated independently across all frames.

    print(f"Sigma Clipping ...")
    # sigma_clip returns a masked array — rejected values are masked out
    clipped = sigma_clip(image_stack, sigma=sigma, axis=0, maxiters=3)
    # Mean of non-rejected values at each pixel position
    image = np.ma.mean(clipped, axis=0).data
    print(f"++ Sigma clipped stack created ++")
    return image

def selective_max(image_stack, percentile, blur) :
    # for the majority of pixels, the final array should contain the sigma clipped stack. 
    # For particularly bright areas it should contain the max of all images

    print(f"Performing Selective Max Stacking ...")
    sigma_stack = sigma_clipped_stack(image_stack)
    max_stack = max_blend(image_stack)

    brightness = max_stack.mean(axis=2)                      # (H, W)
    mask = brightness > np.percentile(brightness, percentile)# True for brightest 5%

    combined = np.where(mask[..., None], max_stack, sigma_stack)
    if blur :
        from skimage.filters import gaussian
        alpha = gaussian(mask.astype(np.float32), sigma=1.2)[..., None]
        combined = alpha * max_stack + (1 - alpha) * sigma_stack

    return combined
    
def difference_blend(image_stack, percentile, blur) :
    # for the majority of pixels, the final array should contain the sigma clipped stack. 
    # This blend includes pixels that differ between the sigma image and the max image.

    print(f"Performing Difference Stacking ...")
    sigma_stack = sigma_clipped_stack(image_stack)
    max_stack = max_blend(image_stack)
    
    difference = (max_stack - sigma_stack).mean(axis=2)
    mask = difference > np.percentile(difference, 98)
    
    combined = np.where(mask[..., None], max_stack, sigma_stack)

    if blur :
        from skimage.filters import gaussian
        alpha = gaussian(mask.astype(np.float32), sigma=1.5)[..., None]
        combined = alpha * max_stack + (1 - alpha) * sigma_stack

    return combined

def save_tiff(image) :
    import tifffile

    # 16-bit: values must be 0-65535
    out = np.clip(image, 0, 65535).astype(np.uint16)
    tifffile.imwrite(f"./processed/stack_{datetime.now()}.tif", out, photometric="rgb")

def image_alignment(reference_image, align_image) :
    import pystackreg
    import cv2
    import numpy as np

    # Open the image files.
    img1_color = align_image  # Image to be aligned.
    img2_color = reference_image    # Reference image.

    # Convert to grayscale.
    img1 = cv2.cvtColor(img1_color, cv2.COLOR_BGR2GRAY)
    img2 = cv2.cvtColor(img2_color, cv2.COLOR_BGR2GRAY)
    height, width = img2.shape

    # Create ORB detector with 5000 features.
    orb_detector = cv2.ORB_create(5000)

    # Find keypoints and descriptors.
    # The first arg is the image, second arg is the mask
    #  (which is not required in this case).
    kp1, d1 = orb_detector.detectAndCompute(img1, None)
    kp2, d2 = orb_detector.detectAndCompute(img2, None)

    # Match features between the two images.
    # We create a Brute Force matcher with 
    # Hamming distance as measurement mode.
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck = True)

    # Match the two sets of descriptors.
    matches = matcher.match(d1, d2)

    # Sort matches on the basis of their Hamming distance.
    matches.sort(key = lambda x: x.distance)

    # Take the top 90 % matches forward.
    matches = matches[:int(len(matches)*0.9)]
    no_of_matches = len(matches)

    # Define empty matrices of shape no_of_matches * 2.
    p1 = np.zeros((no_of_matches, 2))
    p2 = np.zeros((no_of_matches, 2))

    for i in range(len(matches)):
        p1[i, :] = kp1[matches[i].queryIdx].pt
        p2[i, :] = kp2[matches[i].trainIdx].pt

    # Find the homography matrix.
    homography, mask = cv2.findHomography(p1, p2, cv2.RANSAC)

    # Use this matrix to transform the
    # colored image wrt the reference image.
    transformed_img = cv2.warpPerspective(img1_color,
                        homography, (width, height))

    # Save the output.
    cv2.imwrite('output.jpg', transformed_img)

# ================================================== #
# Run
# ================================================== #
print(f"Image Processor is running. Watch your memory...")
num_frames = 60
filenames = find_filenames("NEF", "./images/Mountain_Trails/", num_frames)
images = load_files_as_array(filenames)
master_flat = master_flat()
calibrated_images = flat_calibration(images, master_flat)
del images
gc.collect()
# ============ #
# Stack Images # 
# ============ #

image_stack = np.stack(calibrated_images)
del calibrated_images
gc.collect()

# Apply blending mode and combine into one image #
#image = sigma_clipped_stack(image_stack)

image = selective_max(image_stack, percentile=98, blur=True)
del image_stack
gc.collect()

# Denoise #
#denoised = denoise(image, kernel_size=2)
#image = denoised

# Stretch
low, high = np.percentile(image, (0.001, 99))
stretched = (image.astype(np.float32) - low) / (high - low)
stretched = np.clip(stretched, 0, 1)
stretched = (stretched * 255).astype(np.uint16)

plt.imshow(stretched)

if input("Save matplotlib png? (y/n): ") == 'y' :
    plt.savefig(f"./processed/stack_{datetime.now()}.png")

if input("Save as linear tiff? (y/n): ") == 'y' :
    save_tiff(image)

plt.show()